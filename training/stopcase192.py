"""H7 early coverage, one-step conditional continuation. See STOPCASE.md."""
import argparse
import json
import os
from pathlib import Path
import time
for v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[v] = "1"
import numpy as np
from scipy.special import logsumexp
import torch
from research.REBUILD192 import admission_audit as audit, assignment_floor as floor, compatibility as compat
from research.REBUILD192.paired_runs import digest, folder, read, require
from simulation.catalog192 import BUS, draw, provision, key
from simulation.world192 import STEP, World
from training import admission192 as h7, agent192 as agent, interrupt192, laterow192
from training.management192 import config
from training.run192 import start, write
from training.weighttest192 import probabilities

U, IX, T, I = 1107, 2006916106964674459, 2, 12
WEIGHT = "9abb2f30b1cf7bb91099534696b394dec49f86f6c9dce67b5a51e9e1e7afd29b"
TAPES = ("8870c8f3eb4803a3b7bb04c9e171d7e63a89fab593eec6c878be85457dea9eec",
         "c738a0bf1b865b2d3da768d6307f858e0a7fb2565201d3fa29fc9fdae150a002")
equal = np.testing.assert_array_equal


def restrict(mask, n, mode):
    use = mask.copy()
    if mode == "B":
        use[-1] = False
    elif mode == "C":
        use[:I*n] = False
        use[(I+1)*n:] = False
    else:
        require(mode == "A", "unknown branch")
    require(use.any(), "unsupported intervention")
    return use


def attribution(y):
    base, cpu, wire, full = y
    return dict(base=base, cpu_only=cpu, wire_only=wire, full=full,
                cpu=.5*((cpu-base)+(full-wire)), wire=.5*((wire-base)+(full-cpu)))


def probe(tr, net):
    n = tr.x.shape[1]
    first = int(np.flatnonzero(tr.ids//n == I)[0])
    sl = slice(I*n, (I+1)*n)
    b, c = (a.numpy() for a in net(tr.z))
    _, live = tr.replay(net)
    out, last = [], None
    for k in range(first+1, len(tr.ids)):
        mask = tr.mask[k]
        v = tr.dynamic[k]*c
        base = b+v[:, :3].sum(1)
        cpu, wire = (v[:, a].sum(1) for a in ([3, 5, 7, 9], [4, 6, 8, 10]))
        raw = np.where(mask, np.stack((base, base+cpu, base+wire, base+cpu+wire)), -np.inf)
        norm = logsumexp(raw, axis=1)
        lp = raw[-1]-norm[-1]
        np.testing.assert_allclose(lp, live[k].numpy(), rtol=0., atol=1.e-7)
        sites = np.flatnonzero(mask[sl])
        data = dict(prefix=k, choice=int(tr.ids[k]), can_stop=bool(mask[-1]),
                    stop_p=np.exp(lp[-1]), stop_logp=lp[-1] if mask[-1] else None,
                    legal_additions=int(mask[:-1].sum()), sites=sites, row_p=0., logmass=None, logp=None)
        if len(sites):
            last = k
            mass = logsumexp(raw[:, sl], axis=1)
            data.update(logmass=attribution(mass), logp=attribution(mass-norm),
                        row_p=np.exp(mass[-1]-norm[-1]),
                        logp_if_continue=mass[-1]-logsumexp(raw[-1, :-1]),
                        site_logp=raw[-1, sl][sites]-mass[-1],
                        site_p=np.exp(raw[-1, sl][sites]-mass[-1]))
        out.append(data)
    return dict(first=first, final_stop=len(tr.ids)-1, prefix=last, sequence=out,
                can_stop=bool(tr.mask[last, -1]) if last is not None else None)


def redraw(w, net, response, rate, original, k, mode, rng):
    """Freeze the actual prefix. Spend one full race per subsequent choice."""
    s, n = w.s, w.s.n
    size = 22*n
    sl = slice(0, k)
    z = agent.features(w, rate)
    equal(z.numpy(), original.z.numpy())
    b, c = (a.numpy() for a in net(z))
    lib = agent._flow()
    flow = lib.e192_flow(n, s.edges, *map(agent.ptr, (s.route, s.dst, s.entry, s.work, s.mb,
                                                      w.caps[w.t], rate, response.table)))
    if not flow:
        raise agent.native_error()
    prev, ids, load = -1, [], np.empty(n+s.edges)
    conditional = []
    try:
        with agent.Prefix(s, w.pins) as prefix:
            for j in range(size+1):
                mask = prefix.choices(prev).astype(bool)
                raw = np.zeros((size+1, 5))
                if lib.e192_next(flow, prev, agent.ptr(mask), agent.ptr(raw), agent.ptr(load)):
                    raise agent.native_error()
                if j <= k:
                    equal(mask, original.mask[j])
                if j < k:
                    cell, logp = int(original.ids[j]), 0.
                else:
                    use = restrict(mask, n, mode) if j == k else mask
                    scores = b+np.einsum("ij,ij->i", agent.contextual(raw, mask, n), c)
                    cell = int(np.argmax(np.where(use, scores, -np.inf)+agent.race(rng, size+1)))
                    require(use[cell], "outside conditional support")
                    logp = scores[cell]-logsumexp(scores[use])
                require(mask[cell], "illegal action")
                ids.append(cell)
                conditional.append(logp)
                if cell == size:
                    break
                prev = cell
    finally:
        lib.e192_finish(flow)
    tr = agent.sample(w, net, response, rate, None, fixed=ids)
    equal(tr.ids[sl], original.ids[sl])
    equal(tr.logp[sl], original.logp[sl])
    equal(tr.load, load)
    _, replay = tr.replay(net)
    ref = tr.logp.copy()
    ref[sl] = 0.
    ref[k] -= logsumexp(replay[k].numpy()[restrict(tr.mask[k], n, mode)])
    np.testing.assert_allclose(conditional, ref, rtol=0., atol=1.e-7)
    return tr, np.asarray(conditional)


def account(frames, exposure, total):
    require(frames.shape[0] == 12*STEP and frames[-1, 23] == 0, "missing drain")
    equal(np.cumsum(frames[:, 0]-frames[:, 1]), frames[:, 23])
    equal(frames[:-1, 4], frames[:-1, 23])
    costs = frames[:, 3].reshape(12, STEP).sum(1)
    np.testing.assert_allclose(costs, exposure.sum(1), rtol=2.e-8, atol=1.e-7)
    np.testing.assert_allclose(costs.sum(), total, rtol=1.e-8, atol=1.e-7)
    prior = int(frames[T*STEP-1, 23])
    require(prior + frames[T*STEP:, 0].sum() == frames[T*STEP:, 1].sum(), "lost prior work")
    peak = frames[:, 4].reshape(12, STEP).max(1)
    out = dict(prior_live=prior, prior_area=costs[:T].sum(), area=costs, peaks=peak,
               day_s=total/frames[:, 0].sum(), day_over=bool(peak.max() > 10000))
    for label, start, end in (("step", T, T+1), ("later", T+1, 12), ("suffix", T, 12)):
        area = costs[start:end].sum()
        arrivals = int(frames[start*STEP:end*STEP, 0].sum())
        out[label] = dict(area=area, new=arrivals, area_per_new=area/arrivals,
                          over=bool(peak[start:end].max() > 10000))
    return out


def lower(x, work, capacity, sizes):
    sites = np.flatnonzero(x[I])
    supply = (capacity[sites]/work[I, sites]).sum()
    return dict(sites=sites, new=len(sizes), supply=supply, size=sizes.sum(),
                at_least_unfinished=int(floor.count_short(sizes, supply)))


def branch(out, root, model, ep, k, mode, rep, sizes):
    net, fore, response = model[:3]
    arm = ep.row["arm"]
    tape = ep.tape
    seed = key("audit", IX, ("stopcase", U, arm, rep))
    rates = tape["rates"]
    traces = list(ep.traces[:T])
    offered = list(tape["offered"][:T])
    measured = list(tape["measured"][:T])
    with root.branch() as w:
        for t in range(T, 12):
            rate = agent.estimate(fore, w.history[:w.t]).double().numpy()
            equal(rate, rates[t])
            if t == T:
                tr, conditional = redraw(w, net, response, rate, ep.traces[T], k, mode,
                                         np.random.default_rng(seed))
            else:
                word = key("fit", IX, ("actor", ep.row["seed"], arm, t))
                tr = agent.sample(w, net, response, rate, np.random.default_rng(word))
            supply, load = interrupt192.execute(w, tr, tape, t, False)
            offered.append(supply)
            measured.append(load)
            traces.append(tr)
        row = w.summary()
        require((row["hash"], row["requests"]) == (ep.row["hash"], ep.row["requests"]), "arrival drift")
        a = dict(history=w.history, x=np.stack([q.x for q in traces]), frames=w.out, hist=w.hist,
                 pulls=np.asarray(w.pulls), resources=w.resources_sum, pairs=w.pairs_sum,
                 exposure=np.asarray(w.exposure), paths=np.concatenate([q.ids for q in traces]),
                 logp=np.concatenate([q.logp for q in traces]), count=np.array([len(q.ids) for q in traces]),
                 rates=rates, load=np.stack([q.load for q in traces]), offered=np.stack(offered),
                 measured=np.stack(measured), **{f: tape[f] for f in ("opening", "market", "indices")})
        equal(a["exposure"][:T], tape["exposure"][:T])
        equal(a["offered"][:, 2], tape["offered"][:, 2])
        summary = account(a["frames"], a["exposure"], row["total"])
        error = probabilities(net, traces[T:])
        pick = int(traces[T].ids[k])
        if pick == traces[T].x.size and pick == int(ep.traces[T].ids[k]):
            # In memory, for example, pulls is a list before np.savez conversion.
            laterow192.check_tape(a, {name: np.asarray(value) for name, value in tape.items()})
        report = lower(a["x"][T], w.s.work, a["offered"][T, 2], sizes)
        require(report["at_least_unfinished"] <= a["frames"][(T+1)*STEP-1, 4], "impossible bound")
        path = out/f"{arm}_{rep}_{mode}.npz"
        # Prefix and two entire opening steps are fixed in the conditional experiment.
        behavior = np.concatenate([np.zeros(sum(a["count"][:T])), conditional,
                                   *[q.logp for q in traces[T+1:]]])
        require(behavior.shape == a["logp"].shape, "missing conditional likelihood")
        with path.open("xb") as f:
            np.savez_compressed(f, **a, behavior_logp=behavior)
        return dict(mode=mode, rep=rep, seed=seed, next_cell=pick, stop=pick == traces[T].x.size,
                    stage12=pick//w.s.n == I, capacity=report, copies=int(a["x"][T].sum()),
                    raw_next_logp=traces[T].logp[k], behavior_next_logp=conditional[k],
                    max_error=error, ledger=row, file=path.name, sha=digest(path.read_bytes()),
                    trajectory=digest(b"".join(x.tobytes() for x in a.values())), **summary)


def compare(rows):
    result = {}
    for name in "ABC":
        arm = [r[name] for r in rows]
        result[name] = dict(stops=sum(d["stop"] for d in arm), stage12=sum(d["stage12"] for d in arm),
            step_over=sum(d["step"]["over"] for d in arm), later_over=sum(d["later"]["over"] for d in arm),
            all_over=sum(d["day_over"] for d in arm),
            unavoidable_over=sum(d["capacity"]["at_least_unfinished"] > 10000 for d in arm),
            mean_day_s=np.mean([d["day_s"] for d in arm]),
            mean_area={k: np.mean([d[k]["area"] for d in arm]) for k in ("step", "later", "suffix")})
    for left, right in ("BA", "CB", "CA"):
        delta = np.array([r[left]["day_s"]-r[right]["day_s"] for r in rows])
        largest = int(np.abs(delta).argmax())
        result[left+"_minus_"+right] = dict(day_s=delta, mean=delta.mean(), largest=largest,
            omitting_largest_s=np.delete(delta, largest).mean(), wins=int((delta < 0).sum()),
            ties=int((delta == 0).sum()), change_over=result[left]["all_over"]-result[right]["all_over"],
            area={k: [r[left][k]["area"]-r[right][k]["area"] for r in rows] for k in ("step", "later", "suffix")})
    return result


@torch.no_grad()
def case(row, model, out):
    arm = row["arm"]
    path = folder(audit.H7)/f"e{U:05d}_{IX}_{arm}.npz"
    require(digest(path.read_bytes()) == TAPES[arm], "changed H7 tape")
    tape = audit.tape(path, audit.H7, row)
    s = provision(draw("fit", IX))
    stream = s.exogenous(12*STEP)
    ep = h7.run(s, stream, *model, U, arm, argparse.Namespace(seed=row["seed"], steps=12))
    native = json.loads(json.dumps(ep.row, allow_nan=False, default=lambda x: x.tolist()))
    require(compat.row_bytes(native) == compat.row_bytes(row), "different original ledger")
    laterow192.check_tape(ep.tape, tape)
    audit.history.market_check(tape, row, model[3])
    error = probabilities(model[0], ep.traces)
    signal = probe(ep.traces[T], model[0])
    k = signal["prefix"]
    _, business, scale, _ = floor.recover("fit", IX, tape["history"], stream[0], T)
    sizes = scale[business == BUS[I]]
    original = account(tape["frames"], tape["exposure"], row["total"])
    bound = lower(tape["x"][T], s.work, tape["offered"][T, 2], sizes)
    require(bound["at_least_unfinished"] <= tape["frames"][(T+1)*STEP-1, 4], "invalid lower bound")
    result = dict(arm=arm, replay_error=error, original=original, capacity=bound, signal=signal,
                  forecast=tape["rates"][T, :, BUS[I]].sum(), arrivals_per_s=len(sizes)/7200.)
    write(out/f"initial_{arm}.json", result)
    if k is None:
        return dict(**result, status="no_site_after_first")
    rows = []
    with World(s, 12*STEP, tape=stream, management=config(s, 100.)) as root:
        for t in range(T):
            interrupt192.execute(root, ep.traces[t], tape, t, True)
        with (out/f"warm_{arm}.npz").open("xb") as f:
            np.savez_compressed(f, **interrupt192.entry(root))
        for rep in range(8):
            trials = {m: branch(out, root, model, ep, k, m, rep, sizes) for m in "ABC"}
            if not signal["can_stop"]:
                require(trials["A"]["trajectory"] == trials["B"]["trajectory"], "A/B must coincide")
            for a, b in ("AB", "AC", "BC"):
                if trials[a]["next_cell"] == trials[b]["next_cell"]:
                    require(trials[a]["trajectory"] == trials[b]["trajectory"], "different common suffix")
            write(out/f"pair_{arm}_{rep}.json", trials)
            rows.append(trials)
            print("arm", arm, "rep", rep, "complete", flush=True)
    return dict(**result, status="paired", summary=compare(rows))


def main(argv=None):
    cli = argparse.ArgumentParser(allow_abbrev=False)
    cli.add_argument("--run", required=True)
    cli.add_argument("--workers", type=int, default=1, choices=(1,))
    args = cli.parse_args(argv)
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    tick = time.perf_counter()
    meta, locked, proof = audit.sources()
    prefix = audit.field.prefix(folder(audit.H7), U)
    rows = [r for r in prefix["episodes"][-4:] if r["index"] == IX]
    require([r["arm"] for r in rows] == [0, 1], "wrong historical pair")
    model, weight = h7.frozen(audit.H7, U-1)
    require(weight == WEIGHT, "wrong pre-update checkpoint")
    out = start(args)
    cfg = read(out/"run.json")
    version = audit.version(meta, locked, audit.H7, cfg)
    require(cfg["argv"][1:3] == ["study192", "stopcase"] and "stopcase" in version["added_commands"],
            "wrong command")
    write(out/"inputs.json", dict(rows=rows, weight=weight, tapes=TAPES, history=prefix["info"],
          version=version, proof=proof, helper=digest(Path(floor.__file__).read_bytes()),
          protocol=digest(Path(audit.__file__).with_name("STOPCASE.md").read_bytes())))
    results = []
    for row in rows:
        try:
            results.append(case(row, model, out))
        except Exception as exc:
            write(out/"error.json", dict(arm=row["arm"], error=repr(exc)))
            raise
    write(out/"summary.json", dict(arms=results, seconds=time.perf_counter()-tick,
          inputs_sha=digest((out/"inputs.json").read_bytes()), run_sha=digest((out/"run.json").read_bytes())))
