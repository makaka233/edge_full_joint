"""Frozen, post-hoc H6 forks. See research/REBUILD192/INTERRUPT.md."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import io
import json
import os
from pathlib import Path
import time

for var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[var] = "1"

import numpy as np
import torch

from research.REBUILD192 import availability_audit as availability
from simulation.catalog192 import M, draw, key, provision
from simulation.world192 import OUT, ROOT, STEP, World
from training import agent192 as actor, ensemble192 as ensemble
from training.management192 import config
from training.run192 import start, write


BASE = OUT / "h6_dev_36_1536"
AUDIT = OUT / "availability_a"
LABEL = "h6_joint-1536-base"
WEIGHT = "d64fec3378d159765a9cc7a411cccfd1c70b4677ca44ed0f482e60ec06f4fc1c"
DLL = "423c680b726b21f4022bd49fb7b6dcf48efacb9c16ff3f1ba68bf70f79f92d54"
MANIFEST = "013e31fc5e05e9ae4dfe007f98fecf88d8d4b44b769f49298572ff37f6c66e16"
SEGMENTS = "77f7358feda9fb972d7b3890fc139bcdc3e398a86cf0e0d7f39b1a0e7716afec"
CASES = {39: (26, 125), 40: (219, 193)}
STAGE, HORIZON, LENGTH, TRIALS = 18, 336, 12, 12
ARMS = ("suffix", "row", "whole")
equal = np.testing.assert_array_equal


def require(ok, why):
    if not ok:
        raise ValueError(why)


def checked(path, expected):
    raw = path.read_bytes()
    require(sha256(raw).hexdigest() == expected, "changed input " + str(path))
    return raw


def inputs(folder, weight):
    sources = json.loads(checked(AUDIT / "sources.json", MANIFEST))
    def stamped(path):
        return sources[path.relative_to(ROOT).as_posix()]
    checked(Path(availability.__file__), stamped(Path(availability.__file__)))
    require(json.loads(checked(BASE / "sources.json", stamped(BASE / "sources.json"))) ==
            {LABEL: WEIGHT} and weight == WEIGHT, "wrong H6 weights")
    before = json.loads(checked(BASE / "run.json", stamped(BASE / "run.json")))
    now = json.loads((folder / "run.json").read_bytes())
    require(before["dll"] == now["dll"] and
            all(now["hashes"].get(k) == v for k, v in before["hashes"].items()), "source drift")
    checked(OUT / "native" / now["dll"], DLL)
    records = [json.loads(x) for x in checked(AUDIT / "segments.jsonl", SEGMENTS).splitlines()]
    cases = [x for x in records if x["group"] == "long"]
    require(len(cases) == 2 and {x["system"] for x in cases} == set(CASES), "case inventory")
    refs = {}
    for x in cases:
        ix = x["system"]
        t, k = CASES[ix]
        require(x["t"] == t and x["matched"] and x["stage"] == STAGE and
                x["warning"]["prefix"] == k and x["end"] < (t+LENGTH)*STEP, "wrong warning")
        meta = BASE / f"{ix}.json"
        tape = BASE / f"{ix}_{LABEL}_0.npz"
        refs[ix] = dict(row=json.loads(checked(meta, stamped(meta)))[LABEL][0],
                        warning=x["warning"], archive=stamped(tape), meta=stamped(meta))
    extra = [Path(__file__), ROOT / "training/deployment.py", ROOT / "research/REBUILD192/INTERRUPT.md",
             Path(availability.__file__)]
    write(folder / "sources.json", dict(weight=weight, dll_sha256=DLL, manifest=MANIFEST,
          segments=SEGMENTS, reference=before["revision"], cases=refs,
          hashes={p.relative_to(ROOT).as_posix(): sha256(p.read_bytes()).hexdigest() for p in extra}))
    return refs


def seed(ix, step, arm="reference", rep=0):
    if arm == "reference":
        return key("dev", ix, ("actor", key("dev", ix, "eval"), 0, step))
    require(arm in ARMS and 0 <= rep < TRIALS, "bad trial")
    return key("audit", ix, ("interrupt-H6-1536", step, "whole" if arm == "whole" else "prefix", rep))


def pick(scores, mask, noise, n, row=None):
    """Exactly one decision. The conditional distribution uses legal sites in row only."""
    legal = np.where(mask, scores, -np.inf)
    require(np.isfinite(legal[mask]).all() and mask.any(), "invalid scores")
    if row is None:
        return int(np.argmax(legal + noise))
    sl = slice(row*n, (row+1)*n)
    require(0 <= row < M and mask[sl].any(), "no legal site at intervention")
    return sl.start + int(np.argmax(legal[sl] + noise[sl]))


def intervene(w, net, response, rates, rng, fixed, condition):
    """Replay exactly fixed cells, then race with fresh words. Never edit an action matrix."""
    s = w.s
    n, lib = s.n, actor._flow()
    size = M*n
    require(response.extend and not response.scale and not response.unit and w.t > 0, "not warm H6")
    require(not (fixed//n == STAGE).any(), "target already covered")
    b, c = (v.numpy() for v in net(actor.features(w, rates)))
    require(c.shape == (size+1, 11), "wrong policy")
    rates = np.ascontiguousarray(rates, dtype="d")
    load = np.empty(n+s.edges)
    ids = []
    h = lib.e192_flow(n, s.edges, *map(actor.ptr, (s.route, s.dst, s.entry, s.work, s.mb,
                                                  w.caps[w.t], rates, response.table)))
    if not h:
        raise actor.native_error()
    try:
        with actor.Prefix(s, w.pins) as prefix:
            prev = -1
            for j in range(size+1):
                mask = prefix.choices(prev).astype(bool)
                raw = np.zeros((size+1, 5))
                if lib.e192_next(h, prev, actor.ptr(mask), actor.ptr(raw), actor.ptr(load)):
                    raise actor.native_error()
                if j < len(fixed):
                    cell = int(fixed[j])
                    require(0 <= cell < size, "invalid frozen prefix")
                else:
                    d = actor.contextual(raw, mask, n)
                    logits = b + np.einsum("ij,ij->i", d, c)
                    row = STAGE if j == len(fixed) and condition else None
                    cell = pick(logits, mask, actor.race(rng, size+1), n, row)
                require(mask[cell], "illegal prefix transition")
                ids.append(cell)
                if cell == size:
                    break
                prev = cell
    finally:
        lib.e192_finish(h)
    require(ids[-1] == size, "missing STOP")
    # Production fixed replay verifies every native mask, coverage, capacity and the unchanged load.
    tr = actor.sample(w, net, response, rates, None, fixed=ids)
    equal(tr.ids, ids)
    equal(tr.load, load)
    return tr


def probe(tr, net, k, condition=False):
    """Measure row mass in log space, even when its linear probability underflows."""
    n = tr.x.shape[1]
    sl = slice(STAGE*n, (STAGE+1)*n)
    require(0 <= k < len(tr.ids) and not (tr.ids[:k]//n == STAGE).any(), "bad prefix")
    b, c = (v.numpy() for v in net(tr.z))
    scores = b + np.einsum("ij,ij->i", tr.dynamic[k], c)
    logits = np.where(tr.mask[k], scores, -np.inf)
    row = logits[sl]
    support = np.flatnonzero(np.isfinite(row))
    require(len(support) and np.isfinite(logits[tr.ids[k]]), "missing support")
    norm = np.logaddexp.reduce(row)
    logmass = float(norm - np.logaddexp.reduce(logits))
    logp = tr.logp.copy()
    logp[:k] = 0.
    if condition:
        require(tr.ids[k]//n == STAGE, "conditional draw outside row")
        logp[k] = logits[tr.ids[k]] - norm
        np.testing.assert_allclose(logp[k], tr.logp[k]-logmass, atol=1.e-7, rtol=0.)
    return logp, dict(prefix=k, next_cell=int(tr.ids[k]), row_logmass=logmass, sites=support,
                      conditional_site_logp=row[support]-norm)


def replay(tr, net):
    chosen, _ = tr.replay(net)
    err = float(np.abs(chosen.numpy()-tr.logp).max())
    require(err <= 1.e-7, "H6 trajectory logp drift")
    n = tr.x.size
    require(tr.ids[-1] == n and len(np.unique(tr.ids)) == len(tr.ids) and
            tr.mask[np.arange(len(tr.ids)), tr.ids].all(), "invalid path")
    equal(np.sort(tr.ids[:-1]), np.flatnonzero(tr.x))
    return err


def select(w, model, tape, offsets, t, mode="reference", rep=0):
    net, fore, response, counts = model
    ix = w.s.index
    start_step, k = CASES[ix]
    rate = actor.estimate(fore, w.history[:w.t]).double().numpy()
    equal(rate, tape["rates"][t])  # arrivals are external, actions/states can differ
    dispatch = mode if t == start_step else "reference"
    word = seed(ix, t, dispatch, rep)
    rng = np.random.default_rng(word)
    if t == 0:
        market, indices = ensemble.integrate("dev", ix, counts, rate.sum(0))
        equal(market, tape["market"])
        equal(indices, tape["indices"])
        tr, _ = ensemble.policy(w, net, response, rate, rng, market)
    elif dispatch in ("row", "suffix"):
        fixed = tape["paths"][offsets[t]:offsets[t]+k]
        tr = intervene(w, net, response, rate, rng, fixed, dispatch == "row")
        equal(tr.ids[:k], fixed)
        equal(tr.logp[:k], tape["logp"][offsets[t]:offsets[t]+k])
    else:
        tr = actor.sample(w, net, response, rate, rng)
    if mode == "reference":
        sl = slice(offsets[t], offsets[t+1])
        equal(tr.ids, tape["paths"][sl])
        equal(tr.logp, tape["logp"][sl])
        equal(tr.load, tape["load"][t])
        equal(tr.x, tape["x"][t])
    return tr, rate, word, replay(tr, net)


def execute(w, tr, tape, t, reference, early_drain=False):
    require(w.t == t*STEP, "wrong clock")
    block = slice(w.t, w.t+STEP)
    live = w.residual[:, 1].copy()
    w.advance(tr.x)
    equal(w.previous, tr.x)
    equal(w.history[block], tape["history"][block])
    capacity = w.caps[block].sum(0)*900.
    admitted = w.last[0][:, 1]
    offered = np.stack((live, admitted, capacity))
    measured = ((live+admitted)/capacity)[:len(tr.load)]
    if reference:
        equal(w.pulls[-1], tape["pulls"][t])
        if early_drain:
            # Settlement appends charges and completions to the last frame.
            end = block.stop-1
            equal(w.out[block.start:end], tape["frames"][block.start:end])
            equal(w.out[end, [0, 4, 18]], tape["frames"][end, [0, 4, 18]])
        else:
            equal(w.out[block], tape["frames"][block])
            equal(w.exposure[-1], tape["exposure"][t])
            equal(offered, tape["offered"][t])
            equal(measured, tape["measured"][t])
    return offered, measured


def compare_warning(got, expected):
    """Independent source reconstructs only the opening frames of the exogenous CPU field."""
    if isinstance(expected, dict):
        require(got.keys() == expected.keys(), "warning fields changed")
        for key_, value in expected.items():
            compare_warning(got[key_], value)
    elif isinstance(expected, float) or isinstance(expected, list) and expected and isinstance(expected[0], float):
        np.testing.assert_allclose(got, expected, rtol=1.e-12, atol=1.e-13)
    else:
        equal(got, expected)


def original(w, tape, model, offsets, ref):
    """Advance the common trunk once. Reproduce the uninterrupted 336-step archive on a copy."""
    t0, k = CASES[w.s.index]
    worst, digests = 0., []
    for t in range(t0):
        tr, _, _, err = select(w, model, tape, offsets, t)
        worst = max(worst, err)
        execute(w, tr, tape, t, True)
    with w.branch() as full:
        for t in range(t0, HORIZON):
            tr, rate, _, err = select(full, model, tape, offsets, t)
            worst = max(worst, err)
            if t == t0:
                _, warnings = availability.scan(w.s, tr.ids[:-1], rate.sum(0), w.caps[w.t, :w.s.n])
                require(len(warnings) == 1, "warning not reproduced")
                compare_warning(warnings[0], ref["warning"])
                _, signal = probe(tr, model[0], k)
            execute(full, tr, tape, t, True)
            if t < t0+LENGTH:
                digests.append(int(full.digest[0]))
        equal(full.resources_sum, tape["resources"])
        equal(full.pairs_sum, tape["pairs"])
        equal(full.hist, tape["hist"])
        summary = full.summary()
        for name, value in summary.items():
            equal(value, ref["row"][name])
    return dict(replay=worst, summary=summary, signal=signal, external=digests)


def account(before, frames, exposure, total, prior_live):
    """Incremental area includes only the remaining time of previously admitted work."""
    require(len(frames) == STEP*LENGTH and len(exposure) == LENGTH, "incomplete window")
    new = int(frames[:, 0].sum())
    require(new > 0 and new+prior_live == int(frames[:, 1].sum()) and frames[-1, 23] == 0,
            "request inventory")
    equal(prior_live+np.cumsum(frames[:, 0]-frames[:, 1]), frames[:, 23])
    equal(frames[:-1, 4], frames[:-1, 23])
    costs = frames[:, 3].reshape(LENGTH, STEP).sum(1)
    require(np.isfinite(costs).all() and (costs >= 0).all(), "invalid cost")
    np.testing.assert_allclose(costs, exposure.sum(1), rtol=2.e-8, atol=1.e-7)
    area = float(costs.sum())
    np.testing.assert_allclose(before+area, total, rtol=1.e-8, atol=1.e-7)
    peak = frames[:, 4].reshape(LENGTH, STEP).max(1).astype(np.int64)
    return dict(new=new, prior_live=prior_live, post_area=area, post_area_per_new=area/new,
                costs=costs, peaks=peak, peak=int(peak.max()), severe=bool((peak > 10000).any()),
                step_severe=bool(peak[0] > 10000), over_frames=int((frames[:, 4] > 10000).sum()),
                drain_s=frames[-1, 19]-frames[-1, 18])


def entry(w):
    return dict(pins=w.pins, previous=w.previous, cached=w.cached, live=w.residual,
                last_resources=w.last[0], last_pairs=w.last[1], last_frames=w.last[2],
                digest=w.digest, hist=w.hist, caps=w.caps[w.t:w.t+LENGTH*STEP],
                cdf=w.cdf[w.t:w.t+LENGTH*STEP])


def branch(w, tape, model, offsets, baseline, mode, rep, folder):
    ix = w.s.index
    t0, k = CASES[ix]
    end = (t0+LENGTH)*STEP
    label = f"{ix}_{mode}_{rep:02d}"
    data = {name: [] for name in ("x", "rates", "load", "offered", "measured", "count",
                                  "paths", "logp", "behavior_logp", "keys", "external", "error")}
    start_time = time.perf_counter()
    with w.branch(end) as c:
        for t in range(t0, t0+LENGTH):
            tr, rate, word, err = select(c, model, tape, offsets, t, mode, rep)
            behavior = tr.logp
            if t == t0:
                row = tr.x[STAGE]
                original_x = tape["x"][t]
                first = int(np.flatnonzero(tr.ids//w.s.n == STAGE)[0])
                info = dict(mode=mode, rep=rep, seed=word, first=first, sites=np.flatnonzero(row),
                            copies=int(row.sum()), total_copies=int(tr.x.sum()),
                            difference=int(np.count_nonzero(tr.x != original_x)))
                if mode in ("suffix", "row"):
                    behavior, signal = probe(tr, model[0], k, mode == "row")
                    for name in ("sites", "row_logmass", "conditional_site_logp"):
                        equal(signal[name], baseline["signal"][name])
                    info["choice"] = signal["next_cell"]
                info.update(actor_logp=tr.lp, behavior_logp=behavior.sum())
            offered, measured = execute(c, tr, tape, t, mode == "reference", t == t0+LENGTH-1)
            require(int(c.digest[0]) == baseline["external"][t-t0], "external request hash changed")
            for name, value in dict(x=tr.x, rates=rate, load=tr.load, offered=offered, measured=measured,
                                    count=len(tr.ids), paths=tr.ids, logp=tr.logp, behavior_logp=behavior,
                                    keys=word, external=int(c.digest[0]), error=err).items():
                data[name].append(value)
        row = c.summary()
        frames = c.out[w.t:end]
        exposure = np.array(c.exposure[t0:])
        before = float(w.out[:w.t, 3].sum())
        prior = int(w.out[w.t-1, 4])
        info.update(account(before, frames, exposure, row["total"], prior))
        info.update(label=label, stream=row, replay=max(data["error"]))
        for name in ("paths", "logp", "behavior_logp"):
            data[name] = np.concatenate(data[name])
        for name in ("keys", "external"):
            data[name] = np.array(data[name], dtype=np.uint64)
        file = folder / (label+".npz")
        np.savez_compressed(file, **data, frames=frames, history=c.history[w.t:end], exposure=exposure,
                            pulls=c.pulls[t0:], hist=c.hist, resources=c.resources_sum, pairs=c.pairs_sum)
        info.update(archive=sha256(file.read_bytes()).hexdigest(), seconds=time.perf_counter()-start_time)
        write(folder / (label+".json"), info)
        return info


def contrast(rows):
    """Repeated noise draws conditional on one state. Do not pool these as independent systems."""
    ref = rows[0]
    require(ref["mode"] == "reference" and len(rows) == 1+TRIALS*len(ARMS), "incomplete case")
    require(len({(r["new"], r["prior_live"], r["stream"]["hash"], r["stream"]["requests"])
                 for r in rows}) == 1, "branch population differs")
    by_arm = {}
    report = {}
    for arm in ARMS:
        arm_rows = sorted((r for r in rows if r["mode"] == arm), key=lambda r:r["rep"])
        require([r["rep"] for r in arm_rows] == list(range(TRIALS)), "missing trial")
        by_arm[arm] = arm_rows
        costs = np.array([r["post_area"] for r in arm_rows])
        totals = np.array([r["stream"]["total"] for r in arm_rows])
        # Check small paired deltas against a roundoff bound on the two large operands.
        absolute = 1.e-7 + 128*np.spacing(max(ref["stream"]["total"], float(totals.max())))
        np.testing.assert_allclose(costs-ref["post_area"], totals-ref["stream"]["total"],
                                   atol=absolute, rtol=1.e-8)
        report[arm] = dict(trials=TRIALS, severe=sum(r["severe"] for r in arm_rows),
                           step_severe=sum(r["step_severe"] for r in arm_rows),
                           solitary=sum(r["copies"] == 1 for r in arm_rows),
                           rescued=sum(not r["severe"] and r["post_area"] < ref["post_area"]
                                       for r in arm_rows),
                           post_area_quantiles=np.quantile(costs, [0., .25, .5, .75, 1.]),
                           mean_post_area=costs.mean(), mean_post_area_per_new=costs.mean()/ref["new"],
                           mean_stream_delay=totals.mean()/ref["stream"]["requests"],
                           change_per_new=(costs.mean()-ref["post_area"])/ref["new"])
    pairs = []
    for a, b in zip(by_arm["row"], by_arm["suffix"]):
        require(a["seed"] == b["seed"], "wrong pairing")
        if a["choice"] == b["choice"]:
            equal(a["costs"], b["costs"])
            equal(a["peaks"], b["peaks"])
        pairs.append(dict(rep=a["rep"], area_delta=a["post_area"]-b["post_area"],
                          severe_delta=int(a["severe"])-int(b["severe"]),
                          step_area_delta=a["costs"][0]-b["costs"][0]))
    delta = np.array([p["area_delta"] for p in pairs])
    report["row_minus_suffix"] = dict(pairs=pairs, mean_area=delta.mean(),
        delta_per_new=delta.mean()/ref["new"], wins=int((delta < 0).sum()),
        losses=int((delta > 0).sum()), severe_delta=sum(p["severe_delta"] for p in pairs))
    return report


@torch.no_grad()
def case(ix, model, ref, folder):
    started = time.perf_counter()
    raw = checked(BASE / f"{ix}_{LABEL}_0.npz", ref["archive"])
    with np.load(io.BytesIO(raw), allow_pickle=False) as archive:
        tape = {k: archive[k] for k in archive.files}
    offsets = np.r_[0, tape["count"].cumsum()]
    require(len(offsets) == HORIZON+1 and offsets[-1] == len(tape["paths"]) == len(tape["logp"]),
            "incomplete archive")
    s = provision(draw("dev", ix))
    with World(s, HORIZON*STEP, management=config(s, 100.)) as w:
        original_run = original(w, tape, model, offsets, ref)
        t0, k = CASES[ix]
        state = {k_: v.copy() for k_, v in entry(w).items()}
        root = folder / f"{ix}_origin.npz"
        np.savez_compressed(root, **state)
        original_run.update(ix=ix, step=t0, prefix=k, area_before=float(w.out[:w.t, 3].sum()),
                            origin=sha256(root.read_bytes()).hexdigest())
        write(folder / f"{ix}_original.json", original_run)
        print(ix, "original matched", round(time.perf_counter()-started, 1), flush=True)
        rows = []
        plan = [("reference", 0)]+[(arm, rep) for rep in range(TRIALS) for arm in ARMS]
        for mode, rep in plan:
            rows.append(branch(w, tape, model, offsets, original_run, mode, rep, folder))
            if mode == "reference":
                require(rows[0]["severe"] and rows[0]["step_severe"], "original loss not reproduced")
            if mode == ARMS[-1]:
                print(ix, "rep", rep, round(time.perf_counter()-started, 1), flush=True)
        for k_, value in entry(w).items():
            equal(value, state[k_])
        require(w.t == STEP*t0, "trunk mutated")
    report = dict(ix=ix, step=t0, prefix=k, reference=rows[0], summary=contrast(rows),
                  max_error=max([original_run["replay"]]+[r["replay"] for r in rows]),
                  seconds=time.perf_counter()-started)
    write(folder / f"{ix}.json", report)
    return report


def main(argv):
    cli = argparse.ArgumentParser(allow_abbrev=False)
    cli.add_argument("--run", required=True)
    cli.add_argument("--workers", type=int, choices=(1, 2), default=1)
    args = cli.parse_args(argv)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    begin = time.perf_counter()
    model, weight = ensemble.frozen("h6_joint", 1536)
    folder = start(args)
    refs = inputs(folder, weight)
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        results = list(pool.map(lambda ix: case(ix, model, refs[ix], folder), CASES))
    files = {p.name: sha256(p.read_bytes()).hexdigest() for p in sorted(folder.iterdir()) if p.is_file()}
    write(folder / "summary.json", dict(cases=results, weight=weight, trials=TRIALS,
          window=LENGTH, stage=STAGE, deployments=len(CASES)*(HORIZON+LENGTH*(1+TRIALS*len(ARMS))),
          hashes=files, seconds=time.perf_counter()-begin))
