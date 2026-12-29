"""Frozen H8 category-mass intervention. See research/REBUILD192/CATEGORY.md."""
import argparse
import json
import os
from pathlib import Path
import time

for var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[var] = "1"

import numpy as np
from scipy.special import logsumexp
import torch

from research.REBUILD192 import balanced_audit as audit, compatibility as compat, duration
from research.REBUILD192.paired_runs import digest, folder, read, require
from simulation.catalog192 import M, draw, provision, key
from simulation.world192 import STEP, World
from training import agent192 as agent, laterow192, stagebalance192 as h8
from training.management192 import config
from training.run192 import start, write
from training.weighttest192 import probabilities

ARMS = ("h8", "category")
AUDIT = range(19293080, 19293096)
WEIGHT = "a20d5f8a1686922108324bb4722ec6acfd99f876cd6d1700b7e298d239458efd"
SUMMARY = "50eb8f0cf76f90595fc5012c14f23aea0aba7b0242624940f8487431a6c2db61"
CPU = [3, 5, 7, 9]
OTHER = [0, 1, 2, 4, 6, 8, 10]


def balance(b, c, d, mask, x):
    """H8 plus one common shift on feasible cells of already covered stages."""
    scores = h8.balance(b, c, d, mask, x)
    live = mask[:-1].reshape(x.shape)
    seen = x.any(1)
    if live[~seen].any() and live[seen].any():
        require(not mask[-1], "STOP allowed before coverage")
        cells = np.flatnonzero(live & seen[:, None])
        ref = d[cells].copy()
        ref[:, CPU] = 0.
        reference = b[cells]+np.einsum("ij,ij->i", c[cells], ref)
        scores[cells] += logsumexp(reference)-logsumexp(scores[cells])
    return scores


class CategoryTrace(h8.AdjustedTrace):
    """A differentiable replay of the sampled path, including both mass normalizers."""
    def replay(self, net):
        b, c = net(self.z)
        pick, base = super().replay(lambda _: (b, c))
        chosen = torch.from_numpy(self.ids)
        entered = chosen.new_zeros((len(chosen), M))
        entered[1:].scatter_(1, (chosen[:-1]//self.x.shape[1])[:, None], 1)
        seen = entered.cumsum(0).gt(0).unsqueeze(-1)
        valid = torch.from_numpy(self.mask)
        live = valid[:, :-1].reshape(len(chosen), M, -1)
        covered = (seen & live).flatten(1)
        mixed = covered.any(1) & (~seen & live).flatten(1).any(1)
        if not mixed.any():
            return pick, base
        require(not valid[mixed, -1].any(), "invalid STOP")
        cells = covered[mixed]
        products = torch.from_numpy(self.dynamic)[mixed, :-1]*c[:-1]
        full = (b[:-1]+products.sum(-1)).masked_fill(~cells, -torch.inf)
        ref = (b[:-1]+products[:, :, OTHER].sum(-1)).masked_fill(~cells, -torch.inf)
        delta = ref.logsumexp(1)-full.logsumexp(1)
        # base is already normalized. A common per-prefix constant cancels.
        shift = torch.cat((cells, valid[mixed, -1:]), 1)*delta[:, None]
        updated = (base[mixed]+shift).log_softmax(1)
        out = base.index_copy(0, mixed.nonzero().flatten(), updated)
        return out.gather(1, chosen[:, None])[:, 0], out


@torch.no_grad()
def draw_trace(w, actor, response, rates, rng, market=None):
    """Same native Flow, legal extension and extended Gumbel race as H8."""
    s = w.s
    n, size = s.n, M*s.n
    z = agent.features(w, rates)
    b, c = (y.numpy() for y in actor(z))
    rates = np.ascontiguousarray(rates, dtype="d")
    mix = None
    if market is not None:
        require(not w.t, "unexpected opening")
        np.testing.assert_allclose(market.mean(0), rates.sum(0), rtol=1.e-12, atol=1.e-13)
        mix = h8.Mixture(s.work, w.caps[w.t, :n], response.table[0], market)
    lib = agent._flow()
    flow = lib.e192_flow(n, s.edges, *map(agent.ptr, (s.route, s.dst, s.entry, s.work, s.mb,
                                                      w.caps[w.t], rates, response.table)))
    if not flow:
        raise agent.native_error()
    prev = -1
    ids, lp, masks, dyn = [], [], [], []
    x = np.zeros((M, n), np.uint8)
    load = np.zeros(n+s.edges)
    lost, span = 0, 0.
    try:
        with agent.Prefix(s, w.pins) as prefix:
            for _ in range(size+1):
                mask = prefix.choices(prev).astype(bool)
                raw = np.zeros((size+1, 5), dtype="d")
                if lib.e192_next(flow, prev, agent.ptr(mask), agent.ptr(raw), agent.ptr(load)):
                    raise agent.native_error()
                if mix is not None and mask[:-1].any():
                    use = mask[:-1]
                    cpu = mix.delta().ravel()[use]
                    if len(market) == 1:
                        np.testing.assert_allclose(cpu, np.sinh(raw[:-1, 3][use])/40,
                                                   rtol=2.e-11, atol=2.e-12)
                    else:
                        raw[:-1, 3][use] = np.arcsinh(40*cpu)
                d = agent.contextual(raw, mask, n)
                scores = balance(b, c, d, mask, x)
                scores[~mask] = -np.inf
                shifted = scores-scores.max()
                valid = shifted[mask]
                require(len(valid) and np.isfinite(valid).all(), "nonfinite scores")
                span = max(span, -float(valid.min()))
                vanish = int((np.exp(valid) == 0).sum())
                lost += vanish
                normal = np.logaddexp.reduce(valid) if vanish else np.log(np.exp(shifted).sum())
                j = int(np.argmax(scores+agent.race(rng, len(scores))))
                require(mask[j], "illegal selection")
                ids.append(j)
                masks.append(mask)
                dyn.append(d)
                lp.append(shifted[j]-normal)
                if j == size:
                    break
                x.flat[j] = 1
                if mix is not None:
                    mix.add(*divmod(j, n))
                prev = j
    finally:
        lib.e192_finish(flow)
    require(ids[-1] == size, "missing STOP")
    w.check(x)
    if mix is not None:
        np.testing.assert_allclose(mix.load.mean(0), load[:n], rtol=1.e-12, atol=1.e-13)
    return CategoryTrace(z, np.stack(masks), np.stack(dyn), np.asarray(ids), np.asarray(lp),
                         x, load, False, lost, span)


def episode(s, stream, model, spec, sampler):
    actor, forecast, response, counts, beta = model
    opening = h8.sensor(s)
    fore = h8.Opening(forecast, opening, beta)
    arm, update, seed = (spec[k] for k in ("arm", "update", "seed"))
    rates, traces, offered, measured, errors = [], [], [], [], []
    begin = time.perf_counter()
    acting = engine = 0.
    with World(s, 12*STEP, tape=stream, management=config(s, 100.)) as w, torch.no_grad():
        for t in range(12):
            tick = time.perf_counter()
            rate = h8.estimate(fore, w.history[:w.t]).double().numpy()
            rates.append(rate)
            if not t:
                market, ids = h8.integrate(s.split, s.index, counts, rate.sum(0))
                if beta is not None:
                    np.testing.assert_array_equal(rate, fore.cold[0].numpy())
            rng = np.random.default_rng(key(s.split, s.index, ("actor", seed, arm, t)))
            tr = sampler(w, actor, response, rate, rng, market if not t else None)
            errors.append(probabilities(actor, [tr]))
            tr.forced = int(tr.mask[-1].sum() == 1)
            tr.mask = tr.dynamic = tr.z = None
            traces.append(tr)
            acting += time.perf_counter()-tick
            tick = time.perf_counter()
            initial = w.residual[:, 1].copy()
            w.advance(tr.x)
            np.testing.assert_array_equal(w.previous, tr.x)
            work = w.last[0][:, 1]
            cap = w.caps[w.t-STEP:w.t].sum(0)*900.
            measured.append(((initial+work)/cap)[:len(tr.load)])
            offered.append(np.stack((initial, work, cap)))
            engine += time.perf_counter()-tick
        row = w.summary()
        row.update(seed=seed, steps=12, arm=arm, index=s.index, split=s.split, update=update,
                   exp_underflow=sum(q.underflow for q in traces), max_logit_spread=max(q.max_range for q in traces),
                   nodes=s.n, copies=np.mean([q.x.sum() for q in traces]), forced=sum(q.forced for q in traces),
                   reward=-row["delay"]/(1+row["delay"]), raw_return=-row["delay"], actor_s=acting,
                   engine_s=engine, wall_s=time.perf_counter()-begin, observations=len(counts),
                   integration_error=errors[0])
        tape = dict(history=w.history, x=np.stack([q.x for q in traces]), frames=w.out, hist=w.hist,
                    pulls=np.asarray(w.pulls), resources=w.resources_sum, pairs=w.pairs_sum,
                    exposure=np.asarray(w.exposure), paths=np.concatenate([q.ids for q in traces]),
                    logp=np.concatenate([q.logp for q in traces]), count=np.array([len(q.ids) for q in traces]),
                    rates=np.asarray(rates), load=np.stack([q.load for q in traces]),
                    measured=np.stack(measured), offered=np.stack(offered), market=market, indices=ids, opening=opening)
    return row, tape, errors


def sha(path):
    return digest(path.read_bytes())


def historical():
    path = folder("laterow_a")
    require(sha(path/"summary.json") == SUMMARY, "different laterow evidence")
    summary = read(path/"summary.json")
    require(sha(path/"inputs.json") == summary["inputs_sha"], "changed inputs")
    inputs = read(path/"inputs.json")
    logs = audit.field.prefix(folder(audit.H8), 752)
    chosen = [r for r in logs["episodes"][2048:] if r["backlog"] > 10000]
    require(chosen == inputs["cases"] and len(chosen) == 9, "different historical episodes")
    specs = []
    for row, case in zip(chosen, summary["cases"], strict=True):
        require(all(row[k] == case[k] for k in ("index", "arm", "update", "total"))
                and sha(path/case["file"]) == case["sha"], "case mismatch")
        stage = case["dominant_stage"]
        specs.append(dict(row=row, kind=case["dominant"], stage=stage, step=case["step"],
                          singleton=len(case["stages"][str(stage)]["sites"]) == 1,
                          weight=case["weight_sha"], tape=case["archive_sha"]))
    require(sum(s["kind"] == "cpu" for s in specs) == 7 and
            sum(s["kind"] == "cpu" and s["singleton"] for s in specs) == 5, "original case count")
    return specs


def describe(row, tape, errors, ref):
    n = row["nodes"]
    e = tape["exposure"]
    parts = np.stack((e[:, :n].sum(1), e[:, n:-33].sum(1), e[:, -33:-1].sum(1), e[:, -1]), axis=1)
    np.testing.assert_allclose(parts.sum(0)/row["requests"], [*row["cpu_wire_radio"], row["startup"]],
                               rtol=2.e-8, atol=1.e-8)
    peak = tape["frames"][:, 4].reshape(12, STEP).max(1)
    drain = float(row["elapsed_physical"]-86400)
    out = dict(**row, errors=errors, drain_s=drain, stable=row["backlog"] <= 10000 and drain <= 900,
               severe=int(row["backlog"] > 10000), peaks=peak, cpu_wire_radio_start=parts,
               over_steps=np.flatnonzero(peak > 10000), step_logp=np.add.reduceat(
                   tape["logp"], np.r_[0, tape["count"].cumsum()[:-1]]))
    if ref["kind"] != "audit":
        step, stage = ref["step"], ref["stage"]
        end = tape["count"].cumsum()[step]
        cells = tape["paths"][end-tape["count"][step]:end-1]
        out["original_step"] = dict(step=step, stage=stage, severe=bool(peak[step] > 10000),
                                    first_1based=int(np.flatnonzero(cells//n == stage)[0])+1,
                                    nodes=np.flatnonzero(tape["x"][step, stage]), copies=len(cells))
    return out


def case(ref, out):
    row = ref["row"]
    i, arm, u = row["index"], row["arm"], row["update"]
    model, weight = h8.frozen(audit.H8, u-1 if u is not None else 768)
    require(weight == ref["weight"], "wrong checkpoint")
    s = provision(draw(row["split"], i))
    stream = s.exogenous(12*STEP)
    label = f"{row['split']}_{u}_{i}_{arm}"
    doc = dict(label=label, index=i, kind=ref["kind"], singleton=ref["singleton"], weight=weight)
    for name, sampler in zip(ARMS, (h8.draw_trace, draw_trace)):
        r, tape, errors = episode(s, stream, model, row, sampler)
        if name == "h8":
            if u is not None:
                source = folder(audit.H8)/f"e{u:05d}_{i}_{arm}.npz"
                require(sha(source) == ref["tape"], "changed source archive")
                native = json.loads(json.dumps(r, allow_nan=False, default=lambda x: x.tolist()))
                require(compat.row_bytes(native) == compat.row_bytes(row), "baseline row mismatch")
                with np.load(source, allow_pickle=False) as z:
                    laterow192.check_tape(tape, dict(z))
            before, base = r, tape
        else:
            require(audit.history.identity(before, base) == audit.history.identity(r, tape), "input drift")
            for k in ("market", "indices", "rates", "history", "opening"):
                np.testing.assert_array_equal(base[k], tape[k])
            doc["changed_cells"] = (base["x"] != tape["x"]).sum((1, 2))
        path = out/f"{label}_{name}.npz"
        with path.open("xb") as f:
            np.savez_compressed(f, **tape)
        saved = audit.prior.tape(path, audit.H7, r)
        laterow192.check_tape(tape, saved)
        audit.history.market_check(saved, r, model[3])
        doc[name] = dict(**describe(r, saved, errors, ref), file=path.name, sha=sha(path))
    doc["delay_change_s"] = doc["category"]["delay"]-doc["h8"]["delay"]
    write(out/f"{label}.json", doc)
    return doc


def compare(rows):
    if not rows:
        return dict(episodes=0)
    n = sum(d["h8"]["requests"] for d in rows)
    result = dict(episodes=len(rows), systems=len({d["index"] for d in rows}), requests=n)
    for k in ARMS:
        cases = [d[k] for d in rows]
        metrics = duration.point(cases)
        metrics.update(unstable=sum(not r["stable"] for r in cases),
                       over_steps=sum(len(r["over_steps"]) for r in cases),
                       cpu_wire_radio_start_s=np.sum([r["cpu_wire_radio_start"] for r in cases], axis=(0, 1))/n)
        if rows[0]["kind"] != "audit":
            metrics["original_step_over"] = sum(r["original_step"]["severe"] for r in cases)
        result[k] = metrics
    result.update(relative=result["category"]["weighted_s"]/result["h8"]["weighted_s"]-1,
                  change_s=result["category"]["weighted_s"]-result["h8"]["weighted_s"],
                  new_unstable=[d["label"] for d in rows if d["h8"]["stable"] and not d["category"]["stable"]],
                  new_severe=[d["label"] for d in rows if not d["h8"]["severe"] and d["category"]["severe"]],
                  worse=[d["label"] for d in rows if d["delay_change_s"] > 0])
    if rows[0]["kind"] == "audit":
        pairs = [(d["h8"], d["category"]) for d in rows]
        result["paired"] = duration.relative(pairs, 4096)
        if len(rows) > 1:
            result["delete_one_s"] = {a["index"]: (result["change_s"]*n-b["total"]+a["total"]) /
                                      (n-a["requests"]) for a, b in pairs}
    return result


def screen(cpu, fresh, stable):
    return bool(all(cpu["category"][k] < cpu["h8"][k] for k in
                    ("original_step_over", "severe", "unstable", "weighted_s"))
                and not fresh["new_unstable"] and fresh["relative"] <= .02
                and stable["episodes"] and stable["relative"] <= .02)


def summary(rows):
    historical = [d for d in rows if d["kind"] != "audit"]
    cpu = [d for d in historical if d["kind"] == "cpu"]
    new = [d for d in rows if d["kind"] == "audit"]
    require(len(cpu) == 7 and len(historical) == 9 and [d["index"] for d in new] == list(AUDIT)
            and len({d["label"] for d in rows}) == 25, "incomplete or repeated systems")
    groups = dict(history_all=compare(historical), cpu=compare(cpu),
                  cpu_single=compare([d for d in cpu if d["singleton"]]),
                  wire=compare([d for d in historical if d["kind"] == "wire"]),
                  audit=compare(new), baseline_stable=compare([d for d in new if d["h8"]["stable"]]),
                  both_stable=compare([d for d in new if all(d[k]["stable"] for k in ARMS)]),
                  both_at_most_20=compare([d for d in new if all(d[k]["backlog"] <= 20 for k in ARMS)]))
    return dict(groups=groups, deployments=2*12*len(rows),
                max_error=max(max(d[k]["errors"]) for k in ARMS for d in rows),
                consider_from_scratch=screen(groups["cpu"], groups["audit"], groups["both_stable"]))


def main(argv=None):
    cli = argparse.ArgumentParser(allow_abbrev=False)
    cli.add_argument("--run", required=True)
    cli.add_argument("--workers", type=int, default=1, choices=(1,))
    args = cli.parse_args(argv)
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    start_time = time.perf_counter()
    meta, locked, anchor, proof = audit.sources()
    specs = historical()
    require(sha(folder(audit.H8)/"w00768.pt") == WEIGHT, "wrong H8-768")
    specs.extend(dict(kind="audit", weight=WEIGHT, singleton=None,
                      row=dict(index=i, seed=key("audit", i, "eval"), arm=0, split="audit", update=None))
                 for i in AUDIT)
    out = start(args)
    cfg = read(out/"run.json")
    version = audit.prior.version(meta, locked, audit.H8, cfg)
    audit.check_version(version, cfg["hashes"], anchor)
    require(cfg["argv"][1:3] == ["study192", "category"] and "category" in version["added_commands"],
            "use committed study command")
    write(out/"inputs.json", dict(specs=specs, laterow_sha=SUMMARY, source=proof, version=version,
                                 protocol_sha=sha(Path(audit.__file__).with_name("CATEGORY.md"))))
    rows = []
    for spec in specs:
        try:
            rows.append(case(spec, out))
            print(rows[-1]["label"], len(rows), "/", len(specs), round(time.perf_counter()-start_time, 1),
                  flush=True)
        except Exception as exc:
            write(out/"error.json", dict(spec=spec, completed=len(rows), error=repr(exc)))
            raise
    report = summary(rows)
    report.update(inputs_sha=sha(out/"inputs.json"), run_sha=sha(out/"run.json"),
                  cases={d["label"]: sha(out/(d["label"]+".json")) for d in rows},
                  seconds=time.perf_counter()-start_time)
    write(out/"summary.json", report)
