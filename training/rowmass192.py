"""H5 conditional row mass assay, no training. See research/REBUILD192/ROW_MASS.md."""
import argparse
import json
import os
from pathlib import Path
import time

for var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[var] = "1"

import numpy as np
import torch

from research.REBUILD192 import ensemble_audit as source, h6_audit as audit
from research.REBUILD192.compatibility import row_bytes
from research.REBUILD192.paired_runs import digest, folder, read
from simulation.catalog192 import M, draw, provision, key
from simulation.world192 import STEP, World
from training import agent192 as policy
from training.management192 import config
from training.run192 import start, write
from training.validate192 import get

H5 = "h5_exposure"
ORIGINAL = "8fc71837a843b27220125851b58ddcf8859785d71fa841e4565a11f9b647a3ac"
SEED, AT, FIRST = 192941, 1280, 19289000
MODES = ("base", "empty", "covered")
KEYS = ("original", "resample")
CPU = [3, 5, 7, 9]


def require(ok, message):
    if not ok:
        raise ValueError(message)


def scores(b, c, d, mask, covered, mode):
    """One common logit shift in each affected legal row. STOP is excluded."""
    require(mode in MODES and covered.shape == (M,) and covered.dtype == bool
            and mask.dtype == bool and mask.shape == b.shape and d.shape == c.shape == (len(b), 11),
            "unsupported row or mask")
    full = b+np.einsum("ij,ij->i", d, c)
    require(np.isfinite(full).all(), "invalid H5 score")
    if mode == "base":
        return full
    live = mask[:-1].reshape(M, -1)
    affected = (covered == (mode == "covered")) & live.any(1)
    if affected.any():
        no_cpu = d.copy()
        no_cpu[:, CPU] = 0.
        reference = b+np.einsum("ij,ij->i", no_cpu, c)
        legal = live[affected]

        def mass(x):
            rows = np.where(legal, x[:-1].reshape(live.shape)[affected], -np.inf)
            top = rows.max(axis=1, keepdims=True)
            return top+np.log(np.exp(rows-top).sum(1, keepdims=True))

        full[:-1].reshape(live.shape)[affected] += mass(reference)-mass(full)
    require(np.isfinite(full).all(), "invalid changed score")
    return full


@torch.no_grad()
def log_probabilities(tr, actor, mode):
    """Independent batched Torch calculation from strictly earlier ids."""
    require(mode in MODES, "unknown mode")
    if mode == "base":
        return tr.replay(actor)[1]
    t, n = len(tr.ids), tr.x.shape[1]
    ids = torch.from_numpy(tr.ids)
    mask = torch.from_numpy(tr.mask)
    b, c = actor(tr.z)
    v = torch.from_numpy(tr.dynamic)*c
    full = b+(v.sum(-1))
    other = b+v[..., [0, 1, 2, 4, 6, 8, 10]].sum(-1)
    enter = torch.zeros((t, M), dtype=torch.long)
    enter[1:].scatter_(1, (ids[:-1]//n)[:, None], 1)
    covered = enter.cumsum(0) > 0
    legal = mask[:, :-1].reshape(t, M, n)
    change = (covered == (mode == "covered")) & legal.any(-1)
    unshifted = full[:, :-1].reshape_as(legal)
    rows = unshifted.clone()
    if change.any():
        idx = legal[change]
        current = unshifted[change].masked_fill(~idx, -torch.inf)
        ref = other[:, :-1].reshape_as(legal)[change].masked_fill(~idx, -torch.inf)
        goal = ref.logsumexp(-1, keepdim=True)
        rows[change] += goal-current.logsumexp(-1, keepdim=True)
        after = rows[change].masked_fill(~idx, -torch.inf)
        torch.testing.assert_close(after.logsumexp(-1, keepdim=True), goal, atol=1.e-8, rtol=0.)
        torch.testing.assert_close(after.log_softmax(-1)[idx], current.log_softmax(-1)[idx],
                                   atol=1.e-8, rtol=0.)
    adjusted = torch.cat([rows.flatten(1), full[:, -1:]], dim=1)
    return adjusted.masked_fill(~mask, -torch.inf).log_softmax(-1)


@torch.no_grad()
def sample(w, actor, response, rates, rng, mode):
    require(mode in MODES and response.extend and not getattr(response, "scale", False)
            and not getattr(response, "unit", False), "expected unscaled H5")
    if mode == "base":
        return policy.sample(w, actor, response, rates, rng)
    s, lib = w.s, policy._flow()
    n, size = s.n, M*s.n
    z = policy.features(w, rates)
    b, c = (value.numpy() for value in actor(z))
    require(c.shape == (size+1, 11) and c.dtype == b.dtype == np.float64, "expected ContextActor")
    rates = np.ascontiguousarray(rates, dtype="d")
    require(rates.shape == (32, 8) and (rates >= 0).all() and np.isfinite(rates).all()
            and np.isfinite(response.table).all(), "bad forecast or response")
    x = np.zeros((M, n), np.uint8)
    load = np.zeros(n+s.edges)
    ids, lp, masks, dynamic = [], [], [], []
    underflow, spread, prev = 0, 0., -1
    h = lib.e192_flow(n, s.edges, *map(policy.ptr, (s.route, s.dst, s.entry, s.work, s.mb,
                                                  w.caps[w.t], rates, response.table)))
    if not h:
        raise policy.native_error()
    try:
        with policy.Prefix(s, w.pins) as prefix:
            for _ in range(size+1):
                mask = prefix.choices(prev).astype(bool)
                native = np.zeros((size+1, 5))
                if lib.e192_next(h, prev, policy.ptr(mask), policy.ptr(native), policy.ptr(load)):
                    raise policy.native_error()
                d = policy.contextual(native, mask, n)
                logits = scores(b, c, d, mask, x.any(axis=1), mode)
                logits[~mask] = -np.inf
                centered = logits-logits.max()
                valid = centered[mask]
                require(len(valid) and np.isfinite(valid).all(), "empty or invalid mask")
                spread = max(spread, -float(valid.min()))
                lost = int((np.exp(valid) == 0).sum())
                underflow += lost
                norm = np.logaddexp.reduce(valid) if lost else np.log(np.exp(centered).sum())
                j = int(np.argmax(logits+policy.race(rng, size+1)))
                require(mask[j], "infeasible action")
                ids.append(j)
                masks.append(mask)
                dynamic.append(d)
                lp.append(centered[j]-norm)
                if j == size:
                    break
                x.flat[j] = 1
                prev = j
        require(ids[-1] == size, "missing STOP")
        w.check(x)
        return policy.Trace(z, np.stack(masks), np.stack(dynamic), np.array(ids, dtype=np.int64),
                            np.array(lp), x, load, False, underflow, spread)
    finally:
        lib.e192_finish(h)


def proof(tr, actor, mode, target):
    lp = log_probabilities(tr, actor, mode).numpy()
    ix = np.arange(len(tr.ids)), tr.ids
    np.testing.assert_array_equal(np.isfinite(lp), tr.mask)
    require(tr.mask[ix].all(), "chosen action outside support")
    error = float(np.max(np.abs(lp[ix]-tr.logp)))
    require(error <= 1.e-7, "path log probability error")
    if not target:
        return error, None
    n = tr.x.shape[1]
    row = tr.ids[:-1]//n
    first = np.array([int(np.flatnonzero(row == i)[0]) for i in range(M)])
    last_stage, final_node = divmod(int(tr.ids[-2]), n)
    legal = tr.mask[:, :-1].reshape(-1, M, n)
    details = dict(first=first.tolist(), options=legal[first, np.arange(M)].sum(1).tolist(),
                   copies=tr.x.sum(1).tolist(), last_stage=last_stage, last_node=final_node,
                   last_solo=bool(tr.x[last_stage].sum() == 1), last_load=float(tr.load[final_node]),
                   last_logp=float(tr.logp[-2]), stop_logp=float(tr.logp[-1]),
                   stop_forced=bool(tr.mask[-1].sum() == 1))
    law = {}
    for alt in MODES:
        hyp = lp if alt == mode else log_probabilities(tr, actor, alt).numpy()
        np.testing.assert_array_equal(np.isfinite(hyp), tr.mask)
        kl = float((np.exp(lp[tr.mask])*(lp[tr.mask]-hyp[tr.mask])).sum())
        require(kl >= -1.e-8, "bad conditional divergence")
        cell = hyp[:, :-1].reshape(-1, M, n)[first, np.arange(M)]
        # Row log probabilities just before each row's first actual selection.
        law[alt] = dict(prefix_kl_sum=kl, path_logp=float(hyp[ix].sum()),
                        first_row_logp=np.logaddexp.reduce(cell, axis=1).tolist())
    details["conditional"] = law
    return error, details


def select(records, episodes):
    """Use only first frame-end crossing in each episode, never the alarm."""
    chosen = []
    require(len(records) == 1040 and len(episodes) >= 4*1130, "missing source records")
    for r, src in zip(records, episodes[4*870:4*1130], strict=True):
        require(r["run"] == H5 and r["arrival_hash"] == src["hash"]
                and all(r[k] == src[k] for k in ("index", "update", "arm", "requests", "total", "backlog"))
                and [v["t"] for v in r["steps"]] == list(range(12)), "misaligned last-coverage rows")
        if r["update"] < 1001:
            continue
        peak = [v["peak"] for v in r["steps"]]
        first = next((t for t, v in enumerate(peak) if v > 10000), None)
        require(max(peak) == src["backlog"]
                and all(v["first"] == (t == first) for t, v in enumerate(r["steps"])), "wrong first event")
        if first is not None and first > 0:
            chosen.append(dict(index=r["index"], split="fit", seed=SEED, arm=r["arm"], update=r["update"],
                               checkpoint=r["update"]-1, t=first, steps=12, original=src))
    require(len(chosen) == 12 and len({v["index"] for v in chosen}) == 9
            and sum(v["t"] for v in chosen) == 60, "wrong first-event population")
    return chosen


def fresh():
    return [dict(index=i, split="audit", seed=key("audit", i, "eval"), arm=0, update=None,
                 checkpoint=AT, t=1, steps=2, original=None) for i in range(FIRST, FIRST+24)]


def actor_key(case, t, draw_id):
    ix, split = case["index"], case["split"]
    require(draw_id in KEYS, "bad draw")
    if draw_id == "resample" and t == case["t"]:
        return key("audit", ix, ("rowmass_resample", split, case["seed"], case["arm"], t))
    return key(split, ix, ("actor", case["seed"], case["arm"], t))


def frozen(u):
    actor, fore, response, factor, sha = get(H5, u, "base", snapshot=True)
    require(not factor and response.extend and not response.scale, "unexpected H5 flags")
    response.work = True
    saved = response.table.copy()
    response.refresh()
    np.testing.assert_array_equal(response.table, saved)
    return (actor.net.eval(), fore, response), sha


@torch.no_grad()
def advance(w, case, model, draw_id, mode):
    t, target = w.t//STEP, w.t == case["t"]*STEP
    actor, fore, response = model
    rates = policy.estimate(fore, w.history[:w.t]).double().numpy()
    action_key = actor_key(case, t, draw_id)
    rng = np.random.default_rng(action_key)
    use = mode if target else "base"
    tr = sample(w, actor, response, rates, rng, use)
    error, details = proof(tr, actor, use, target)
    initial = w.residual[:, 1].copy()
    w.advance(tr.x)
    np.testing.assert_array_equal(w.previous, tr.x)
    admitted = w.last[0][:, 1]
    capacity = w.caps[w.t-STEP:w.t].sum(0)*900.
    return dict(x=tr.x, paths=tr.ids, logp=tr.logp, count=len(tr.ids), rates=rates,
                load=tr.load, measured=((initial+admitted)/capacity)[:len(tr.load)],
                offered=np.stack((initial, admitted, capacity)), forced=int(tr.mask[-1].sum() == 1),
                underflow=tr.underflow, spread=tr.max_range, error=error, details=details, key=action_key)


def pack(w, case, steps):
    row = w.summary()
    tape = dict(history=w.history, frames=w.out, hist=w.hist, pulls=np.asarray(w.pulls),
                resources=w.resources_sum, pairs=w.pairs_sum, exposure=np.asarray(w.exposure))
    for k in ("x", "paths", "logp", "count", "rates", "load", "measured", "offered"):
        join = np.concatenate if k in ("paths", "logp") else np.stack
        tape[k] = join([s[k] for s in steps])
    row.update(**{k: case[k] for k in ("seed", "steps", "arm", "index", "split", "update")},
               exp_underflow=sum(s["underflow"] for s in steps),
               max_logit_spread=max(s["spread"] for s in steps), nodes=w.s.n,
               copies=np.mean([s["x"].sum() for s in steps]), forced=sum(s["forced"] for s in steps),
               reward=-row["delay"]/(1.+row["delay"]), raw_return=-row["delay"])
    return row, tape


def exact(actual, expected):
    require(actual.keys() == expected.keys(), "changed archive fields")
    for k, a in actual.items():
        ref = expected[k]
        require(a.dtype == ref.dtype and a.shape == ref.shape and a.tobytes() == ref.tobytes(),
                f"original archive drift in {k}")


def check_original(case, row, tape):
    old = case["original"]
    path = folder(H5)/f"e{old['update']:05d}_{old['index']}_{old['arm']}.npz"
    # The replay shares a prefix with all six branches. No invented phase times.
    converted = json.loads(json.dumps(row, allow_nan=False, default=lambda v: v.tolist()))
    converted.update({k: old[k] for k in ("actor_s", "engine_s", "wall_s")})
    require(row_bytes(old) == row_bytes(converted), "original non-timing ledger drift")
    exact(tape, audit.tape(path, old))
    peaks = tape["frames"][:, 4].reshape(-1, STEP).max(1)
    require(np.flatnonzero(peaks > 10000).tolist()[0] == case["t"], "wrong warm starting point")
    return dict(file=path.name, sha=digest(path.read_bytes()))


def warm_fingerprint(w):
    out = {}
    for k in ("pins", "cached", "previous", "residual", "history", "out", "digest", "hist",
              "resources_sum", "pairs_sum", "caps", "cdf"):
        out[k] = digest(getattr(w, k).tobytes())
    out.update(clock=w.t, end=w.end, last=[digest(v.tobytes()) for v in w.last],
               exposure=digest(np.asarray(w.exposure).tobytes()), pulls=digest(np.asarray(w.pulls).tobytes()))
    return out


def effects(tape, t, n):
    peaks = tape["frames"][:, 4].reshape(-1, STEP).max(1).astype(np.int64)
    area = tape["exposure"][t:].sum(0)
    parts = [area[:n].sum(), area[n:-33].sum(), area[-33:-1].sum(), area[-1]]
    np.testing.assert_allclose(sum(parts), tape["frames"][STEP*t:, 3].sum(), rtol=2.e-8, atol=1.e-6)
    return dict(target_peak=int(peaks[t]), suffix_peak=int(peaks[t:].max()),
                period_peak=peaks.tolist(), target_area=float(tape["exposure"][t].sum()),
                suffix_parts=parts, suffix_area=float(area.sum()))


def alignment(ref, trial):
    """Complete paths include STOP. The earliest divergence has identical masks."""
    a, b = ref["paths"], trial["paths"]
    ix = next((i for i, (x, y) in enumerate(zip(a, b)) if x != y), None)
    require(ix is not None or len(a) == len(b), "path truncated without STOP")
    return dict(first_divergence=ix, cells_changed=int(np.count_nonzero(ref["x"] != trial["x"])))


def run_case(out, number, case):
    tick = time.perf_counter()
    t, end = case["t"], case["steps"]
    ix, split = case["index"], case["split"]
    model, sha = frozen(case["checkpoint"])
    s = provision(draw(split, ix))
    label = f"case_{number:02d}"
    results = dict(case=case, sha=sha, trials={}, deployments=t+6*(end-t))
    require(actor_key(case, t, "original") != actor_key(case, t, "resample"), "duplicate keys")
    with World(s, STEP*end, tape=s.exogenous(STEP*end), management=config(s, 100.)) as w:
        head = [advance(w, case, model, "original", "base") for _ in range(t)]
        start_at = warm_fingerprint(w)
        results["warm"] = start_at
        results["entry_backlog"] = int(w.out[w.t-1, 4])
        for draw_id in KEYS:
            arms = {}
            for mode in MODES:
                before = time.perf_counter()
                with w.branch() as branch:
                    require(start_at == warm_fingerprint(branch), "different warm state")
                    steps = head+[advance(branch, case, model, draw_id, mode) for _ in range(end-t)]
                    row, tape = pack(branch, case, steps)
                    if split == "fit" and mode == "base" and draw_id == "original":
                        results["source"] = check_original(case, row, tape)
                    common = dict(**audit.identity(row, tape), rates=digest(tape["rates"].tobytes()))
                    require(results.setdefault("external", common) == common, "changed exogenous stream")
                    if mode == "base":
                        ref = steps[t]
                        if split == "audit" or draw_id == "original":
                            focus = ref["details"]["last_stage"]
                    path = out/f"{label}_{draw_id}_{mode}.npz"
                    np.savez_compressed(path, **tape)
                    exact(tape, audit.tape(path, row))
                    arms[mode] = dict(row=row, focus=focus, decision=steps[t]["details"],
                                      keys=[u["key"] for u in steps], file=path.name, sha=digest(path.read_bytes()),
                                      max_error=max(v["error"] for v in steps), seconds=time.perf_counter()-before,
                                      **alignment(ref, steps[t]), **effects(tape, t, s.n))
                require(start_at == warm_fingerprint(w), "branch changed warm parent")
            require(all(r["keys"] == arms["base"]["keys"] for r in arms.values()), "unpaired actor keys")
            results["trials"][draw_id] = arms
    results["seconds"] = time.perf_counter()-tick
    write(out/(label+".json"), results)
    print(f"{label} {split} {ix} t={t} {results['seconds']:.2f}s", flush=True)
    return results


def contrast(pairs, left, right, draws):
    """Left minus right. Draws and omissions cluster on original system index."""
    a, b = ([p[k] for p in pairs] for k in (left, right))
    n = np.array([r["row"]["requests"] for r in b])
    np.testing.assert_array_equal(n, [r["row"]["requests"] for r in a])
    delta = np.array([x["row"]["total"]-y["row"]["total"] for x, y in zip(a, b)])
    group = [v["row"]["index"] for v in b]
    systems = sorted(set(group))
    require(len(systems) >= 2 and (n > 0).all(), "insufficient systems or requests")
    clusters = np.array([[i == j for j in group] for i in systems], dtype=np.int64)
    sums = np.stack([clusters@delta, clusters@n], axis=1)
    rep = sums[draws].sum(1)
    omit = {}
    for i, ix in enumerate(systems):
        num, den = np.delete(sums, i, axis=0).sum(0)
        omit[str(ix)] = num/den

    def events(name):
        x = np.array([r[name] > 10000 for r in a])
        y = np.array([r[name] > 10000 for r in b])
        count = int(x.sum()-y.sum())
        change = (clusters@(x.astype(int)-y.astype(int)))[draws].sum(1)
        sizes = (clusters.sum(axis=1))[draws].sum(1)
        return dict(avoided=int((y & ~x).sum()), added=int((~y & x).sum()), net=count,
                    risk_delta=count/len(x), risk_interval=np.quantile(change/sizes, [.025, .975]))

    def mechanism(name):
        return np.array([x["decision"][name][x["focus"]]-y["decision"][name][y["focus"]]
                         for x, y in zip(a, b)])
    earlier = mechanism("first")
    components = np.array([r["suffix_parts"] for r in a])-np.array([r["suffix_parts"] for r in b])
    # The two runs have an identical warm prefix. Natural settlement changes
    # admission and the residual work at the end of the intervention step.
    np.testing.assert_allclose(delta, components.sum(1), rtol=2.e-8,
                               atol=max(1.e-5, max(r["row"]["total"] for r in a+b)*4.e-8))
    return dict(gap_s=delta.sum()/n.sum(), elapsed_part_gaps_s=components.sum(0)/n.sum(),
                interval_s=np.quantile(rep[:, 0]/rep[:, 1], [.025, .975]),
                wins=int((delta < 0).sum()), ties=int((delta == 0).sum()), losses=int((delta > 0).sum()),
                without_one_system_s=omit, target=events("target_peak"), suffix=events("suffix_peak"),
                earlier=int((earlier < 0).sum()), later=int((earlier > 0).sum()),
                mean_order_delta=float(earlier.mean()), mean_options_delta=float(mechanism("options").mean()),
                mean_copies_delta=float(mechanism("copies").mean()))


def panel(cases, keys, label):
    pairs = [c["trials"][k] for c in cases for k in keys]
    systems = len({p["base"]["row"]["index"] for p in pairs})
    seed = key("audit", FIRST, ("rowmass_bootstrap", label))
    draws = np.random.default_rng(seed).integers(0, systems, (4096, systems))
    requests = sum(p["base"]["row"]["requests"] for p in pairs)
    arms = {}
    for m in MODES:
        records = [p[m] for p in pairs]
        arms[m] = dict(delay_s=sum(r["row"]["total"] for r in records)/requests,
                       target_severe=sum(r["target_peak"] > 10000 for r in records),
                       suffix_severe=sum(r["suffix_peak"] > 10000 for r in records),
                       full_severe=sum(r["row"]["backlog"] > 10000 for r in records),
                       underflow=sum(r["row"]["exp_underflow"] for r in records),
                       mean_base_prefix_kl=np.mean([p["base"]["decision"]["conditional"][m]["prefix_kl_sum"]
                                                    for p in pairs]),
                       changed=sum(r["cells_changed"] > 0 for r in records))
    comparisons = {f"{a}_minus_{b}": contrast(pairs, a, b, draws) for a, b in
                   (("empty", "base"), ("covered", "base"), ("empty", "covered"))}
    return dict(systems=systems, starting_points=len(cases), paired_draws=len(pairs),
                paired_requests_with_repeats=requests, bootstrap_seed=seed, arms=arms, comparisons=comparisons)


def summarize(results):
    cases = [v for v in results if v["case"]["split"] == "fit"]
    unseen = [v for v in results if v["case"]["split"] == "audit"]
    require(len(cases) == 12 and len({v["case"]["index"] for v in cases}) == 9
            and [v["case"] for v in unseen] == fresh()
            and sum(v["deployments"] for v in results) == 732, "incomplete experiment")
    panels = {}
    for name, rows in (("history", cases), ("audit", unseen)):
        for d in KEYS:
            panels[f"{name}_{d}"] = panel(rows, (d,), f"{name}_{d}")
    panels["audit_both"] = panel(unseen, KEYS, "audit_both")
    original = panels["history_original"]["comparisons"]["empty_minus_base"]
    require(panels["history_original"]["arms"]["base"]["target_severe"] == 12, "missing source failures")

    def check(c):
        return bool(c["gap_s"] < 0 and max(c["without_one_system_s"].values()) < 0
                    and c["target"]["net"] <= 0 and c["suffix"]["net"] <= 0)
    checks = {p: {name: check(c) for name, c in panels[p]["comparisons"].items()
                  if name.startswith("empty_minus_")} for p in ("history_resample", "audit_both")}
    if original["target"]["net"] >= 0 and original["gap_s"] >= 0:
        verdict = "case_mechanism_unsupported"
    elif (original["target"]["net"] < 0 and check(original)
          and all(all(v.values()) for v in checks.values())):
        verdict = "candidate_only"
    else:
        verdict = "unresolved"
    return dict(panels=panels, checks=checks, verdict=verdict, deployments=732, branches=216,
                max_logp_error=max(r["max_error"] for c in results for a in c["trials"].values()
                                   for r in a.values()), components=["cpu", "wire", "radio", "startup"])


def main(argv=None):
    p = argparse.ArgumentParser(allow_abbrev=False)
    p.add_argument("--run", required=True)
    p.add_argument("--workers", type=int, choices=(1,), default=1)
    args = p.parse_args(argv)
    require(args.run.isidentifier() and not folder(args.run).exists(), "fresh run name required")
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    tick = time.perf_counter()
    meta, _ = source.training_sources()
    logs = audit.prefix(folder(H5), AT, SEED, 1536)
    file = folder("last_coverage_a")/"h5_exposure_train.jsonl"
    raw = file.read_bytes()
    require(digest(raw) == ORIGINAL and read(file.parent/"summary.json")["outputs"][file.name] == ORIGINAL,
            "wrong source selection")
    cases = select([json.loads(line) for line in raw.splitlines()], logs["episodes"])+fresh()
    out = start(args)
    run = read(out/"run.json")
    require(run["argv"][1:3] == ["study192", "rowmass"], "use project entry point")
    version = source.verify_version(meta, H5, run)
    protocol = Path(__file__).resolve().parents[1]/"research"/"REBUILD192"/"ROW_MASS.md"
    write(out/"inputs.json", dict(version=version, ledger=logs["info"], original=ORIGINAL,
                                   protocol=digest(protocol.read_bytes()), cases=cases))
    results = [run_case(out, i, case) for i, case in enumerate(cases)]
    summary = summarize(results)
    summary["files"] = {p.name: digest(p.read_bytes()) for p in out.glob("*.json")}
    summary["seconds"] = time.perf_counter()-tick
    summary["bytes_before_summary"] = sum(p.stat().st_size for p in out.iterdir())
    write(out/"summary.json", summary)
    print(f"{args.run} {summary['verdict']} {summary['seconds']:.2f}s", flush=True)
