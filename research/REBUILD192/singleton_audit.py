"""REBUILD192 late training singleton and overload audit (post-hoc).

python -B -m research.REBUILD192.singleton_audit --run h6_joint --first 897 --through 1240 --out singleton_a

Use h7_login or h8_balance with a new output directory for separate runs.
Read committed training artifacts only. No World, native replay, policy update,
or generated deployments. Reconstruct static exogenous inputs and replay the
archived demand predictor on its own past. A segment groups adjacent 900 s
frames ending above 10,000 requests. Frame area includes all residents in
those frames, including final settlement when the last frame qualifies.
This labels coincident area, not causal excess over a different deployment.
"""
import argparse
import io
import json
import math
import os
from pathlib import Path
import subprocess
import time

for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[name] = "1"

import numpy as np
import torch

from simulation.catalog192 import BUS, FIRST, M, draw, key, provision
from . import admission_audit as login, balanced_audit as balance, h6_audit as history
from . import last_coverage as coverage
from .assignment_floor import BASE, ROOT, RUNS, SEED, STEP, count_short, digest, read, recover, require


H6, H7, H8 = history.H6, login.H7, balance.H8
T, FRAME, LIMIT = 12, 900, 10_000
CLOCK = STEP*FRAME


def native(v):
    return v.tolist() if isinstance(v, np.ndarray) else v.item()


def provenance(run, sources):
    meta = json.loads(read(BASE/run/"run.json", sources))
    if run == H6:
        require(sources[(BASE/run/"run.json").relative_to(ROOT).as_posix()] == RUNS[run],
                "unrecognized H6 run")
        chain = history.source(meta)
    elif run == H7:
        versions, _, chain = login.sources()
        require(versions[run] == meta, "changed H7 source")
    else:
        versions, _, _, chain = balance.sources()
        require(versions[run] == meta, "changed H8 source")
    for rel in ("simulation/catalog192.py", "simulation/world192.py", "simulation/edge192/engine.cpp",
                "simulation/edge192/processor.hpp", "training/agent192.py", "training/learn192.py",
                "training/ensemble192.py"):
        require(digest(read(ROOT/rel, sources)) == meta["hashes"][Path(rel).name], "local drift "+rel)
    for stem in ("singleton_audit", "cap_bound", "assignment_floor", "last_coverage", "cold_load_check",
                 "h6_audit", "admission_audit", "balanced_audit", "compact_audit", "ensemble_audit",
                 "duration", "field_audit", "compatibility", "shared_audit"):
        read(Path(__file__).resolve().with_name(stem+".py"), sources)
    return dict(training_sha=meta["revision"], source_chain=chain, command=meta["argv"][1:],
                audit_head=subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip())


def committed(run, lo, hi, sources):
    episodes = read(BASE/run/"episodes.jsonl", sources, 4*hi).splitlines()
    log = read(BASE/run/"updates.jsonl", sources, hi).splitlines()
    for u in range(lo, hi+1):
        batch = [json.loads(b) for b in episodes[4*u-4:4*u]]
        update = json.loads(log[u-1])
        require(update["update"] == u and update["peak"] == max(r["backlog"] for r in batch)
                and len(update["pair"]) == 2
                and all(0 <= p["max_error"] <= 1.e-7 for p in update["pair"]), "update alignment")
        for k, row in enumerate(batch):
            ix = history.address("fit", SEED, ("estate", u, k//2))
            require((row["split"], row["seed"], row["update"], row["index"], row["arm"], row["steps"]) ==
                    ("fit", SEED, u, ix, k % 2, T), "unregistered fit sample or order")
        yield u, batch


def checkpoint(run, u, sources):
    """Committed state after u. Neither of the following batch's systems has been added."""
    raw = read(BASE/run/f"w{u:05d}.pt", sources)
    data = torch.load(io.BytesIO(raw), map_location="cpu", weights_only=True)
    expected = {H6: "H6", H7: "H7", H8: "H8"}
    require((data["variant"], data["seed"], data["update"]) == (expected[run], SEED, u),
            "wrong checkpoint")
    counts = data["counts"].numpy()
    pop = data["population"].numpy() if run != H6 else None
    require(counts.shape == (2*u, 8) and counts.dtype == np.int64 and (counts >= 0).all(),
            "historical sample layout")
    if pop is not None:
        require(pop.shape == (2*u, 8, 2) and pop.dtype == np.int64 and (pop >= 0).all(),
                "login sample layout")
    return counts, pop, data["forecast"]


def check_append(before, after, incoming):
    """Enforce one label per independent system and a common frozen prefix for both pairs."""
    require(len(incoming) == 2, "two systems per batch")
    for k in (0, 1):
        base, updated = before[k], after[k]
        if base is None:
            require(updated is None, "unexpected login population")
            continue
        np.testing.assert_array_equal(base, updated[:-2])
        np.testing.assert_array_equal(updated[-2:], np.stack([x[k] for x in incoming]))


def segments(backlog):
    high = np.asarray(backlog) > LIMIT
    require(high.ndim == 1 and len(high), "frame sequence required")
    starts = np.flatnonzero(high & ~np.r_[False, high[:-1]])
    ends = np.flatnonzero(high & ~np.r_[high[1:], False])
    return [(int(i), int(j)) for i, j in zip(starts, ends, strict=True)]


def drain_bounds(frame):
    """The final frame includes settlement. Ordinary-frame occupancy never exceeds its peak.
    After arrivals stop, population never exceeds the pre-settlement boundary backlog.
    """
    area, backlog, peak, until, end = map(float, frame[[3, 4, 5, 18, 19]])
    require(0 <= backlog <= peak and end >= until and area >= 0, "final frame")
    slack = 2.e-8*area+1.e-6
    lo = max(0., area-FRAME*peak-slack)
    hi = min(area+slack, (end-until)*backlog+slack)
    require(lo <= hi, "impossible settlement area")
    return [lo, hi]


def resource_bounds(frames, exposure, start, end, node):
    """Resource area is archived per deployment, not per frame.
    Let V be resource area in a step, B all its area, A the step intersection
    with the segment. Then max(0, V-(B-A)) <= overlapping V <= min(V,A).
    Sum disjoint steps. Never silently charge all subsequent area to a node.
    """
    lo = hi = 0.
    for t in range(start//STEP, end//STEP+1):
        begin, stop = t*STEP, (t+1)*STEP
        total = float(frames[begin:stop, 3].sum())
        overlap = float(frames[max(start, begin):min(stop, end+1), 3].sum())
        resource = float(exposure[t, node])
        slack = total*2.e-8+1.e-6
        require(0 <= resource <= total+slack, "inconsistent exposure")
        lo += max(0., resource-total+overlap-slack)
        hi += min(resource+slack, overlap+slack)
    return [lo, hi]


def first_shortage(demand, supply):
    """k is the number of already selected cells. The last cell is excluded."""
    require(np.all(np.diff(supply) <= 1.e-9), "non-monotone relaxed supply")
    hit = np.flatnonzero(supply*(1.+1.e-9)+1.e-7 < demand)
    if not len(hit):
        return None
    k = int(hit[0])
    return dict(prefix=k, other_actions_left=len(supply)-1-k, demand=float(demand),
                optimistic_supply=float(supply[k]), previous=float(supply[k-1]) if k else None)


def prefix_bounds(s, selections, stage, cap, sizes, forecast, previous):
    """Witness of insufficient service even with a generous continuation.

    Stage i is absent until the last sampled cell. Given a prefix of k other
    cells, include every host with room for i under RAM and disk alone. Pins,
    competing tenants' CPU work, coverage of all other stages, reachability
    and activation delays are ignored. A retained prefix cannot increase this
    set. Give i all CPU on every such node for the full step. This dominates
    every physically legal continuation of that prefix, for any scheduler.
    """
    n, p = s.n, np.asarray(selections)
    require(len(p) and np.all((0 <= p) & (p < M*n)) and len(set(p)) == len(p)
            and p[-1]//n == stage and not np.any(p[:-1]//n == stage), "not a last singleton")
    ok = np.ones((len(p), n), dtype=bool)
    for limits in (s.ram, s.disk):
        taken = np.zeros((len(p), n), dtype=np.int64)
        taken[np.arange(1, len(p)), p[:-1] % n] = limits[p[:-1]//n]
        remaining = limits[M:]-taken.cumsum(0)
        require((remaining >= 0).all(), "infeasible earlier selection")
        ok &= remaining >= limits[stage]
    require(ok[-1, p[-1] % n], "infeasible last cell")
    exact = cap.sum(0)*FRAME/s.work[stage]
    point = cap[0]/s.work[stage]
    upper = ok @ exact
    demand = float(np.sum(sizes))
    last_best = float(exact[ok[-1]].max())
    point_best = float(point[ok[-1]].max())
    return dict(last_options=int(ok[-1].sum()), last_best_supply=last_best,
                last_all_supply=float(upper[-1]), last_best_rate=point_best,
                best_one_floor=count_short(sizes, last_best), all_remaining_floor=count_short(sizes, upper[-1]),
                actual=first_shortage(demand, upper), predicted=first_shortage(forecast, ok@point),
                previous=first_shortage(previous, ok@point) if previous is not None else None)


def label(resource, t, same_last_singleton, point, market_gt1):
    if resource != "cpu":
        return resource
    if t:
        return "hot_last" if same_last_singleton else "hot_other"
    require(market_gt1 is not None, "missing initial quadrature")
    if point > 1.:
        return "cold_point_over"
    return "cold_scenarios_only" if market_gt1 else "cold_unseen_overload"


def category(k, n, edges):
    if k < n:
        return "cpu"
    if k < n+edges:
        return "wire"
    return "radio" if k < n+edges+32 else "activation"


def context(s, caps, a):
    """Compare the actual meter with diagnostic uniform assignment of unit-size work."""
    n = s.n
    offered = a["offered"]
    np.testing.assert_array_equal(offered[:, 2], caps.reshape(T, STEP, -1).sum(1)*FRAME)
    c = caps[:, :n].reshape(T, STEP, n)
    h = a["history"].reshape(T, STEP, 32, 8)
    weight, _, _, ratios = coverage.ideal_cpu(a["x"], s.work, a["rates"], h, c)
    np.testing.assert_allclose(ratios["point"], a["load"][:, :n], rtol=2.e-13, atol=1.e-13)
    obs = h.sum((1, 2))/CLOCK
    host = weight*obs[:, BUS, None]/c.mean(1)[:, None]
    np.testing.assert_allclose(host.sum(1), ratios["both"], rtol=1.e-12, atol=1.e-12)
    a.update(obs=obs, caps=c, weight=weight, host=host, ratios=ratios, forecast=a["rates"].sum(1))


def recover_floor(s, a, cdf, t, boundary, stage, sites):
    """New arrivals only. All their CPU work must finish in this step if they finish by its end."""
    ids, business, sizes, frames = recover(s.split, s.index, a["history"], cdf, t)
    selected = business == BUS[stage]
    weights = sizes[selected]
    eligible = np.asarray(sites)
    supply = (a["caps"][t][:, eligible]/s.work[stage, eligible]).sum(1)*FRAME
    step_floor = count_short(weights, supply.sum())
    at_start = count_short(weights[frames[selected] <= boundary], supply[:boundary+1].sum())
    f = a["frames"][t*STEP:(t+1)*STEP]
    require(step_floor <= f[-1, 4] and at_start <= f[boundary, 4], "floor above observed backlog")
    return weights, dict(arrivals=len(weights), business=int(BUS[stage]), stage_size=float(weights.sum()),
                         stage_supply=float(supply.sum()), size_ratio=float(weights.sum()/supply.sum()),
                         step_floor=step_floor, onset_floor=at_start, first_global_id=int(a["history"][:t*STEP].sum()),
                         id_count=len(ids), sizes_sha256=digest(weights.tobytes()),
                         supply_by_frame=supply.tolist())


def segment(s, cdf, a, steps, record, start, end, number):
    t, u = start//STEP, end//STEP
    trigger = steps[t]
    f, area = a["frames"], a["exposure"]
    k = int(area[t].argmax())
    kind = category(k, s.n, s.edges)
    share = resource_bounds(f, area, start, end, k)
    physical = dict(start=start, end=end, t=t, last_t=u, order=number, frames=end-start+1,
                    area=float(f[start:end+1, 3].sum()), peak=int(f[start:end+1, 4].max()),
                    onset_boundary=int(f[start, 4]), entry=trigger["entry"], resource=kind, resource_id=k,
                    resource_area_bounds=share, drain_bounds=record["drain_bounds"] if end == T*STEP-1 else [0., 0.],
                    dominant_step_share=float(area[t, k]/area[t].sum()), stage=None,
                    last_stage=trigger["last_stage"], last_node=trigger["last_node"], copies=trigger["copies"],
                    current_point=float(a["load"][t, k]) if kind in ("cpu", "wire") else None,
                    measured=float(a["measured"][t, k]) if kind in ("cpu", "wire") else None)
    if kind != "cpu":
        physical["group"] = kind
        return physical

    # Post-outcome choice of the most expensive resource and its largest
    # estimated contributor. Neither the host identity nor the stage is an alarm.
    d = coverage.detail(s, a, trigger)
    i, j = int(d["stage"]), int(d["node"])
    require(k == j, "wrong CPU attribution")
    pos = int(a["count"][:t].sum())
    selected = a["paths"][pos:pos+int(a["count"][t])-1]
    start_at = int(np.flatnonzero(selected//s.n == i)[0])
    singleton = bool(d["same_as_last"] and d["copies_i"] == 1)
    group = label(kind, t, singleton, d["point"], d.get("market_gt1"))
    actual, lower = recover_floor(s, a, cdf, t, start % STEP, i, d["sites"])
    repeated = 0
    for step in steps[t:u+1]:
        if not (step["last_solo"] and step["last_stage"] == i and step["last_node"] == j):
            break
        repeated += 1
    bounds = None
    if singleton:
        bounds = prefix_bounds(s, selected, i, a["caps"][t], actual, d["forecast"], d["previous_rate"])
        require(bounds["last_options"] == d["relaxed_before"] and
                bounds["all_remaining_floor"] <= bounds["best_one_floor"] <= lower["step_floor"],
                "prefix service relaxation failed")
    physical.update(stage=i, business=d["business"], detail=d, group=group, singleton=singleton,
                    rank=start_at+1, other_after=len(selected)-1-start_at, repeats=repeated,
                    previous_copies=int(a["x"][t-1, i].sum()) if t else None,
                    previous_over_solo=bool(d["previous_rate"]*s.work[i, j] > a["caps"][t, 0, j])
                    if t and singleton else None, floor=lower, prefix=bounds)
    return physical


def load_episode(run, r, sources):
    path = BASE/run/f"e{r['update']:05d}_{r['index']}_{r['arm']}.npz"
    raw = read(path, sources)
    with np.load(io.BytesIO(raw), allow_pickle=False) as archive:
        names = login.compat.KEYS | history.KEYS | ({"opening"} if run != H6 else set())
        require(len(archive.files) == len(names) and set(archive.files) == names, "archive layout")
        a = dict(archive)
    require(all(v.dtype.kind in "iuf" and np.isfinite(v).all() for v in a.values()), "nonfinite archive")
    f, h, area, offer = (a[k] for k in ("frames", "history", "exposure", "offered"))
    require(f.shape == (T*STEP, 24) and f[:, 4].max() == r["backlog"] and f[-1, 4] == r["drain"]
            and f[-1, 23] == 0 and f[-1, 20] == r["total"] and f[-1, 19] == r["elapsed_physical"]
            and f[:, 1].sum() == h.sum() == r["requests"] == a["hist"].sum()
            and np.diff(FIRST)@h.sum((0, 1)) == r["decisions"]
            and (offer[:, 2] > 0).all() and (offer[0, 0] == 0).all()
            and len(a["logp"]) == len(a["paths"]) and (a["logp"] <= 1.e-10).all()
            and (a["rates"] >= 0).all(), "physical or request inventory")
    np.testing.assert_array_equal(f[:, 18], FRAME*np.arange(1, T*STEP+1))
    np.testing.assert_array_equal(h.sum((1, 2)), f[:, 0])
    np.testing.assert_array_equal(np.cumsum(f[:, 0]-f[:, 1]), f[:, 23])
    np.testing.assert_array_equal(f[:-1, 4], f[:-1, 23])
    np.testing.assert_array_equal(a["measured"], ((offer[:, 0]+offer[:, 1])/offer[:, 2])[:, :-32])
    np.testing.assert_allclose(area.sum(1), f[:, 3].reshape(T, STEP).sum(1), rtol=2.e-8, atol=1.e-7)
    np.testing.assert_allclose([*f[-1, 20:23], f[:, 2].sum(), f[:, 3].sum(), area.sum()], r["total"],
                               rtol=2.e-8, atol=1.e-7)
    n = r["nodes"]
    parts = np.array([area[:, :n].sum(), area[:, n:-33].sum(), area[:, -33:-1].sum(), area[:, -1].sum()])
    np.testing.assert_allclose(parts, np.r_[r["cpu_wire_radio"], r["startup"]]*r["requests"],
                               rtol=2.e-8, atol=1.e-6)
    return a, parts, digest(raw)


def deployments(a, n):
    i, j, solo = coverage.last_cells(a["x"], a["paths"], a["count"])
    f = a["frames"]
    counts = a["count"]
    ends = counts.cumsum()
    peaks = f[:, 4].reshape(T, STEP).max(1)
    risk = coverage.at_risk(peaks)
    entry = np.r_[0., f[STEP-1:-1:STEP, 4]]
    rows = []
    for t in range(T):
        point = a["load"][t, :n]
        rows.append(dict(t=t, peak=int(peaks[t]), severe=bool(peaks[t] > LIMIT), entry=int(entry[t]),
                         before_first=bool(risk[t]), entered_clear=bool(entry[t] <= LIMIT),
                         copies=int(counts[t]-1), last_stage=int(i[t]), last_node=int(j[t]),
                         last_solo=bool(solo[t]), last_point=float(point[j[t]]), max_point=float(point.max()),
                         last_logp=float(a["logp"][ends[t]-2]), stop_logp=float(a["logp"][ends[t]-1]),
                         area=float(a["exposure"][t].sum())))
    return rows


def pair(run, u, pair_id, rows, known, net, beta, sources):
    ix = rows[0]["index"]
    estate = provision(draw("fit", ix))
    cdf, caps = estate.exogenous(T*STEP)
    counts = known[0]
    snapshot = login.opening("fit", ix) if run != H6 else None
    episodes, all_segments = [], []
    reference = None
    for r in rows:
        a, parts, sha = load_episode(run, r, sources)
        context(estate, caps, a)
        sig = history.identity(r, a)
        market = history.market_check(a, r, counts)
        fingerprint = dict(external=sig, integration=market, predictions=digest(a["rates"].tobytes()))
        if snapshot is not None:
            np.testing.assert_array_equal(a["opening"], snapshot, strict=True)
        if reference is None:
            reference = fingerprint
            h = torch.from_numpy(a["history"]).float()
            base = np.stack([net(h[None, :8*t], torch.tensor([8*t]))[0].numpy() for t in range(T)])
            if snapshot is None:
                np.testing.assert_array_equal(a["rates"], base)
            else:
                login.replay_opening(a, snapshot, beta, base)
            incoming = (a["history"][:STEP].sum((0, 1)), None if snapshot is None else snapshot.sum(0))
        else:
            require(reference == fingerprint, "paired systems have different exogenous inputs or predictions")
        steps = deployments(a, estate.n)
        f = a["frames"]
        name = f"{u}p{pair_id}a{r['arm']}"
        record = dict(id=name, update=u, pair=pair_id, arm=r["arm"], system=ix, archive_sha256=sha,
                      requests=r["requests"], total=r["total"], delay=r["delay"], peak=r["backlog"],
                      settlement_s=r["elapsed_physical"]-T*CLOCK, drain_bounds=drain_bounds(f[-1]),
                      physical=dict(zip(("cpu", "wire", "radio", "startup"), parts)),
                      arrival_key=key("fit", ix, "arrival"), dispatch_key=key("fit", ix, ("S", 0)),
                      actor_keys=[key("fit", ix, ("actor", SEED, r["arm"], t)) for t in range(T)],
                      **fingerprint, steps=steps)
        pieces = []
        for k, (start, end) in enumerate(segments(f[:, 4])):
            obs = segment(estate, cdf, a, steps, record, start, end, k)
            pieces.append(dict(id=name, update=u, pair=pair_id, arm=r["arm"], system=ix, **obs))
        severe_area = math.fsum(item["area"] for item in pieces)
        np.testing.assert_allclose(severe_area, f[f[:, 4] > LIMIT, 3].sum(), rtol=1.e-12, atol=1.e-6)
        require(bool(pieces) == (r["backlog"] > LIMIT), "missing event")
        record.update(segments=len(pieces), severe_area=severe_area,
                      first_group=pieces[0]["group"] if pieces else None)
        episodes.append(record)
        all_segments.extend(pieces)
    return episodes, all_segments, incoming


def step_controls(rows):
    """Pre-outcome risk sets. Final chosen X and model load are known before the frame outcomes."""
    def tab(steps):
        def count(test):
            matched = [r for r in steps if test(r)]
            return dict(steps=len(matched), above_10000=sum(r["severe"] for r in matched))
        return dict(all=count(lambda r: True), last_singleton=count(lambda r: r["last_solo"]),
                    singleton_node_over=count(lambda r: r["last_solo"] and r["last_point"] > 1),
                    any_cpu_over=count(lambda r: r["max_point"] > 1),
                    no_cpu_over=count(lambda r: r["max_point"] <= 1))
    steps = [s for r in rows for s in r["steps"]]
    return dict(cold=tab([s for s in steps if s["t"] == 0]),
                hot_through_first=tab([s for s in steps if s["t"] and s["before_first"]]),
                hot_entered_at_most_10000=tab([s for s in steps if s["t"] and s["entered_clear"]]))


def summarize(rows, events):
    total = math.fsum(r["total"] for r in rows)
    arrivals = sum(r["requests"] for r in rows)
    flagged = [r for r in rows if r["segments"]]
    require(len(events) == sum(r["segments"] for r in rows), "segment count")
    by_label = sorted(set(s["group"] for s in events))

    def group(sub):
        a = math.fsum(s["area"] for s in sub)
        return dict(segments=len(sub), systems=len({s["system"] for s in sub}),
                    episodes=len({s["id"] for s in sub}), area=a, share_all=a/total,
                    onset_resource_bounds=[math.fsum(s["resource_area_bounds"][k] for s in sub) for k in (0, 1)],
                    settlement_bounds=[math.fsum(s["drain_bounds"][k] for s in sub) for k in (0, 1)])

    first = {}
    for label_ in by_label:
        subset = [r for r in rows if r["first_group"] == label_]
        amount = math.fsum(r["total"] for r in subset)
        first[label_] = dict(episodes=len(subset), full_area=amount, share_all=amount/total)
    hot = [s for s in events if s["group"] == "hot_last"]
    details = dict(by_stage={int(i): group([s for s in hot if s["stage"] == i])
                             for i in sorted({s["stage"] for s in hot})},
                   repeated=group([s for s in hot if s["repeats"] >= 2]),
                   previously_multiple=group([s for s in hot if s["previous_copies"] > 1]),
                   forced_end_by_ram_disk=group([s for s in hot if s["detail"]["relaxed_after"] == 0]),
                   one_target_site_left=group([s for s in hot if s["prefix"]["last_options"] == 1]),
                   previous_rate_above_solo=group([s for s in hot if s["previous_over_solo"]]),
                   prediction_above_solo=group([s for s in hot if s["detail"]["predicted_stage"] > 1]),
                   prediction_above_best_single=group([s for s in hot if
                       s["detail"]["forecast"] > s["prefix"]["last_best_rate"]]),
                   actual_X_short=group([s for s in hot if s["floor"]["step_floor"] > 0]),
                   actual_X_above_10000=group([s for s in hot if s["floor"]["step_floor"] > LIMIT]),
                   onset_X_above_10000=group([s for s in hot if s["floor"]["onset_floor"] > LIMIT]),
                   best_one_short=group([s for s in hot if s["prefix"]["best_one_floor"] > 0]),
                   all_remaining_short=group([s for s in hot if s["prefix"]["all_remaining_floor"] > 0]),
                   both=group([s for s in hot if s["prefix"]["actual"] and s["prefix"]["predicted"]]))
    details["prefix"] = {
        k: {lead: group([s for s in hot if s["prefix"][k] and s["prefix"][k]["other_actions_left"] >= lead])
            for lead in (0, 1, 5, 10, 20)} for k in ("actual", "predicted", "previous")}
    if hot:
        details["min_median_max"] = {
            k: np.quantile([s["detail"][k] for s in hot], [0, .5, 1]).tolist()
            for k in ("predicted_stage", "actual_stage", "point", "metered", "entry_work_ratio", "stage_share")}
    by_class = {k: group([s for s in events if s["group"] == k]) for k in by_label}
    long_only = [r for r in rows if r["settlement_s"] > FRAME and not r["segments"]]
    return dict(first_update=rows[0]["update"], through=rows[-1]["update"], requests=arrivals,
                systems=len({r["system"] for r in rows}), episodes=len(rows), deployments=len(rows)*T,
                total=total, mean_s=total/arrivals, median_episode_s=float(np.median([r["delay"] for r in rows])),
                physical={k: math.fsum(r["physical"][k] for r in rows) for k in rows[0]["physical"]},
                severe_episodes=len(flagged), severe_episode_area=math.fsum(r["total"] for r in flagged),
                long_settlement=sum(r["settlement_s"] > FRAME for r in rows),
                long_only_episodes=len(long_only), long_only_area=math.fsum(r["total"] for r in long_only),
                settlement_bounds=[math.fsum(r["drain_bounds"][k] for r in rows) for k in (0, 1)],
                by_first_episode=first, all_segments=group(events), by_segment=by_class,
                after_first=group([s for s in events if s["order"]]),
                remaining_area=total-math.fsum(s["area"] for s in events),
                hot_last=details, controls=step_controls(rows))


NOTES = [
    "Post-hoc training diagnosis. Not a comparison of frozen policies or evidence of causal savings.",
    "Area is the time integral of unfinished requests (request seconds). Mean = entire area / entire arrivals.",
    "t=0 is the first deployment of a new system only. A later empty queue is still hot.",
    "H6 cold uses the pre-update Forecast with no within-system history. H7/H8 use pre-batch login regression",
    "when fit data exist. Their t=0 market samples at most 32 earlier systems without replacement.",
    "Predictions, external inputs and historical indices must match across the two arms. Count each system once",
    "for model history and both arms in all physical costs. A trial's historical prefix before --first is taken",
    "from the hashed pre-window checkpoint. Earlier raw labels are not reaudited here.",
    "Replay uses archived counts, not simulated arrivals. Check observed history and stream hash across arms.",
    "At CPU onsets verify per-AP/type CDF marks using frame keys and scale using global request IDs.",
    "Do not regenerate individual interarrival times, the native rolling hash or unlogged actor uniforms.",
    "Each consecutive run of frames ending above 10000 is a segment. The first frame can start below 10000.",
    "Segment area sums whole frames, including settlement in frame 95. Low-boundary frames remain in total.",
    "By-first-episode assigns a whole episode once. By-segment splits returns to high backlog after recovery.",
    "Re-entry need not imply an empty queue or independent event. Subgroups and system counts may overlap.",
    "Onset label uses the largest-area single resource in the full two-hour step containing the first frame.",
    "Resource area inside a partial step is bounded by max(0,V-(B-A)) and min(V,A), where B is step area,",
    "A its overlap with the segment and V the resource step area. Rounding slack is outward.",
    "The CPU contributor maximizes observed-count unit-work load with ideal uniform assignment, ignoring",
    "old work, unequal realized sizes, dispatch, radio, routing and availability. This is not a task-level trace.",
    "cold_unseen_overload means no scenario exceeded 1 on that CPU. cold_scenarios_only means some did but",
    "the point did not. Neither implies the demand was intrinsically unobservable or failure inevitable.",
    "hot_last requires the largest contributor's only cell to be the last non-STOP selection at that CPU.",
    "It is covered, not illegally missing. hot_other includes all other warm CPU cases. Other resources use own labels.",
    "Repeated counts consecutive deployments of that last singleton on the same host within the segment.",
    "Controls condition only on t and earlier frame boundaries. Entered clear means prior boundary <=10000,",
    "not zero backlog. Logged loads use current capacity and predicted rates on the finished matrix before service.",
    "For a chosen stage and actual new request sizes, give each selected host all frame CPU. Any scheduler",
    "can finish no more requests than fit, smallest sizes first. Step and onset floors cover only this business",
    "through the indicated pre-drain boundary. They are not additive across stages or successive periods.",
    "A prefix upper bound assigns every remaining RAM/disk-compatible site to the unselected target stage,",
    "ignoring pins, other coverage, contention, activation and release times. Capacity = sum_j CPU_j / work_ij.",
    "Actual uses eight realized 900 s supplies and total new request sizes. Predicted and previous use current",
    "instantaneous supply and an estimated or previous mean rate. Only actual supports a physical bound.",
    "A lead of zero means the target selection is next. A null shortage or zero floor cannot prove feasibility.",
    "The final frame includes settlement. Lower bound max(0,area-900*peak), upper min(area,backlog*drain time).",
    "No arrivals after the boundary. Per-episode and segment bounds overlap and must not be added together.",
    "Indices of pairs, arms, steps, frames, stages and nodes are zero-based. Actor updates are one-based.",
]


@torch.inference_mode()
def main():
    cli = argparse.ArgumentParser(allow_abbrev=False, description=__doc__)
    cli.add_argument("--run", choices=(H6, H7, H8), default=H6)
    cli.add_argument("--first", type=int, default=897)
    cli.add_argument("--through", type=int, default=1240)
    cli.add_argument("--out", required=True)
    args = cli.parse_args()
    run, lo, hi = args.run, args.first, args.through
    require(Path.cwd() == ROOT and 1 <= lo <= hi <= 1536 and args.out.isidentifier()
            and not (BASE/args.out).exists(), "root, inclusive update window and fresh output required")
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    start = time.perf_counter()
    sources, episodes, records = {}, [], []
    proof = provenance(run, sources)
    net = history.Forecast().eval()
    state = checkpoint(run, lo-1, sources)
    seen = set()
    for u, batch in committed(run, lo, hi, sources):
        net.load_state_dict(state[2])
        beta = login.coefficients(state[1], state[0]) if state[1] is not None else None
        incoming = []
        for p in (0, 1):
            ix = batch[2*p]["index"]
            require(ix not in seen, "duplicate independent system")
            seen.add(ix)
            rows, pieces, sample = pair(run, u, p, batch[2*p:2*p+2], state, net, beta, sources)
            episodes.extend(rows)
            records.extend(pieces)
            incoming.append(sample)
        following = checkpoint(run, u, sources)
        check_append(state, following, incoming)
        state = following
        if (u-lo+1) % 64 == 0:
            print("verified through", u, "episodes", len(episodes), "segments", len(records), flush=True)
    mid = (lo+hi)//2
    halves = [summarize([r for r in episodes if a <= r["update"] <= b],
                        [r for r in records if a <= r["update"] <= b])
              for a, b in ((lo, mid), (mid+1, hi)) if a <= b]
    artifacts = {}
    for name, objects in (("episodes", episodes), ("segments", records)):
        artifacts[name+".jsonl"] = b"".join(
            (json.dumps(r, allow_nan=False, default=native)+"\n").encode() for r in objects)
    report = dict(options=vars(args), provenance=proof, notes=NOTES, all=summarize(episodes, records),
                  halves=halves, artifact_sha256={k: digest(v) for k, v in artifacts.items()},
                  wall_before_export_s=time.perf_counter()-start)
    for filename, obj in (("summary.json", report), ("sources.json", sources)):
        artifacts[filename] = json.dumps(obj, allow_nan=False, indent=2, default=native).encode()
    dest = BASE/args.out
    dest.mkdir()
    for name, raw in artifacts.items():
        with (dest/name).open("xb") as f:
            f.write(raw)
    print(dest.name, len(episodes), "episodes", len(records), "segments", report["all"]["mean_s"], "s")


if __name__ == "__main__":
    main()
