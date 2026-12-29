"""REBUILD187 one-period environmental check with paired, fixed actions.

From the project root:
python -B -m research.REBUILD187.probe --run probe --count 8 --workers 2 --modes 8 11

Every policy head has zero logits. This is uniform sampling at the legal
choices in the sequential law, not uniform sampling over final matrices.
Draw all four actions for each seed before scoring any of them. No learned
weights, updates, selection, timeout or backlog cut-off. One sample always
includes the natural settlement of every arrival, even for a bad placement.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from itertools import combinations
import json
import math
from pathlib import Path
import sys
from time import monotonic

import numpy as np
import torch

PROJECT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT))
from agents.policy185 import Actor
from simulation.catalog187 import table187
from training.assess178 import _check_action
from training.eval180 import _directory, _digest, _publish
from training.flow187 import ROOT, World, engine, digest
from training.run178 import uniform_seed

PERIOD = 7200
STATE = ("nodes", "workers", "stages", "alpha", "beta", "kernel", "hardware",
         "factor", "links", "routes", "history", "valid", "previous", "carry")
FILTERS = {
    "all": lambda r: True,
    "pending_le10000": lambda r: r["peak"] <= 10000,
    "pending_le300": lambda r: r["peak"] <= 300,
    "lt2s_pending_le300": lambda r: r["peak"] <= 300 and r["ms"] < 2000.,
}


def require(test, label):
    if not test:
        raise ArithmeticError(label)


def write(file, doc):
    file.write(json.dumps(doc, allow_nan=False, separators=(",", ":"))+"\n")
    file.flush()


def state_hash(s):
    require(not s["t"] and not any(s[k].any() for k in ("history", "valid", "previous", "carry")),
            "not a cold-start observation")
    return digest(*(s[k] for k in STATE))


def packed(x):
    return np.packbits(x, bitorder="big").tobytes().hex()


@torch.no_grad()
def draw_all(seed, dll, mode, table, actor):
    with World(dll, seed, 1, mode=mode, table=table) as w:
        s = w.observe()
        fingerprint = state_hash(s)
        require(not any(torch.count_nonzero(t).item() for t in actor(s, None)), "nonzero logits")
        result = []
        for i in range(4):
            key = uniform_seed(187, seed, i, 0)
            action = actor.draw(s, key)
            _check_action(action)
            x = action["x"]
            require(x.shape == (22, 32) and np.isin(x, (0, 1)).all() and x.any(1).all()
                    and (x.T@s["stages"][:, 6:8] <= s["nodes"][:, 1:3]).all(), "illegal matrix")
            x.setflags(write=False)
            result.append((x,dict(seed=seed, lane=i, draw=key, x_hex=packed(x), frame=fingerprint,
                               actions=action["actions"].tolist(), forced=bool(action["forced"]))))
    return result


def inspect(w, y, record, mode, x, origin, reference):
    seed, lane = record["seed"], record["lane"]
    n = int(y["arrived"])
    require(n > 0 and n == y["completed"] and y["done"] and not y["pending"] and not y["age"],
            "incomplete settlement")
    require(record["x_hex"] == packed(x) and np.array_equal(x, w.previous),
            "matrix changed during evaluation")
    fp = tuple(map(int, w.fingerprint()))
    windows = y["windows"]
    services = windows.sum(axis=(0, 1))
    lengths = np.bincount(origin["stages"][:, 0].astype(int), minlength=8)
    require(windows.shape == (8, 32, 8) and windows.sum() == n and
            fp[1:] == (n, int(services@lengths), n), "request or stage census")
    z = y["dwell"]
    radio = z[2992:]
    parts = [float(a.sum()) for a in (z[:704], z[704:2992], radio)]
    for value in (y["cost"], y["area"], math.fsum(parts), y["boundary_dwell"].sum()+y["tail"]):
        require(math.isclose(value, y["delay"], rel_tol=3.e-8, abs_tol=.0001), "ledger mismatch")
    supply, throttled, changes = (np.asarray(y[key]) for key in ("supply", "throttled_s", "rate_changes"))
    for a in (supply, throttled, changes):
        require(a.shape == (32,) and np.isfinite(a).all() and (a >= 0.).all(), "bad CPU telemetry")
    average = origin["nodes"][:, 0]
    np.testing.assert_allclose(supply, PERIOD*average, rtol=0., atol=2.e-8*PERIOD)
    require((throttled <= PERIOD+1.e-6).all() and np.array_equal(changes, changes.round()),
            "invalid CPU changes")
    if mode == 8:
        require(not throttled.any() and not changes.any(), "constant control changed rates")
    else:
        workers = origin["workers"]
        low = np.where(workers==8, 2.10, 1.90)
        high = workers*low
        busy = PERIOD*(high-average)/(high-low)
        varies = (y['contract']>0) & (busy >= 1.e-8) & (PERIOD-busy >= 1.e-8)
        np.testing.assert_allclose(throttled, np.where(varies, busy, 0.), rtol=0., atol=1.e-5)
        require(np.array_equal(changes > 0, varies), "missing or unexpected rate changes")
    witness = dict(census=fp, windows=windows, access=radio,
                   boundary_access=y["boundary_dwell"][2992:])
    for key, value in witness.items():
        np.testing.assert_array_equal(value, reference.setdefault(key, value),
                                      err_msg=f"{key} differs, seed {seed} mode {mode} lane {lane}")
    # Realized CPU volume, unlike the variation pattern, must be common
    # across every branch. Within a mode even the timing counters must match.
    np.testing.assert_allclose(supply, reference.setdefault("supply", supply), rtol=0., atol=4.e-8*PERIOD)
    for key, value in (("throttled_s", throttled), ("rate_changes", changes)):
        np.testing.assert_array_equal(value, reference.setdefault((key, mode), value))
    q = y["queue"].sum(0)
    duty = y["served"].sum(0)/PERIOD
    quantiles = w.latencies()
    require(quantiles["count"] == n, "latency census")
    quantiles.pop("histogram")
    return dict(seed=seed, mode=mode, lane=lane, draw=record["draw"], x_hex=record["x_hex"],
                copies=int(x.sum()), stage_copies=x.sum(1).tolist(), node_copies=x.sum(0).tolist(),
                forced=record["forced"], frame=record["frame"], network=w.network_digest,
                factor=w.factor_digest, ids=w.ids_digest, fingerprint=fp[0], census=fp,
                windows_sha256=digest(windows), service_counts=services.tolist(),
                access_by_ap_s=radio.tolist(), boundary_access_sha256=digest(witness["boundary_access"]),
                supply=supply.tolist(), max_supply_error=float(np.max(np.abs(supply-PERIOD*average))),
                throttled_s=throttled.tolist(), rate_changes=changes.tolist(),
                n=n, completed=int(y["completed"]), remaining=int(y["pending"]),
                peak=int(y["boundary_pending"]), tail_s=float(y["tail"]), final_time_s=float(y["time"]),
                request_s=float(y["delay"]), ms=1000.*float(y["delay"])/n, parts_s=parts,
                parts_ms=(1000.*np.asarray(parts)/n).tolist(),
                boundary_sharing_ms=[float(1000*q[:32].sum()/n), float(1000*q[32:].sum()/n)],
                duty=[float(duty[:32].max()), float(duty[32:].max())], quantiles=quantiles)


def median(values):
    return float(np.median(values)) if values else None


def stats(rows):
    by_seed = {}
    for row in rows:
        by_seed.setdefault(row["seed"], []).append(row)
    n = sum(r["n"] for r in rows)
    result = dict(deployments=len(rows), seeds=len(by_seed), scored=n,
                  over_10k=sum(r["peak"] > 10000 for r in rows))
    if not n:
        return result
    spread = []
    for seed, group in by_seed.items():
        if len({r["x_hex"] for r in group}) < 2:
            continue
        ordered = sorted(group, key=lambda r: r["ms"])
        lo, hi = ordered[0], ordered[-1]
        spread.append(dict(seed=seed, lanes=[r["lane"] for r in ordered],
                           range_ms=hi["ms"]-lo["ms"],
                           median_pair_gap_ms=median([b["ms"]-a["ms"] for a,b in combinations(ordered, 2)
                                                      if a["x_hex"] != b["x_hex"]]),
                           slow_minus_fast_parts_ms=(np.array(hi["parts_ms"])-lo["parts_ms"]).tolist()))
    result.update(ms=1000.*math.fsum(r["request_s"] for r in rows)/n,
                  median_ms=median([r["ms"] for r in rows]), peak=max(r["peak"] for r in rows),
                  parts_ms=(1000.*np.sum([r["parts_s"] for r in rows], axis=0)/n).tolist(),
                  median_peak_duty=np.median([r["duty"] for r in rows], axis=0).tolist(),
                  spread_seeds=len(spread), median_spread_ms=median([s["range_ms"] for s in spread]),
                  median_seed_pair_gap_ms=median([s["median_pair_gap_ms"] for s in spread]), spread=spread)
    return result


def comparison(left, right, condition):
    # Paired subsets always contain precisely the same seed/lane keys.
    pairs = [(r, right[k]) for k,r in left.items() if condition(r) and condition(right[k])]
    result = dict(common=len(pairs), only_left=sum(map(condition,left.values()))-len(pairs),
                  only_right=sum(map(condition,right.values()))-len(pairs))
    if not pairs:
        return result
    a, b = (stats(list(g)) for g in zip(*pairs))
    deltas = [t["ms"]-r["ms"] for r,t in pairs]
    flips, eligible = 0, 0
    for (r,t), (v,u) in combinations(pairs, 2):
        if r["seed"] != v["seed"] or r["x_hex"] == v["x_hex"]:
            continue
        sign = (r["ms"]-v["ms"])*(t["ms"]-u["ms"])
        flips += int(sign < 0.)
        eligible += int(sign != 0.)
    changes = [t["range_ms"]-r["range_ms"] for r,t in zip(a["spread"], b["spread"])]
    return dict(**result, left=a, right=b, delta_ms=b["ms"]-a["ms"],
                delta_parts_ms=(np.array(b["parts_ms"])-a["parts_ms"]).tolist(),
                median_delta_ms=median(deltas), median_spread_change_ms=median(changes),
                lower_latency_right=sum(x < 0. for x in deltas), strict_rank_pairs=eligible,
                rank_reversals=flips)


def summarize(rows, modes):
    indexed = {m:{(r["seed"],r["lane"]):r for r in rows if r["mode"] == m} for m in modes}
    summary = {}
    for mode, entries in indexed.items():
        filtered = {key:stats([r for r in entries.values() if pred(r)]) for key,pred in FILTERS.items()}
        summary[mode] = dict(**filtered.pop("all"), subsets=filtered)
    comparison_sets = {}
    for i,j in combinations(sorted(modes), 2):
        x, y = indexed[i], indexed[j]
        require(x.keys() == y.keys(), "incomplete mode panel")
        for k in x:
            for key in ("draw","x_hex","frame","census","windows_sha256","network","factor","ids"):
                require(x[k][key] == y[k][key], "unpaired "+key)
        comparison_sets[f"{i}_to_{j}"] = {
            key:comparison(x, y, pred) for key,pred in FILTERS.items()}
    return dict(stats=summary, paired=comparison_sets,
                max_supply_error=max(r["max_supply_error"] for r in rows))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run", required=True)
    p.add_argument("--count", type=int, default=8, choices=range(1,9))
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--modes", type=int, nargs="+", choices=(8,10,11,12,13,14,15), default=[8,11])
    p.add_argument("--candidates", type=int, default=2)
    p.add_argument("--quantile", choices=("p25","median","p75"), default="median")
    p.add_argument("--runtime", choices=["compiler","avx2","mixed"],default="mixed")
    args = p.parse_args()
    if args.workers < 1 or not 1 <= args.candidates <= 128 or len(set(args.modes)) != len(args.modes):
        p.error("positive workers, 1..128 candidates and distinct modes required")
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    folder = _directory(ROOT, args.run)
    if folder.exists():
        raise FileExistsError(folder)
    start = monotonic()
    table = table187(runtime=args.runtime,candidates=args.candidates, quantile=args.quantile)
    dll = engine()
    folder.mkdir()
    manifest = json.loads(dll.with_suffix(".json").read_text("utf8"))
    require(_digest(dll)==manifest["sha256"], "native digest mismatch")
    seeds = list(range(187101,187101+args.count))
    names = ("agents/policy185.py","agents/reach178.py","simulation/catalog185.py",
             "training/flow187.py","training/run178.py","research/REBUILD187/probe.py")
    meta = dict(config=vars(args), seeds=seeds, dll=dll.name, sha=manifest["sha256"],
                sources={name:_digest(PROJECT/name) for name in names}, native=manifest["sources"],
                table_sha256=digest(table), lanes=4, periods=1,
                definitions=dict(parts_ms="compute, wired, access with full settlement",
                    ms="request-weighted mean across all included scores",
                    peak="unfinished exactly at the 7200 s boundary before settlement",
                    spread="within-seed slowest minus fastest, at least two distinct deployments",
                    delta="right minus left, matched seed and matrix, both satisfy the named filter",
                    sampling="zero preference at free decisions, not uniform over complete matrices"))
    _publish(folder/"run.json", meta)
    torch.manual_seed(187062)
    actor = Actor("graph","uniform").eval()
    reference_mode = 8 if 8 in args.modes else args.modes[0]
    trials = {seed:draw_all(seed,dll,reference_mode,table,actor) for seed in seeds}
    _publish(folder/"actions.json", [r for group in trials.values() for _,r in group])
    results = []
    label = {}
    try:
        with (folder/"rows.jsonl").open("x",encoding="utf8") as out:
            for seed, actions in trials.items():
                reference = {}
                for mode in args.modes:
                    label = dict(seed=seed, mode=mode)
                    with ExitStack() as stack:
                        w = stack.enter_context(World(dll,seed,1,mode=mode,table=table))
                        origin = w.observe()
                        frame = state_hash(origin)
                        require(all(frame == r["frame"] for _,r in actions), "mode changed origin")
                        children = [stack.enter_context(w.fork()) for _ in actions]
                        for b in children:
                            require(state_hash(b.observe()) == frame, "fork changed origin")
                        # Exit the pool before releasing any native world, including on failure.
                        pool = stack.enter_context(ThreadPoolExecutor(max_workers=min(4,args.workers)))
                        jobs = [pool.submit(b.step,x) for b,(x,_) in zip(children,actions)]
                        for b,job,(x,record) in zip(children,jobs,actions):
                            label["lane"] = record["lane"]
                            row = inspect(b,job.result(),record,mode,x,origin,reference)
                            write(out,row)
                            results.append(row)
                    print(seed,mode,[(round(r["ms"],2),r["peak"]) for r in results[-4:]],flush=True)
        require(len(results) == 4*len(args.modes)*len(seeds), "missing scores")
        diagnostics = summarize(results,args.modes)
    except Exception as exc:
        _publish(folder/"failure.json",dict(complete=False, completed=len(results),
                                            location=label, error=repr(exc)))
        raise
    report = dict(**meta, **diagnostics, seconds=monotonic()-start, complete=True,
                  rows_sha256=_digest(folder/"rows.jsonl"), actions_sha256=_digest(folder/"actions.json"))
    _publish(folder/"summary.json",report)
    for mode, group in report["stats"].items():
        strict = group["subsets"]["lt2s_pending_le300"]
        print(mode, "all mean ms",group["ms"], "over 10000",group["over_10k"],
              "low delay scores",strict["deployments"],"low median spread ms",strict.get("median_spread_ms"))


if __name__ == "__main__":
    main()
