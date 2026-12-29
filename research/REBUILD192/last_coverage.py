"""Post-hoc REBUILD192 H5/H6 physical regression and last-coverage audit.

python -B -m research.REBUILD192.last_coverage --out last_coverage_a

No World or controller execution. Only logged actions, physical ledgers and
static supply/mark reconstruction. An unoccupied cell that fails even the
relaxed RAM/disk test is impossible to add. Passing it does not certify a
legal placement because pins are deliberately ignored. No diagnostic is a
rule for the policy. Use a new output directory to repeat the calculation.
"""
import argparse
import io
import json
import os
from pathlib import Path
import subprocess
import time

for var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[var] = "1"
import numpy as np

from simulation.catalog192 import BUS, M, draw, key, provision
from .assignment_floor import BASE, ROOT, RUNS, SEED, STEP, count_short, digest, read, recover, require
from .cold_load_check import ideal_cpu

WINDOWS = {"h5_exposure": ((871, 1000), (1001, 1130), (1001, 1098), (1099, 1130)),
           "h6_joint": ((385, 512), (513, 640))}
CHECKPOINTS = {"h5_exposure": (1000, 1024), "h6_joint": (512, 640)}


def at_risk(peak):
    """Entry defined without seeing the current outcome. No re-entry."""
    return np.r_[True, np.maximum.accumulate(peak[:-1]) <= 10000]


def last_cells(x, paths, counts):
    steps, stages, n = x.shape
    stop = stages*n
    require(len(counts) == steps and len(paths) == counts.sum() and np.all(counts >= 2)
            and np.isin(x, (0, 1)).all() and x.any(2).all(), "coverage or path length")
    end = counts.cumsum()-1
    np.testing.assert_array_equal(paths[end], stop)
    np.testing.assert_array_equal(x.sum((1, 2))+1, counts)
    cells = np.delete(paths, end)
    require(cells.min() >= 0 and cells.max() < stop, "action outside matrix")
    coded = cells + np.repeat(np.arange(steps)*stop, counts-1)
    np.testing.assert_array_equal(np.sort(coded), np.flatnonzero(x))
    i, j = np.divmod(paths[end-1], n)
    return i, j, x[np.arange(steps), i].sum(1) == 1


def free_cells(x, ram, disk):
    m = x.shape[0]
    ok = ~x.astype(bool)
    for limits in (ram, disk):
        available = limits[m:] - limits[:m] @ x
        require(available.min() >= 0, "infeasible matrix")
        ok &= available >= limits[:m, None]
    return ok


def ledger(path, r, sources):
    with np.load(io.BytesIO(read(path, sources)), allow_pickle=False) as z:
        tape = {k: z[k] for k in ("x", "count", "paths",
                                     "logp", "frames", "load", "exposure", "history")}
    x, paths, counts = tape["x"], tape["paths"], tape["count"]
    f, area, h = tape["frames"], tape["exposure"], tape["history"]
    n, steps = r["nodes"], r["steps"]
    require(x.shape == (steps, M, n) and len(f) == steps*STEP and len(tape["logp"]) == len(paths)
            and f[-1, 23] == 0 and f[-1, 4] == r["drain"] and h.sum() == r["requests"]
            and f[:, 1].sum() == r["requests"] and f[:, 4].max() == r["backlog"], "inventory")
    np.testing.assert_array_equal(h.sum((1, 2)), f[:, 0])
    np.testing.assert_array_equal(np.cumsum(f[:, 0]-f[:, 1]), f[:, 23])
    np.testing.assert_allclose(area.sum(1), f[:, 3].reshape(steps, STEP).sum(1), rtol=2e-8, atol=1e-7)
    np.testing.assert_allclose([f[-1, 20], area.sum()], r["total"], rtol=2e-8, atol=1e-7)
    i, j, solo = last_cells(x, paths, counts)
    peak = f[:, 4].reshape(steps, STEP).max(1).astype(int)
    risk = at_risk(peak)
    start = np.r_[0, f[STEP-1:-1:STEP, 4]]
    steps_out = []
    ends = counts.cumsum()-1
    for t in range(steps):
        steps_out.append(dict(t=t, peak=peak[t], entry=int(start[t]),
                              risk=risk[t], first=risk[t] and peak[t] > 10000,
                              copies=counts[t]-1, last_stage=i[t], last_node=j[t],
                              last_solo=solo[t], last_load=tape["load"][t, j[t]],
                              max_cpu_load=tape["load"][t, :n].max(),
                              last_logp=tape["logp"][ends[t]-1], stop_logp=tape["logp"][ends[t]],
                              total=area[t].sum(), cpu=area[t, :n].sum(),
                              wire=area[t, n:-33].sum(), radio=area[t, -33:-1].sum(),
                              startup=area[t, -1]))
    return tape, steps_out


def context(s, caps, tape, path):
    """Re-open only detailed cases. Check ratios against actual measurements."""
    with np.load(path, allow_pickle=False) as z:
        rates, measured, offered = z["rates"], z["measured"], z["offered"]
        market = z["market"] if "market" in z else None
    T, n = len(rates), s.n
    np.testing.assert_array_equal(offered[:, 2], caps.reshape(T, STEP, -1).sum(1)*900.)
    np.testing.assert_array_equal(measured, ((offered[:, 0]+offered[:, 1])/offered[:, 2])[:, :n+s.edges])
    c = caps[:, :n].reshape(T, STEP, n)
    h = tape["history"].reshape(T, STEP, 32, 8)
    w, _, _, ratios = ideal_cpu(tape["x"], s.work, rates, h, c)
    np.testing.assert_allclose(ratios["point"], tape["load"][:, :n], rtol=2e-13, atol=1e-13)
    obs = h.sum((1, 2))/7200.
    host = w*obs[:, BUS, None]/c.mean(1)[:, None]
    np.testing.assert_allclose(host.sum(1), ratios["both"], rtol=1e-12, atol=1e-12)
    if market is not None:
        np.testing.assert_allclose(market.mean(0), rates[0].sum(0), rtol=1e-12, atol=1e-13)
    return dict(obs=obs, caps=c, weight=w, host=host, ratios=ratios, market=market,
                measured=measured, offered=offered, forecast=rates.sum(1), **tape)


def detail(s, a, record, target=None):
    """The target is selected after the outcome. Never used for the alarm."""
    t, n = record["t"], s.n
    area, x = a["exposure"][t], a["x"][t]
    c, measured = a["caps"][t], a["measured"][t]
    if target is None:
        j = int(area[:n].argmax())
        i = int(a["host"][t, :, j].argmax())
    else:
        i, j = target
    b = BUS[i]
    sites = np.flatnonzero(x[i])
    col = np.flatnonzero(x[:, j])
    k = len(sites)
    prev = a["obs"][t-1] if t else None
    weights = a["weight"][t, :, j]
    estimate = a["forecast"][t, b]
    actual = a["obs"][t, b]
    pre = x.copy()
    pre[record["last_stage"], record["last_node"]] = 0
    before = free_cells(pre, s.ram, s.disk)[record["last_stage"]]
    slots = c[:, sites]/s.work[i, sites]
    m = a["host"][t, :, j]
    final = dict(stage=i, business=b, node=j, sites=sites.tolist(), copies_i=k,
                 same_as_last=i == record["last_stage"] and j == record["last_node"],
                 relaxed_before=int(before.sum()), relaxed_after=int(free_cells(x, s.ram, s.disk).sum()),
                 dominant_resource=int(area.argmax()), node_area=area[j],
                 node_share=area[j]/area.sum(), stage_share=m[i]/m.sum() if m.sum() else None,
                 row_ideal=a["host"][t, i, sites].tolist(), row_measured=measured[sites].tolist(),
                 occupants=col.tolist(), occupant_ratios=m[col].tolist(),
                 forecast=estimate, business_rate=actual, previous_rate=prev[b] if t else None,
                 previous_proxy=(weights @ prev[BUS])/c[0, j] if t else None,
                 predicted_stage=estimate/slots[0].sum(), actual_stage=actual/slots.mean(0).sum(),
                 metered=measured[j], entry_work_ratio=a["offered"][t, 0, j]/a["offered"][t, 2, j],
                 frame_queues=a["frames"][t*STEP:(t+1)*STEP, 4].astype(int).tolist())
    final.update({k: v[t, j] for k, v in a["ratios"].items()})
    if not t and a["market"] is not None:
        scenarios = a["market"][:, BUS] @ weights / c[0, j]
        np.testing.assert_allclose(scenarios.mean(), final["point"], rtol=1e-12, atol=1e-13)
        final.update(market_gt1=int((scenarios > 1).sum()), market_max=scenarios.max(),
                     market_business_max=a["market"][:, b].max(), market_size=len(scenarios))
    return final


def necessity(s, a, cdf, t, d):
    """Single-stage proof for the selected CPU's biggest ideal contributor."""
    _, business, sizes, frames = recover(s.split, s.index, a["history"], cdf, t)
    selected = business == d["business"]
    masses, times = sizes[selected], frames[selected]
    i = d["stage"]
    sites = np.array(d["sites"])
    service = (a["caps"][t][:, sites]/s.work[i, sites]).sum(1)*900.
    end = int(np.flatnonzero(np.asarray(d["frame_queues"]) > 10000)[0])
    return dict(stage_size=masses.sum(), stage_supply=service.sum(), size_ratio=masses.sum()/service.sum(),
                step_floor=count_short(masses, service.sum()),
                first_floor=count_short(masses[times <= end], service[:end+1].sum()))



def train(name, sources):
    folder = BASE/name
    lo, hi = WINDOWS[name][0][0], WINDOWS[name][1][1]
    manifest = read(folder/"run.json", sources)
    require(digest(manifest) == RUNS[name], "training manifest")
    meta = json.loads(manifest)
    for p in ("simulation/catalog192.py", "simulation/world192.py", "simulation/edge192/engine.cpp"):
        require(digest(read(ROOT/p, sources)) == meta["hashes"][Path(p).name], "physical source drift")
    logs = read(folder/"episodes.jsonl", sources, 4*hi).splitlines()
    updates = read(folder/"updates.jsonl", sources, hi).splitlines()
    records = []
    for u in range(lo, hi+1):
        batch = [json.loads(v) for v in logs[4*u-4:4*u]]
        info = json.loads(updates[u-1])
        require(info["update"] == u and info["peak"] == max(r["backlog"] for r in batch), "update")
        for slot, r in enumerate(batch):
            ix = key("fit", SEED, ("estate", u, slot//2))
            arm = slot % 2
            require((r["update"], r["seed"], r["arm"], r["index"], r["steps"], r["split"]) ==
                    (u, SEED, arm, ix, 12, "fit"), "episode order")
            path = folder/f"e{u:05d}_{ix}_{arm}.npz"
            tape, steps = ledger(path, r, sources)
            stamp = (r["hash"], r["requests"], digest(tape["history"].tobytes()))
            if not arm:
                previous = stamp
            else:
                require(stamp == previous, "arm mismatch")
            if r["backlog"] > 10000:
                s = provision(draw("fit", ix))
                cdf, caps = s.exogenous(96)
                a = context(s, caps, tape, path)
                for row in steps:
                    d = detail(s, a, row)
                    if row["first"]:
                        d.update(necessity(s, a, cdf, row["t"], d))
                    row["cpu_detail"] = d
            records.append(dict(run=name, update=u, index=ix, arm=arm, arrival_hash=r["hash"],
                                requests=r["requests"], total=r["total"], delay=r["delay"],
                                backlog=r["backlog"], forced=r["forced"], steps=steps))
    return records


def summarize_training(records):
    steps = [s for r in records for s in r["steps"]]
    at = [s for s in steps if s["t"] and s["risk"]]
    total = sum(r["total"] for r in records)
    requests = sum(r["requests"] for r in records)
    def alarm(fn):
        rows = [s for s in at if fn(s)]
        return dict(alerts=len(rows), events=sum(int(s["first"]) for s in rows))

    def events(cold):
        pairs = [(r, s) for r in records for s in r["steps"] if s["first"] and (s["t"] == 0) == cold]
        all_area = sum(r["total"] for r, s in pairs)
        ds = [s["cpu_detail"] for r, s in pairs]
        def med(items):
            return float(np.median(items)) if items else None
        return dict(count=len(ds), episode_share=all_area/total,
                    first_step_share=sum(s["total"] for r, s in pairs)/total,
                    dominant_cpu=sum(d["dominant_resource"] == d["node"] for d in ds),
                    above_one={k: sum(int(d[k] > 1) for d in ds if d.get(k) is not None)
                               for k in ("point", "avg_supply", "worst_supply", "actual_counts", "both",
                                         "max_frame", "metered", "previous_proxy", "market_max",
                                         "predicted_stage", "actual_stage", "size_ratio")},
                    markets=sum("market_max" in d for d in ds),
                    sole_last=sum(int(s["last_solo"] and s["cpu_detail"]["same_as_last"]) for r, s in pairs),
                    one_slot_before=sum(d["relaxed_before"] == 1 for d in ds),
                    no_slot_after=sum(d["relaxed_after"] == 0 for d in ds),
                    stage_floor_over=sum(d["step_floor"] > 10000 for d in ds),
                    stage_first_floor_over=sum(d["first_floor"] > 10000 for d in ds),
                    median_copies=med([s["copies"] for r, s in pairs]),
                    median_entry=med([s["entry"] for r, s in pairs]),
                    median_ratio=med([d["business_rate"]/d["forecast"] for d in ds]),
                    median_point=med([d["point"] for d in ds]),
                    median_metered=med([d["metered"] for d in ds]))
    systems = {}
    for r in records:
        k = (r["update"], r["index"])
        systems[k] = systems.get(k, 0.) + r["total"]
    top = sorted(systems, key=systems.get, reverse=True)[:2]
    return dict(episodes=len(records), requests=requests, delay=total/requests,
                median_delay=float(np.median([r["delay"] for r in records])),
                severe=sum(r["backlog"] > 10000 for r in records), peak=max(r["backlog"] for r in records),
                severe_area_share=sum(r["total"] for r in records if r["backlog"] > 10000)/total,
                cpu_share=sum(s["cpu"] for s in steps)/total,
                top_systems=top, top_system_share=sum(systems[k] for k in top)/total,
                forced=sum(r["forced"] for r in records),
                mean_copies=float(np.mean([s["copies"] for s in steps])),
                cold=events(True), hot=events(False), hot_at_risk=len(at),
                solo=alarm(lambda s: s["last_solo"]), over100=alarm(lambda s: s["copies"] > 100),
                last_over=alarm(lambda s: s["last_load"] > 1),
                solo_over=alarm(lambda s: s["last_solo"] and s["last_load"] > 1))


def dev(name, sources, long=False):
    records = []
    for start in ((36,) if long else (0, 24)):
        for ix in range(start, start+(8 if long else 12)):
            s = provision(draw("dev", ix))
            steps = 336 if long else 12
            _, caps = s.exogenous(steps*STEP)
            versions = []
            for u in CHECKPOINTS[name][:1 if long else 2]:
                root = BASE/f"{name[:2]}_dev_{start}_{u}"
                tag = f"{name}-{u}-base"
                r, = json.loads(read(root/f"{ix}.json", sources))[tag]
                require((r["split"], r["index"], r["steps"], r["arm"]) == ("dev", ix, steps, 0),
                        "development ledger")
                path = root/f"{ix}_{tag}_0.npz"
                tape, series = ledger(path, r, sources)
                a = context(s, caps, tape, path)
                if not long:
                    for row in series:
                        row["cpu_detail"] = detail(s, a, row)
                versions.append(dict(checkpoint=u, arrival_hash=r["hash"], requests=r["requests"],
                                     backlog=r["backlog"], delay=r["delay"], total=r["total"],
                                     steps=series))
                if len(versions) == 1:
                    previous = a
                else:
                    require(versions[0]["arrival_hash"] == r["hash"], "request digest")
                    np.testing.assert_array_equal(previous["history"], a["history"])
                    for left, right in zip(versions[0]["steps"], series):
                        d = right["cpu_detail"]
                        left["later_target"] = detail(s, previous, left, (d["stage"], d["node"]))
            records.append(dict(index=ix, run=name, versions=versions))
    return records


def summarize_dev(records):
    results = {}
    for panel in zip(*(r["versions"] for r in records)):
        rows = [s for v in panel for s in v["steps"]]
        n = sum(v["requests"] for v in panel)
        results[str(panel[0]["checkpoint"])] = dict(systems=len(panel), requests=n,
            delay=sum(v["total"] for v in panel)/n, over=sum(v["backlog"] > 10000 for v in panel),
            peak=max(v["backlog"] for v in panel), copies=float(np.mean([s["copies"] for s in rows])),
            seconds_per_request={k: sum(s[k] for s in rows)/n for k in ("cpu", "wire", "radio", "startup")})
    if len(results) == 2:
        pairs = [(r["index"], b["t"], b["total"]-a["total"])
                 for r in records for a, b in zip(*(v["steps"] for v in r["versions"]))]
        net = sum(d for _, _, d in pairs)
        top = sorted(pairs, key=lambda row: -row[-1])[:3]
        results["later_minus_earlier"] = dict(steps=len(pairs), lower=sum(d < 0 for _, _, d in pairs),
            net_area=net, cold_net_share=sum(d for _, t, d in pairs if not t)/net if net else None,
            top_three=top, top_three_share=sum(d for _, _, d in top)/net if net else None)
    return results


def dump(value):
    return json.dumps(value, default=lambda v: v.item(), allow_nan=False)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", required=True)
    args = p.parse_args()
    if not args.out.isidentifier() or not args.out.startswith("last_coverage_"):
        p.error("use a new last_coverage_ directory")
    out = BASE/args.out
    if out.exists():
        raise FileExistsError(out)
    begin = time.perf_counter()
    sources, summary, artifacts = {}, {}, {}
    for name, ranges in WINDOWS.items():
        records = train(name, sources)
        info = {f"{lo}_{hi}": summarize_training([r for r in records if lo <= r["update"] <= hi])
                for lo, hi in ranges}
        days = dev(name, sources)
        long = dev(name, sources, True)
        info["day"], info["28day"] = summarize_dev(days), summarize_dev(long)
        summary[name] = info
        for k, data in (("train", records), ("day", days), ("28day", long)):
            artifacts[f"{name}_{k}.jsonl"] = "".join(dump(d)+"\n" for d in data).encode()
        print(name, len(records), round(time.perf_counter()-begin, 2), flush=True)
    summary.update(seconds=time.perf_counter()-begin,
        checkout=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        scripts={p.name: digest(p.read_bytes()) for p in [Path(__file__)] +
                 [Path(__file__).with_name(n+".py") for n in ("assignment_floor", "cold_load_check", "cap_bound")]},
        outputs={k: digest(v) for k, v in artifacts.items()}, notes=[
            "Post-hoc descriptive audit. No new training, physical rollout, policy intervention or held-out claims.",
            "Windows inclusive. The H5 split at 1099 was identified after observing failures. No independent threshold test.",
            "Ids zero-based. Area in request seconds includes startup and final natural drain. Severe if frame end >10000.",
            "First event by episode. Hot at risk means t>0 and no previous severe step. Recovery periods are excluded only from first-event risk sets.",
            "Alarm uses last placement before STOP, a single replica for that stage, and the final predicted total CPU ratio there >1.",
            "Available after matrix generation, before execution. The alarm was not used by the behavior policy.",
            "Relaxed before/after counts ignore pins. At most one slot before proves the last stage had no alternative only when it was uncovered.",
            "Detailed CPU target is chosen after observation: largest CPU exposure then its largest ideal stage contribution.",
            "Actual_counts substitutes arrivals at current supply. Avg_supply substitutes eight-frame mean for current supply. Both substitutes both.",
            "Ideal load assumes independent uniform dispatch, fixed deployment, no release delays and unit request size. Max_frame uses each frame separately.",
            "Metered ratio uses initial residual plus actual admitted work divided by integrated scheduled supply, including drain admissions.",
            "Stage floors charge the observed random sizes to a single stage with all its deployed CPUs exclusively available, from step start to first crossing or step end.",
            "Insufficient proof never establishes feasibility. Markets refer only to H6 cold steps. Previous_proxy maps the preceding two hours' counts onto current X.",
            "Training details provided for every step of severe episodes only. All episodes and all at-risk steps contribute to aggregate denominators.",
            "Day later_target on earlier ledger describes later CPU and stage on the original earlier deployment. Only t0 shares the full starting state.",
            "Day cost shares use signed net changes. No 28-day result is imputed to the later checkpoint."])
    out.mkdir()
    for name, data in artifacts.items():
        with (out/name).open("xb") as f:
            f.write(data)
    for name, obj in (("summary", summary), ("sources", sources)):
        with (out/f"{name}.json").open("x", encoding="utf8") as f:
            json.dump(obj, f, allow_nan=False, indent=2, default=lambda v: v.item())


if __name__ == "__main__":
    main()
