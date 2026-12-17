"""Verify and aggregate REBUILD30 logs. No simulation or policy calls."""
from pathlib import Path
import re

import numpy as np

from verify_rebuild30 import (BASE, ROOT, BUDGET, DYNAMIC, FIXED, GROUPS, LIMIT, PATHS,
                              SEEDS, STEPS, digest, prior, read, rows, segments, write)
from analyze_rebuild25 import PERIOD, gain, interval, summarize


def catalog(name):
    text = Path("simulation/native/scenario.hpp").read_text(encoding="utf8")
    array = re.search(r" "+name+r"\[\w+\] = \{([^}]*)\}", text)[1]
    return np.fromstring(array, sep=",")


def describe(values):
    return {key: float(f(values)) for key, f in (("min", np.min), ("mean", np.mean),
                                                ("median", np.median), ("max", np.max))}


def increments(h, key):
    return np.diff([r[key] for r in h[:STEPS]], axis=0, prepend=0)


def validate_resources(s, ref):
    x = np.array([r["params"] for r in ref[:STEPS]])
    assert x.shape == (STEPS, 157) and np.isfinite(x).all()
    cpu, ram, disk = x[:, :32], x[0, 32:64], x[0, 64:96]
    assert np.all(x[:, 32:96] == x[0, 32:96])
    assert sorted(zip(ram, disk)) == sorted((r, d) for r, d, n in GROUPS for _ in range(n))
    assert ram.sum() == 672 and disk.sum() == 9216
    layout_hashes = set()
    for k in FIXED:
        layout = np.fromfile(ROOT/f"{s}-{k}.bin", np.uint8).reshape(22, 32)
        old = np.fromfile(prior.ROOT/f"{k}.bin", np.uint8).reshape(22, 32)
        assert sorted(map(tuple, layout.T)) == sorted(map(tuple, old.T))
        assert np.all(layout <= 1) and layout.any(axis=1).all()
        assert (layout.T @ catalog("STAGE_RAM") <= ram).all()
        assert (layout.T @ catalog("STAGE_SSD") <= disk).all()
        layout_hashes.add(layout.tobytes())
    assert len(layout_hashes) == len(FIXED)
    alpha, beta = x[:, 96:104], x[:, 104:112]
    relative_cpu = cpu/catalog("CPU")
    for a, width in ((relative_cpu, .15), (alpha, .15), (beta, .10)):
        assert (np.abs(a-1) <= width+1e-12).all()
    begin = catalog("START").astype(int)
    length = catalog("LEN").astype(int)
    work = catalog("WORK") * np.repeat(alpha*beta, length, axis=1)
    header = np.zeros(22)
    header[begin+length-1] = .000512
    payload = (catalog("INPUT")-header)*np.repeat(alpha, length, axis=1)+header
    payload[:, begin] = catalog("INPUT")[begin]
    np.testing.assert_allclose(x[:, 112:134], work, rtol=1e-14)
    np.testing.assert_allclose(x[:, 134:156], payload, rtol=1e-14)
    np.testing.assert_array_equal(x[:, -1], x[:, 112:134].min(1))
    c = np.diff(cpu, axis=0) != 0
    b = np.diff(alpha, axis=0) != 0
    np.testing.assert_array_equal(b, np.diff(beta, axis=0) != 0)
    rate = increments(ref, "offered").sum(1)/PERIOD
    demand = (rate*np.add.reduceat(work, begin, axis=1)).sum(1)
    payload[:, begin] = 0
    wired = (rate*np.add.reduceat(payload, begin, axis=1)).sum(1)/1000
    return dict(cpu_changes=int(c.sum()), service_changes=int(b.sum()),
                changed_bins=int((b.any(1) | c.any(1)).sum()), cpu=cpu.sum(1).tolist(),
                reference=x[:, -1].tolist(), nominal_work=demand.tolist(),
                nominal_pct=(100*demand/cpu.sum(1)).tolist(), logical_gbps=wired.tolist(),
                long=ref[STEPS-1]["long_events"], short=ref[STEPS-1]["short_events"])


def check_history(h, ref, schedule):
    assert STEPS <= len(h) <= STEPS+1 and h[-1]["pending"] == h[-1]["age"] == 0
    for i, row in enumerate(h):
        assert row["tick"] == i+1 and row["mode"] == 30
        assert row["done"] == (i == len(h)-1) and row["tail"] == (i == STEPS)
        assert row["time"] == (i+1)*PERIOD or (i == STEPS and 0 <= row["time"]-i*PERIOD <= PERIOD)
        assert row["arrived"] == row["completed"]+row["pending"] == sum(row["audit"]["counts"])
        assert np.array_equal(np.sum(row["accepted"], axis=0), row["audit"]["counts"])
        assert np.sum(row["offered"]) == row["audit"]["marks"]
        peer = ref[min(i, STEPS-1)]
        assert row["layout"] == schedule[min(i, STEPS-1)]
        assert all(row[k] == peer[k] for k in ("sources", "offered", "params"))
        assert all(row["audit"][k] == peer["audit"][k] for k in ("marks", "fingerprint"))
        if i < STEPS:
            assert all(row[k] == peer[k] for k in ("long_events", "short_events"))
        else:
            assert row["accepted"] == h[STEPS-1]["accepted"]
        for terms in (row["parts"], row["audit"]["delay"]):
            assert abs(sum(terms)-row["delay"]) <= 1e-8*row["delay"]
        err, cap, live, changed, frames = row["resource_audit"]
        assert err < 1e-4 and cap < 1e-8 and frames == min(i+2, STEPS)
        assert 0 <= changed <= live
        if i < STEPS:
            assert live == row["pending"]
    accepted = increments(h, "accepted")
    assert (accepted >= 0).all() and (increments(h, "offered") >= accepted).all()
    busy, shared = [np.diff([r[k] for r in h], axis=0, prepend=0) for k in ("busy", "shared")]
    elapsed = np.diff([r["time"] for r in h], prepend=0)
    assert np.all(shared >= -1e-6) and np.all(shared <= busy+1e-5)
    assert np.all(busy <= elapsed[:, None]+1e-5)


def verify_plan(plan, values, kind):
    order = np.array([FIXED.index(k) for k in plan["layouts"]])
    assert len(order) == STEPS and np.count_nonzero(np.diff(order)) == plan["switches"]
    area, count = values[:, 0], values[:, 1]
    t = np.arange(STEPS)
    mean = area[order, t].sum()/count[order, t].sum()
    assert np.isclose(plan["planned_ms"], 1000*mean, rtol=1e-12)
    # Independent certificate using the residual at the reported ratio.
    residual = area-mean*count
    if kind == "once":
        assert plan["switches"] <= 1
        left = residual.cumsum(axis=1).min(0)
        right = residual[:, ::-1].cumsum(axis=1).min(0)[::-1]
        minimum = min(left[-1], np.min(left[:-1]+right[1:]))
    else:
        minimum = residual.min(0).sum()
    assert abs(minimum) < 1e-10*area.sum()


def windows(fixed, best):
    ms = np.array([[interval(h, t, None if t+3 == STEPS else t+3) for h in fixed]
                   for t in range(0, STEPS, 3)])
    winners = ms.argmin(1)
    good = ms <= 1.05*ms.min(1, keepdims=True)
    coverage = int(good[:, best].sum())
    assert coverage == sum(row[best] <= 1.05*min(row) for row in ms)
    assert np.count_nonzero(winners == best) <= coverage <= STEPS//3
    common = (good[1:] & good[:-1]).any(1)
    lengths = np.diff(np.r_[0, np.flatnonzero(np.diff(winners))+1, len(winners)])
    return dict(ms=ms.tolist(), changes=int(np.count_nonzero(np.diff(winners))),
                disjoint=int((~common).sum()), durations_h=(lengths*6).tolist(),
                within5=good.sum(0).tolist(), strongest_within5=coverage,
                any_common=bool(good.all(0).any()))


def analyze():
    manifest = read(ROOT/"manifest.json")
    status = read(ROOT/"status.json")
    assert status["complete"] and status["settled"] == PATHS
    assert manifest["seeds"] == list(SEEDS) and manifest["periods"] == STEPS
    assert manifest["budget"] == BUDGET and manifest["seconds"] == LIMIT
    assert manifest["prior"] == digest(prior.ROOT/"manifest.json")
    for directory, field in ((BASE, "dll"), (ROOT, "hashes")):
        for file, value in manifest[field].items():
            assert digest(directory/file) == value
    plans = read(ROOT/"plans.json")
    assert set(plans) == set(map(str, SEEDS))
    labels = FIXED + DYNAMIC
    groups = {k: [] for k in (*labels, "best")}
    episodes = {}
    periods = tails = requests = old_tasks = 0
    max_work_error = max_cap_error = 0.
    for s in SEEDS:
        paths = {}
        plan = plans[str(s)]
        events = read(ROOT/f"{s}-R0.events.json")
        for k in labels:
            tag = f"{s}-{k}"
            assert read(ROOT/f"{tag}.events.json") == events
            h = paths[k] = rows(ROOT/f"{tag}.jsonl")
            check_history(h, paths["R0"], plan[k]["layouts"] if k in DYNAMIC else [k]*STEPS)
            periods += STEPS
            tails += len(h)-STEPS
            requests += h[-1]["arrived"]
            audit = np.array([r["resource_audit"] for r in h])
            old_tasks += int(audit[:STEPS, 3].sum())
            max_work_error = max(max_work_error, float(audit[:, 0].max()))
            max_cap_error = max(max_cap_error, float(audit[:, 1].max()))
            groups[k].append(h)
        ref = paths["R0"]
        assert len(events) == ref[STEPS-1]["long_events"] + ref[STEPS-1]["short_events"]
        previous = rows(prior.ROOT/f"{s}-R0.jsonl")
        for a, b in zip(previous[:prior.WEEK], ref):
            assert all(a[key] == b[key] for key in ("sources", "long_events", "short_events", "offered"))
            assert a["audit"]["fingerprint"] == b["audit"]["fingerprint"]
        resources = validate_resources(s, ref)
        ms = {k: interval(h) for k, h in paths.items()}
        best = min(FIXED, key=ms.get)
        groups["best"].append(paths[best])
        fixed = [paths[k] for k in FIXED]
        values = np.array([segments(h) for h in fixed])
        episode = episodes[s] = dict(resources=resources, best=best, ms=ms,
                                      windows=windows(fixed, FIXED.index(best)))
        for k in DYNAMIC:
            verify_plan(plan[k], values, k)
            switches = [2*i for i in range(1, STEPS) if plan[k]["layouts"][i] != plan[k]["layouts"][i-1]]
            # Before the first switch the entire path must agree with the
            # corresponding fixed run, including the R0 restore when applicable.
            n = switches[0]//2 if switches else len(paths[k])
            assert paths[k][:n] == paths[plan[k]["layouts"][0]][:n]
            episode[k] = dict(gain=gain(ms[best], ms[k]), switches=switches,
                              initial=plan[k]["layouts"][0], predicted=plan[k]["planned_ms"],
                              error_ms=ms[k]-plan[k]["planned_ms"])
        episode["multi_over_once"] = gain(ms["once"], ms["multi"])
    assert periods == BUDGET and tails <= PATHS and old_tasks > 0
    assert len(list(ROOT.glob("*.jsonl"))) == len(list(ROOT.glob("*.events.json"))) == PATHS
    assert len(list(ROOT.glob("*.state"))) == len(SEEDS)
    summary = {k: summarize(group, STEPS) for k, group in groups.items()}
    summary["all_fixed"] = summarize([h for k in FIXED for h in groups[k]], STEPS)
    for k in DYNAMIC:
        summary[k].update(gain=gain(summary["best"]["ms"], summary[k]["ms"]),
                          switches=sum(len(e[k]["switches"]) for e in episodes.values()),
                          consecutive=sum(int((np.diff(e[k]["switches"]) == 2).sum())
                                          for e in episodes.values()),
                          wins=sum(e[k]["gain"] > 1e-8 for e in episodes.values()),
                          max_abs_error_ms=max(abs(e[k]["error_ms"]) for e in episodes.values()))
    resource = [v["resources"] for v in episodes.values()]
    measured = {key: sum(r[key] for r in resource) for key in
                ("cpu_changes", "service_changes", "changed_bins", "long", "short")}
    for key in ("cpu", "reference", "nominal_work", "nominal_pct", "logical_gbps"):
        measured[key] = describe([r[key] for r in resource])
    w = [v["windows"] for v in episodes.values()]
    windows_all = dict(count=len(SEEDS)*STEPS//3, pairs=len(SEEDS)*(STEPS//3-1),
                       changes=sum(v["changes"] for v in w), disjoint=sum(v["disjoint"] for v in w),
                       any_common=sum(v["any_common"] for v in w),
                       durations_h=describe([x for v in w for x in v["durations_h"]]),
                       strongest_within5=sum(v["strongest_within5"] for v in w))
    output = dict(commit=manifest["commit"], elapsed=status["elapsed"], periods=periods,
                  tails=tails, requests=requests, changed_live_observations=old_tasks,
                  work_error=max_work_error, cap_error=max_cap_error, summary=summary,
                  multi_over_once=gain(summary["once"]["ms"], summary["multi"]["ms"]),
                  resource=measured, windows=windows_all, episodes=episodes)
    write(ROOT/"analysis.json", output)
    print(periods, tails, requests, measured, windows_all)
    for k in ("best", *DYNAMIC):
        print(k, summary[k]["ms"], summary[k].get("gain"), summary[k].get("switches"))


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("assertions must be enabled")
    analyze()
