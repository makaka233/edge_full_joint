"""REBUILD29 paired audit. Reads saved traces only, never runs the simulator."""
from pathlib import Path
import numpy as np

from verify_rebuild29 import (BASE, ROOT, SEEDS, FIXED, WEEK, FIRST, LAST, LIMIT, BUDGET,
                              previous, original, INDEX, additional, rows, read, write, digest)
from analyze_rebuild25 import PERIOD, interval, gain, summarize
from analyze_rebuild27 import counts, distance, stats
from analyze_rebuild28 import events, fixed_result, switch

FOUR = previous.FIXED


def movement(a, b):
    """Region x service tables, arbitrary positive totals. All TV values in %."""
    x, y = a.sum(0), b.sum(0)
    assert (x > 0).all() and (y > 0).all()
    q, r = a/x, b/y
    weights = (x/x.sum()+y/y.sum())/2
    changed = q.argmax(0) != r.argmax(0)
    top_two = lambda z: np.sort(z.argsort(axis=0)[-2:], axis=0)
    return dict(spatial=float(weights @ distance(q.T, r.T)),
                area=float(distance(a.sum(1), b.sum(1))),
                service=float(distance(x, y)), total=float(100*abs(y.sum()/x.sum()-1)),
                hotspots=int(changed.sum()), hotspot_weight=float(100*weights[changed].sum()),
                top_two=int(np.any(top_two(q) != top_two(r), axis=0).sum()))


def trigger(history):
    bins = counts(history, "offered")
    for t in range(FIRST, LAST+1):
        change = movement(bins[t-8:t-2].sum(0), 3*bins[t-2:t].sum(0))
        if change["spatial"] >= 20:
            return t, change
    return 0, None


def check_events(records, ref):
    data = np.asarray(records)
    assert data.shape == (sum(events(ref[WEEK-1])), 76)
    assert np.all(np.diff(data[:, 0]) > 0)
    assert np.all((data[:, 5] >= 0) & (data[:, 5] <= 1))
    for row in ref[:WEEK]:
        seen = data[data[:, 0] < row["time"]]
        assert events(row) == (sum(seen[:, 1]), len(seen)-sum(seen[:, 1]))
    result = []
    for record in data:
        time, permanent, scale, rise, duration, rho, raw_p, cap_p, p, raw_q, cap_q, q = record[:12]
        a, b = record[12:].reshape(2, 8, 4).transpose(0, 2, 1)
        m = movement(a, b)
        assert .85 <= b.sum()/122.25 <= 1.15
        assert p <= cap_p+1e-10 and q <= cap_q+1e-10
        assert .06 <= raw_p <= .35 and .12 <= raw_q <= .48
        np.testing.assert_allclose([m["service"], m["spatial"]], [100*p, 100*q], atol=1e-7)
        if permanent:
            assert scale == 1 and duration == 0
            result.append(dict(hour=time/3600, rise=rise/3600, rho=rho, rate=b.sum(),
                               raw_service=100*raw_p, raw_spatial=100*raw_q,
                               capacity_service=100*cap_p, capacity_spatial=100*cap_q, **m))
    return result


def workload():
    # Same frozen catalog table checked by validate_catalog before the run.
    doc = Path("research/REBUILD24/SYSTEM_PARAMETERS.md").read_text(encoding="utf8")
    table = [[x.strip() for x in line.split("|")[1:-1]] for line in doc.splitlines()]
    stages = [r for r in table if len(r) == 7 and r[0].isdigit()]
    assert len(stages) == 22
    return np.array([[float(stages[j+k][4]) for j in INDEX] for k in (0, 1)])


def event_windows(paths, work):
    history = paths["R0"]
    bins = counts(history, "offered")
    increments = np.diff([r["long_events"] for r in history[:WEEK]], prepend=0)
    changes = []
    for j in np.repeat(np.arange(WEEK), increments):
        item = dict(hour=int(j*2), complete=bool(3 <= j <= WEEK-6))
        changes.append(item)
        if not item["complete"]:
            continue
        starts = (int(j)-3, int(j)+3)
        a, b = [bins[t:t+3].sum(0) for t in starts]
        rate = np.maximum(a.sum(0), b.sum(0))/(3*PERIOD)
        need = np.ceil(rate*work/18).astype(int).sum(1)
        costs = np.array([[interval(h, t, None if t+3 == WEEK else t+3)
                           for h in paths.values()] for t in starts])
        gap = 100*(costs/costs.min(1, keepdims=True)-1)
        common = np.flatnonzero(gap.max(0) <= 5)
        item.update(**movement(a, b), index=int(need[0]), verify=int(need[1]),
                    ms=costs.tolist(), common=[list(paths)[i] for i in common],
                    minimax_pct=float(gap.max(0).min()), winners=costs.argmin(1).tolist())
    return changes


def window_summary(weeks):
    valid = [e for w in weeks for e in w if e["complete"]]
    if not valid:
        return {"windows": 0}
    return dict(windows=len(valid), missing=sum(map(len, weeks))-len(valid),
                disjoint=sum(not e["common"] for e in valid),
                reversed=sum(e["winners"][0] != e["winners"][1] for e in valid),
                above20=sum(e["spatial"] >= 20 for e in valid),
                between=sum(20 <= e["spatial"] <= 40 for e in valid),
                index_over=sum(e["index"] > 16 for e in valid),
                verify_over=sum(e["verify"] > 20 for e in valid),
                **{k: stats([e[k] for e in valid]) for k in
                   ("spatial", "area", "service", "total", "hotspots", "hotspot_weight",
                    "top_two", "index", "verify", "minimax_pct")})


def check_trace(history, ref):
    assert WEEK <= len(history) <= WEEK+1 and history[-1]["done"]
    assert history[-1]["pending"] == history[-1]["age"] == 0
    for i, r in enumerate(history):
        assert r["tick"] == i+1 and r["mode"] == 29
        assert r["done"] == (i == len(history)-1) and r["tail"] == (i == WEEK)
        assert r["time"] == (i+1)*PERIOD or (i == WEEK and 0 <= r["time"]-i*PERIOD <= PERIOD)
        assert r["arrived"] == r["completed"]+r["pending"] == sum(r["audit"]["counts"])
        peer = ref[min(i, WEEK-1)]
        assert all(r[k] == peer[k] for k in ("offered", "sources"))
        assert all(r["audit"][k] == peer["audit"][k] for k in ("marks", "fingerprint"))
        assert np.sum(r["offered"]) == r["audit"]["marks"]
        assert np.array_equal(np.sum(r["accepted"], axis=0), r["audit"]["counts"])
        if i < WEEK:
            assert events(r) == events(peer)
        else:
            assert r["accepted"] == history[WEEK-1]["accepted"]
        for terms in (r["parts"], r["audit"]["delay"]):
            assert abs(sum(terms)-r["delay"]) <= 1e-8*r["delay"]
    busy, shared = [np.diff([r[k] for r in history], axis=0, prepend=0) for k in ("busy", "shared")]
    seconds = np.diff([r["time"] for r in history], prepend=0)
    assert (shared >= -1e-6).all() and (shared <= busy+1e-5).all()
    assert (busy <= seconds[:, None]+1e-5).all()
    accepted = counts(history, "accepted")
    assert np.all(accepted >= 0) and np.all(accepted <= counts(history, "offered"))


def group_result(data, keys, work):
    """Keep incompatible origins out of paired comparisons, never out of fixed results."""
    weeks, best, choice, eligible, triggered = {}, {}, {}, [], []
    for s, (fixed, continuations, origin, tick, change) in data.items():
        subset = {k: fixed[k] for k in keys}
        w = weeks[s] = fixed_result(subset)
        best[s] = subset[w["best"]]
        w.update(tick=tick, change=change, origin=origin, switches={},
                 windows=event_windows(subset, work))
        if tick and origin not in keys:
            w["eligible"] = False
            continue
        eligible.append(s)
        w["eligible"] = True
        if tick:
            triggered.append(s)
            for k in keys:
                if k != origin:
                    w["switches"][k] = switch(fixed[origin], continuations[k], tick)
            key = min(keys, key=lambda k: interval(continuations[k]))
            choice[s] = continuations[key]
            w.update(selected=key, hold_ms=interval(fixed[origin]))
        else:
            choice[s] = best[s]
        w.update(choice_ms=interval(choice[s]), gain=gain(interval(best[s]), interval(choice[s])))

    def paired(seeds):
        if not seeds:
            return None
        a, b = [summarize([group[s] for s in seeds], WEEK) for group in (best, choice)]
        return dict(seeds=seeds, weekly=a, choice=b, gain=gain(a["ms"], b["ms"]),
                    beats=sum(weeks[s]["gain"] > 0 for s in seeds))

    switches = [v for s in triggered for v in weeks[s]["switches"].values()]
    fixed = {k: summarize([data[s][0][k] for s in data], WEEK) for k in keys}
    all_fixed = summarize([data[s][0][k] for s in data for k in keys], WEEK)
    return dict(weeks=weeks, fixed=fixed, all=all_fixed, weekly=summarize(list(best.values()), WEEK),
                worst_gap={k: max(100*(w["ms"][k]/w["ms"][w["best"]]-1)
                                  for w in weeks.values()) for k in keys},
                paired=paired(eligible), triggered=paired(triggered),
                windows=window_summary([w["windows"] for w in weeks.values()]),
                switch_count=len(switches), sustained=sum(v["sustained"] for v in switches),
                sustained_weeks=sum(any(v["sustained"] for v in weeks[s]["switches"].values())
                                    for s in triggered))


def check_manifest():
    status, manifest = read(ROOT/"status.json"), read(ROOT/"manifest.json")
    assert status["complete"] and manifest["seeds"] == list(SEEDS)
    assert (manifest["first"], manifest["last"], manifest["threshold"]) == (FIRST, LAST, .2)
    assert manifest["budget"] == BUDGET and manifest["seconds"] == LIMIT
    assert manifest["baseline"] == digest(previous.ROOT/"analysis.json")
    for key, value in manifest["dll"].items():
        assert digest(BASE/key) == value
    for k in FIXED:
        assert digest(ROOT/f"{k}.bin") == manifest["hashes"][k]
        if k in FOUR:
            assert digest(previous.ROOT/f"{k}.bin") == manifest["hashes"][k]
    base = np.fromfile(ROOT/"R0.bin", np.uint8).reshape(22, 32)
    for k, layout in additional(base):
        np.testing.assert_array_equal(np.fromfile(ROOT/f"{k}.bin", np.uint8), layout.ravel())
    return status, manifest


def analyze():
    status, manifest = check_manifest()
    plan, files = read(ROOT/"prefix.json"), set()
    data, targets, prior = {}, {}, {}
    periods = tails = requests = 0
    work = workload()
    for seed in SEEDS:
        log = read(ROOT/f"{seed}-R0.events.json")

        def load(name, origin=None):
            nonlocal periods, tails, requests
            tag = original.filename(seed, name, origin=origin)
            file = ROOT/f"{tag}.jsonl"
            assert file not in files and read(ROOT/f"{tag}.events.json") == log
            files.add(file)
            segment = rows(file)
            periods += sum(not r["tail"] for r in segment)
            tails += sum(r["tail"] for r in segment)
            requests += segment[-1]["arrived"]
            return segment

        fixed = {k: load(k) for k in FIXED}
        ref = fixed["R0"]
        for h in fixed.values():
            check_trace(h, ref)
        targets[seed] = check_events(log, ref)
        old = {k: rows(previous.ROOT/f"{seed}-{k}.jsonl") for k in FOUR}
        assert list(map(events, old["R0"][:WEEK])) == list(map(events, ref[:WEEK]))
        prior[seed] = event_windows(old, work)
        tick, change = trigger(ref)
        saved = plan[str(seed)]
        assert tick == saved["tick"]
        origin, continuations = saved.get("origin"), {}
        if tick:
            costs = {k: interval(fixed[k], end=tick) for k in FIXED}
            assert origin == min(FIXED, key=costs.get) and saved["scores"] == costs
            for k in FIXED:
                prefix = fixed[origin][:tick]
                test = prefix+load(k, origin)
                requests -= prefix[-1]["arrived"]
                check_trace(test, ref)
                if k == origin:
                    assert test == fixed[origin]
                continuations[k] = test
        data[seed] = (fixed, continuations, origin, tick, change)

    assert files == set(ROOT.glob("*.jsonl")) and len(files) == status["settled"] <= 96
    assert periods == len(SEEDS)*len(FIXED)*WEEK+sum(
        len(FIXED)*(WEEK-t) for _, _, _, t, _ in data.values() if t)
    assert periods <= BUDGET and tails <= 96
    output = dict(commit=manifest["commit"], periods=periods, tails=tails, requests=requests,
                  elapsed=status["elapsed"], targets=targets, prior=prior,
                  prior_windows=window_summary(prior.values()),
                  four=group_result(data, FOUR, work), six=group_result(data, FIXED, work))
    write(ROOT/"analysis.json", output)
    print(periods, tails, requests)
    for label in ("four", "six"):
        group = output[label]
        print(label, group["switch_count"], group["sustained"],
              group["paired"] and group["paired"]["gain"])


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("assertions must be enabled")
    analyze()
