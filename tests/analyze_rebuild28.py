"""Read-only replay checks and paired comparisons. Does not call the simulator."""
import numpy as np

from verify_rebuild28 import (BASE, ROOT, SEEDS, FIXED, WEEK, FIRST, LAST, BUDGET,
                              paired, original, read, write, rows, digest)
from analyze_rebuild25 import PERIOD, gain, interval, summarize
from analyze_rebuild27 import counts, distance, from_first_day, stats


def check_path(history, reference=None):
    assert WEEK <= len(history) <= WEEK+1 and history[-1]["done"]
    assert history[-1]["pending"] == 0 and history[-1]["age"] == 0
    clocks = np.zeros((2, 136))
    for i, row in enumerate(history):
        assert row["tick"] == i+1 and row["mode"] == 28
        assert row["tail"] == (i >= WEEK) and row["done"] == (i+1 == len(history))
        assert row["time"] == (i+1)*PERIOD or (i == WEEK and 0 <= row["time"]-i*PERIOD <= PERIOD)
        assert row["arrived"] == row["completed"]+row["pending"] == sum(row["audit"]["counts"])
        assert abs(sum(row["parts"])-row["delay"]) <= 1e-8*row["delay"]
        assert abs(sum(row["audit"]["delay"])-row["delay"]) <= 1e-8*row["delay"]
        now = np.array([row["busy"], row["shared"]])
        busy, shared = now-clocks
        assert np.all(shared >= -1e-6) and np.all(busy <= row["time"]-i*PERIOD+1e-5)
        assert np.all(shared <= busy+1e-5)
        clocks = now
        ref = (history if reference is None else reference)[min(i, WEEK-1)]
        for name in ("marks", "fingerprint"):
            assert row["audit"][name] == ref["audit"][name]
        for name in ("offered", "sources"):
            assert row[name] == ref[name]
        if i < WEEK:
            assert events(row) == events(ref)
        else:
            assert row["accepted"] == history[WEEK-1]["accepted"]
        assert np.sum(row["offered"]) == row["audit"]["marks"]
        np.testing.assert_array_equal(np.sum(row["accepted"], axis=0), row["audit"]["counts"])
    offered, accepted = counts(history, "offered"), counts(history, "accepted")
    assert np.all(offered >= accepted) and np.all(accepted >= 0)


def events(row):
    return row["long_events"], row["short_events"]


def event_changes(history):
    """Descriptive only. Use 6h before the event bin and hours +6 to +12."""
    x = counts(history, "offered")
    increments = np.diff([r["long_events"] for r in history[:WEEK]], prepend=0)
    changes = []
    for j in np.repeat(np.arange(WEEK), increments):
        item = dict(hour=int(2*j), complete=bool(3 <= j <= WEEK-6))
        changes.append(item)
        if not item["complete"]:
            continue
        a = x[j-3:j].sum(0)
        b = x[j+3:j+6].sum(0)
        item.update(total=float(100*abs(b.sum()/a.sum()-1)),
                    area=float(distance(a.sum(1), b.sum(1))),
                    service=float(distance(a.sum(0), b.sum(0))),
                    joint=float(distance(a.ravel(), b.ravel())),
                    l1_rate=float(100*np.abs(a-b).sum()/a.sum()))
    return changes


def movement_summary(reports):
    changes = [e for report in reports for e in report["event_changes"] if e["complete"]]
    summary = {}
    for key in ("area", "service", "joint", "total", "l1_rate"):
        values = np.array([e[key] for e in changes])
        if values.size:
            summary[key] = dict(**stats(values), count=len(changes),
                                between_20_40=int(((values >= 20) & (values <= 40)).sum()))
    return summary


def trigger(history):
    # Reconstruct with disjoint bins, independent of the runner's cumulative calculation.
    bins = counts(history, "offered")
    for tick in range(FIRST, LAST+1):
        recent = bins[tick-2:tick].sum(0)*3
        previous = bins[tick-8:tick-2].sum(0)
        delta = np.abs(recent-previous).sum()
        if 5*delta >= previous.sum():
            return tick, float(delta/previous.sum())
    return 0, None


def demand(group):
    offered = np.array([counts(h, "offered") for h in group])
    total = offered.sum((2, 3))
    ref = total[:, :12].mean(1, keepdims=True)
    result = dict(rate=float(total.mean()/PERIOD), total_pct=stats(100*abs(total[:, 12:]/ref-1)))
    for label, values in (("area", offered.sum(3)), ("service", offered.sum(2)),
                          ("joint", offered.reshape(len(group), WEEK, -1))):
        result[label] = stats(np.stack([from_first_day(x) for x in values]))
    return result


def switch(base, test, tick):
    def compare(start, stop=None):
        end = None if stop == WEEK else stop
        return gain(interval(base, start, end), interval(test, start, end))

    blocks = [compare(j, j+3) for j in range(tick, tick+12, 3)]
    day, full = compare(tick, tick+12), compare(0)
    return dict(day=day, blocks=blocks, rest=compare(tick), full=full,
                sustained=day >= 5 and min(blocks) > 0 and full > 0)


def fixed_result(paths):
    scores = {k: interval(h) for k, h in paths.items()}
    key = min(scores, key=scores.get)
    windows = []
    for j in range(0, WEEK, 3):
        end = None if j+3 == WEEK else j+3
        costs = {k: interval(h, j, end) for k, h in paths.items()}
        windows.append(gain(costs[key], min(costs.values())))
    return dict(ms=scores, best=key, windows_5=sum(v >= 5 for v in windows),
                max_6h=max(windows), gaps={k: gain(v, scores[key]) for k, v in scores.items()})


def baseline(folder, seeds):
    fixed = [{k: rows(folder/f"{s}-{k}.jsonl") for k in FIXED} for s in seeds]
    return dict(demand=demand([w[FIXED[0]] for w in fixed]),
                weeks=[fixed_result(w) for w in fixed],
                all=summarize([w[k] for w in fixed for k in FIXED], WEEK))


def compare(paths, seeds):
    fixed = {k: summarize([paths[s][k] for s in seeds], WEEK) for k in FIXED}
    robust = {k: max(paths[s]["report"]["gaps"][k] for s in seeds) for k in FIXED}
    all_fixed = summarize([paths[s][k] for s in seeds for k in FIXED], WEEK)
    weekly = summarize([paths[s]["strongest"] for s in seeds], WEEK)
    choice = summarize([paths[s]["choice"] for s in seeds], WEEK)
    selected = [s for s in seeds if paths[s]["report"]["tick"]]
    switches = [item for s in selected for item in paths[s]["report"]["switches"].values()]
    report = dict(fixed=fixed, worst_gap=robust, all=all_fixed, weekly=weekly, choice=choice,
                  gain=gain(weekly["ms"], choice["ms"]), triggered=len(selected),
                  movement=movement_summary([paths[s]["report"] for s in seeds]),
                  beats_fixed=sum(paths[s]["report"]["gain"] > 0 for s in selected),
                  sustained=sum(x["sustained"] for x in switches), switch_count=len(switches),
                  sustained_weeks=sum(any(x["sustained"] for x in paths[s]["report"]["switches"].values())
                                      for s in selected),
                  demand=demand([paths[s][FIXED[0]] for s in seeds]))
    if selected:
        ref = summarize([paths[s]["strongest"] for s in selected], WEEK)
        best = summarize([paths[s]["choice"] for s in selected], WEEK)
        report["triggered_gain"] = gain(ref["ms"], best["ms"])
    return report


def analyze():
    status, manifest = read(ROOT/"status.json"), read(ROOT/"manifest.json")
    assert status["complete"] and manifest["seeds"] == list(SEEDS)
    assert manifest["budget"] == BUDGET and manifest["baseline"] == digest(paired.ROOT/"analysis.json")
    for key, value in manifest["dll"].items():
        assert digest(BASE/key) == value
    for key in FIXED:
        assert digest(ROOT/f"{key}.bin") == manifest["hashes"][key] == digest(paired.ROOT/f"{key}.bin")
    plan, paths, files = read(ROOT/"prefix.json"), {}, set()
    periods = tails = requests = 0
    for seed in SEEDS:
        def load(name, origin=None):
            file = ROOT/(original.filename(seed, name, origin=origin)+".jsonl")
            assert file not in files
            files.add(file)
            return rows(file)

        week = {k: load(k) for k in FIXED}
        paths[seed] = week
        ref = week[FIXED[0]]
        for h in week.values():
            check_path(h, ref)
            periods += WEEK
            tails += len(h)-WEEK
            requests += h[-1]["arrived"]
        if seed in paired.SEEDS:
            old = rows(paired.ROOT/"A"/f"{seed}-{FIXED[0]}.jsonl")
            assert list(map(events, old[:WEEK])) == list(map(events, ref[:WEEK]))
        tick, delta = trigger(ref)
        saved = plan[str(seed)]
        assert saved["tick"] == tick
        report = fixed_result(week)
        strongest = week[report["best"]]
        report.update(tick=tick, delta=delta, events=events(ref[WEEK-1]), switches={},
                      event_changes=event_changes(ref),
                      demand=demand([ref]))
        choice = strongest
        if tick:
            bins = counts(ref, "offered")
            recent, prior = bins[tick-2:tick].sum(0), bins[tick-8:tick-2].sum(0)
            report["trigger_transfer"] = dict(
                area=float(distance(recent.sum(1), prior.sum(1))),
                service=float(distance(recent.sum(0), prior.sum(0))),
                joint=float(distance(recent.ravel(), prior.ravel())))
            costs = {k: interval(week[k], end=tick) for k in FIXED}
            origin = min(costs, key=costs.get)
            assert origin == saved["origin"] and costs == saved["scores"]
            base = week[origin]
            alternatives = {}
            for k in FIXED:
                continuation = load(k, origin)
                test = base[:tick]+continuation
                check_path(test, ref)
                periods += WEEK-tick
                tails += len(test)-WEEK
                requests += test[-1]["arrived"]-base[tick-1]["arrived"]
                if k == origin:
                    assert test == base
                else:
                    report["switches"][k] = switch(base, test, tick)
                alternatives[k] = test
            best = min(FIXED, key=lambda k: interval(alternatives[k]))
            choice = alternatives[best]
            report.update(origin=origin, selected=best)
        report.update(choice_ms=interval(choice), gain=gain(interval(strongest), interval(choice)))
        week.update(report=report, strongest=strongest, choice=choice)
    assert files == set(ROOT.glob("*.jsonl")) and len(files) == status["settled"] <= 64
    assert periods <= BUDGET and tails <= 64
    output = dict(commit=manifest["commit"], periods=periods, tails=tails, requests=requests,
                  weeks={s: paths[s]["report"] for s in SEEDS},
                  groups={label: compare(paths, seeds) for label, seeds in
                          (("all", SEEDS), ("paired", SEEDS[:4]), ("additional", SEEDS[4:]))},
                  prior={m: baseline(paired.ROOT/m, SEEDS[:4]) for m in paired.MODES})
    write(ROOT/"analysis.json", output)
    print(periods, tails, requests)
    for label, group in output["groups"].items():
        print(label, group["triggered"], group["sustained"], group["gain"])


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("assertions must be enabled")
    analyze()
