"""REBUILD12 offline audit. No stepping, resampling or model inference."""
from collections import Counter
import json
from math import isclose

from analyze_rebuild11 import (checked, day_result, fingerprints, group_result, pooled,
                               ranking, week_result)
from verify_rebuild12 import (ADJACENT, DAY, DLL, FORK, GROUPS, KEYS, PERIOD,
                              RESULTS, ROOT, WEEK, digest, rows, write)


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def metrics(log):
    final = log[-1]
    n, total = final["arrived"], final["delay"]
    t = (final["tick"]-int(final["tail"]))*PERIOD
    counts, delay = (final["audit"][k] for k in ("counts", "delay"))
    return dict(ms=1000*total/n, rate=n/t, settlement_s=final["time"]-t,
                max_boundary_pending=max(r["pending"] for r in log),
                service_ms=[1000*d/c for d, c in zip(delay, counts, strict=True)],
                service_rate=[c/t for c in counts])


def validate_inputs():
    manifest = read(ROOT/"manifest.json")
    assert read(ROOT/"status.json")["complete"]
    assert manifest["groups"] == {k: list(v) for k, v in GROUPS.items()}
    assert manifest["adjacent"] == list(ADJACENT)
    assert manifest["dll"] == digest(DLL)
    assert set(manifest["hashes"]) == set(KEYS) | {"two", "one"}
    for k, value in manifest["hashes"].items():
        prior = "REBUILD11" if k in KEYS else "REBUILD09"
        assert digest(ROOT/f"{k}.bin") == value == digest(RESULTS/prior/"paired-r1"/f"{k}.bin")
    return manifest


def paired_logs():
    static, branch, adjacent = {}, {}, {}
    for seed in DAY+WEEK:
        count = 84 if seed in WEEK else 12
        static[seed] = {k: checked(ROOT/f"{seed}-{k}.jsonl", count) for k in KEYS}
        reference = fingerprints(static[seed]["base"])
        assert all(fingerprints(r) == reference for r in static[seed].values())
        if seed in ADJACENT:
            checks = {"base": static[seed]["base"]}
            for name in ("two", "one"):
                checks[name] = checked(ROOT/f"{seed}-{name}.jsonl", count)
                assert fingerprints(checks[name]) == reference
            adjacent[seed] = {k: metrics(r) for k, r in checks.items()}

    prefix = pooled(static, DAY, KEYS, 0, 2)
    origin = min(KEYS, key=lambda k: prefix[k]["ms"])
    saved = read(ROOT/"prefix.json")
    assert saved["origin"] == origin
    for k in KEYS:
        assert isclose(prefix[k]["ms"], saved["prefix_ms"][k])
    for seed in DAY:
        hold = static[seed][origin]
        branch[seed] = {origin: hold}
        for k in KEYS:
            if k == origin:
                continue
            extension = checked(ROOT/f"{seed}-{origin}-to-{k}.jsonl", 12, FORK)
            assert extension[0] == hold[FORK-1]
            full = hold[:FORK]+extension[1:]
            assert fingerprints(full) == fingerprints(hold)
            branch[seed][k] = full
    return static, branch, adjacent, prefix, origin


def describe_day(static, branch, origin):
    data = day_result(static, branch, KEYS, origin)
    data["held_change_pct"] = 100*(data["post"][origin]/data["pre"][origin]-1)
    data["post_gain_pct"] = {k: 100*x/data["switch"][origin]
                             for k, x in data["switch_gain_ms"].items()}
    data["positive"] = [k for k in KEYS if data["switch_gain_ms"][k] > 0]
    data["qualified"] = [k for k in data["sustained"]
                         if data["post_gain_pct"][k] >= 5 and data["whole_gain_ms"][k] > 0]
    data["whole"] = {k: metrics(r) for k, r in branch.items()}
    data["static"] = {k: metrics(r) for k, r in static.items()}
    return data


def audit_counts():
    paths = list(ROOT.glob("*.jsonl"))
    logs = [rows(path) for path in paths]
    forks = [r for r in logs if r[0]["tick"] == FORK]
    ticks = sum(not x["tail"] for log in logs for x in log)-len(forks)
    assert (ticks, len(logs), len(forks)) == (2360, 158, 64)
    requests = sum(r[-1]["arrived"] for r in logs)-sum(r[0]["arrived"] for r in forks)
    return dict(steps=ticks, endpoints=len(logs), switches=len(forks),
                requests=requests, tails=sum(r[-1]["tail"] for r in logs),
                max_settlement_s=max(metrics(r)["settlement_s"] for r in logs))


def analyze():
    manifest = validate_inputs()
    static, branch, adjacent, prefix, origin = paired_logs()
    daily = {s: describe_day(static[s], branch[s], origin) for s in DAY}
    groups = {}
    for group, seeds in GROUPS.items():
        if group == "week":
            continue
        summary = group_result(static, branch, seeds, KEYS, origin, daily)
        summary.update(qualified=[s for s in seeds if daily[s]["qualified"]],
                       within_five=sum(abs(daily[s]["held_change_pct"]) < 5 for s in seeds),
                       initial_leaders=dict(Counter(daily[s]["pre_best"] for s in seeds)),
                       final_leaders=dict(Counter(daily[s]["post_best"] for s in seeds)))
        groups[group] = summary
    weeks = week_result(static, WEEK, KEYS)
    for seed in WEEK:
        weeks[seed] = dict(whole={k: metrics(r) for k, r in static[seed].items()},
                           periods=[ranking(static[seed], KEYS, i, i+1) for i in range(84)])
    result = dict(commit=manifest["commit"], origin=origin, prefix=prefix, audit=audit_counts(),
                  day=daily, groups=groups, week=weeks, adjacent=adjacent)
    write(ROOT/"analysis.json", result)
    print(result["audit"], "origin", origin)
    for s, data in daily.items():
        print(s, "leaders", data["pre_best"], data["post_best"],
              "hold change %", round(data["held_change_pct"], 2),
              "post gain %", {k: round(v, 2) for k, v in data["post_gain_pct"].items()},
              "qualified", data["qualified"])
    for unit in ("daily", "periods"):
        print(unit, weeks[unit]["wins"], "gap ms", weeks[unit]["gap_ms"])


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("verification needs assertions")
    analyze()
