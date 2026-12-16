"""REBUILD14 offline audit of fixed layouts and switches; never step the simulator."""
from collections import Counter
from math import isclose

from analyze_rebuild11 import (best, checked, day_result, fingerprints, group_result,
                               pooled, ranking, week_result)
from analyze_rebuild12 import metrics, read
from verify_rebuild14 import (DAY, DLL, FORK, GROUPS, KEYS, PRIOR, ROOT, SITES, WEEK,
                              digest, fixtures, load_library, read_catalog, write)
from verify_rebuild12 import PERIOD, rows


def inputs():
    assert read(ROOT/"status.json")["complete"]
    manifest = read(ROOT/"manifest.json")
    assert manifest["groups"] == {g: list(ss) for g, ss in GROUPS.items()}
    assert manifest["dll"] == digest(DLL)
    assert tuple(manifest["hashes"]) == KEYS
    for k, x in fixtures(read_catalog(load_library(DLL))).items():
        path = ROOT/f"{k}.bin"
        assert digest(path) == manifest["hashes"][k] and path.read_bytes() == x.tobytes()
    return manifest


def paired_logs():
    fixed, switched = {}, {}
    for s in DAY + WEEK:
        n = 84 if s in WEEK else 12
        fixed[s] = {k: checked(ROOT/f"{s}-{k}.jsonl", n) for k in KEYS}
        # REBUILD13 used the same exogenous stream. Actual arrivals depend on completion.
        ref = fingerprints(checked(PRIOR/f"{s}-CU.jsonl", n))
        assert all(fingerprints(log) == ref for log in fixed[s].values())
    prefix = pooled(fixed, DAY, KEYS, 0, 2)
    origin = min(KEYS, key=lambda k: prefix[k]["ms"])
    saved = read(ROOT/"prefix.json")
    assert saved["origin"] == origin
    assert all(isclose(prefix[k]["ms"], saved["prefix_ms"][k]) for k in KEYS)
    for s in DAY:
        hold = fixed[s][origin]
        switched[s] = {origin: hold}
        for k in KEYS:
            if k == origin:
                continue
            suffix = checked(ROOT/f"{s}-{origin}-to-{k}.jsonl", 12, FORK)
            assert suffix[0] == hold[FORK-1]
            full = hold[:FORK]+suffix[1:]
            assert fingerprints(full) == fingerprints(hold)
            switched[s][k] = full
    return fixed, switched, prefix, origin


def describe_day(fixed, branches, origin):
    d = day_result(fixed, branches, KEYS, origin)
    d["held_change_pct"] = 100*(d["post"][origin]/d["pre"][origin]-1)
    d["gain_pct"] = {k: 100*x/d["switch"][origin] for k, x in d["switch_gain_ms"].items()}
    d["qualified"] = [k for k in d["sustained"]
                      if d["gain_pct"][k] >= 5 and d["whole_gain_ms"][k] > 0]
    d["static"] = {k: metrics(r) for k, r in fixed.items()}
    d["whole"] = {k: metrics(r) for k, r in branches.items()}
    d["periods"] = [ranking(fixed, KEYS, t, t+1) for t in range(12)]
    d["site_leaders"] = {site: [best({k: d[p][k] for k in KEYS if k.endswith(site)})
                                for p in ("pre", "post")] for site in SITES}
    for k in KEYS:
        diff = d["whole"][origin]["ms"]-d["whole"][k]["ms"]
        assert isclose(diff, d["whole_gain_ms"][k], abs_tol=1e-8)
    return d


def by_service(logs, periods):
    totals = [log[-1]["audit"] for log in logs]
    n = list(map(sum, zip(*(t["counts"] for t in totals), strict=True)))
    delay = list(map(sum, zip(*(t["delay"] for t in totals), strict=True)))
    assert len(n) == len(delay) == 8
    assert sum(n) == sum(r[-1]["arrived"] for r in logs)
    assert isclose(sum(delay), sum(r[-1]["delay"] for r in logs), rel_tol=1e-8)
    return dict(ms=[1000*d/c for d, c in zip(delay, n)],
                rate=[c/(periods*PERIOD*len(logs)) for c in n],
                contribution_ms=[1000*d/sum(n) for d in delay])


def audit_counts():
    logs = [rows(p) for p in ROOT.glob("*.jsonl")]
    forks = [r for r in logs if r[0]["tick"] == FORK]
    steps = sum(not x["tail"] for r in logs for x in r)-len(forks)
    assert (steps, len(logs), len(forks)) == (2800, 188, 80)
    requests = sum(r[-1]["arrived"] for r in logs)-sum(r[0]["arrived"] for r in forks)
    return dict(steps=steps, endpoints=len(logs), switches=len(forks), requests=requests,
                tails=sum(r[-1]["tail"] for r in logs),
                max_settlement_s=max(metrics(r)["settlement_s"] for r in logs),
                max_boundary_pending=max(x["pending"] for r in logs for x in r))


def analyze():
    manifest = inputs()
    fixed, switched, prefix, origin = paired_logs()
    daily = {s: describe_day(fixed[s], switched[s], origin) for s in DAY}
    groups = {}
    for g, seeds in dict(GROUPS, all_days=DAY).items():
        if g == "week":
            continue
        summary = group_result(fixed, switched, seeds, KEYS, origin, daily)
        summary["by_service"] = {k: by_service([fixed[s][k] for s in seeds], 12) for k in KEYS}
        summary["qualified"] = [(s, k) for s in seeds for k in daily[s]["qualified"]]
        summary["leader_changes"] = [s for s in seeds if daily[s]["pre_best"] != daily[s]["post_best"]]
        summary["period_wins"] = dict(Counter(best(r) for s in seeds for r in daily[s]["periods"]))
        groups[g] = summary
    weeks = week_result(fixed, WEEK, KEYS)
    weeks["by_service"] = {k: by_service([fixed[s][k] for s in WEEK], 84) for k in KEYS}
    weeks["by_seed"] = {s: {k: metrics(fixed[s][k]) for k in KEYS} for s in WEEK}
    weeks["by_tick"] = {s: [ranking(fixed[s], KEYS, t, t+1) for t in range(84)] for s in WEEK}
    audit = audit_counts()
    write(ROOT/"analysis.json", dict(commit=manifest["commit"], origin=origin, prefix=prefix,
          audit=audit, day=daily, groups=groups, week=weeks))
    print(audit, "origin", origin)
    print("leader changes", groups["all_days"]["leader_changes"])
    print("qualified", groups["all_days"]["qualified"])
    print("weekly", weeks["static"], weeks["periods"])


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("verification requires assertions")
    analyze()
