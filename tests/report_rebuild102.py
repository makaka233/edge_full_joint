"""REBUILD102. Exact finite-list calculations and risk audit, no environment steps."""
from math import comb, isclose
import json
import shutil
import statistics
import subprocess

import report_rebuild90 as initial
import report_rebuild96 as sample
import report_rebuild97 as paired


def hit(n, h, k):
    assert 0 <= h <= n and 0 <= k <= n
    return 1-comb(n-h, k)/comb(n, k)


def first(n, h, sampled=False):
    probs = [hit(n, h, k) for k in range(1, n+1)]
    assert isclose(sum(probs), n+1-(n+1)/(h+1))
    return dict(h=h, mean=(n+1)/(h+1) if h else None,
                p90=next((k for k, p in enumerate(probs, 1) if p >= .9), None),
                chance={k: probs[k-1] for k in [1, 2, 4, 8] if k <= n},
                interval=sample.wilson(h, n) if sampled else None)


def inventory(f, base, sampled):
    n = len(f)
    good = sum(x < base for x in f)
    high = sum(x > 1000 for x in f)
    net = [base-x for x in f]
    gain = sum(max(d, 0) for d in net)
    loss = sum(max(-d, 0) for d in net)
    excess = sum(x-base for x in f if x > 1000)
    assert base < 1000 and high < n
    counts = dict(good=good, one=sum(x <= base-1 for x in f),
                  five=sum(x <= .95*base for x in f), high=high)
    results = {}
    for name, h in counts.items():
        v = first(n, h, sampled)
        if name != "high":
            both = {}
            for k in (1, 2, 4, 8):
                p, q = hit(n, h, k), hit(n, high, k)
                joint = p+q-hit(n, h+high, k)
                assert -1e-12 <= joint <= min(p, q)+1e-12
                both[k] = max(0., joint)
            # Each non-target precedes every target with probability 1/(h+1).
            v.update(both=both, high_before=high/(h+high) if h+high else None,
                     expected_prior_high=high/(h+1), expected_prior_loss=loss/(h+1))
        results[name] = v
    severity = {}
    for seconds in (1, 10, 100):
        cutoff = 1000*seconds
        bad = [x for x in f if x > cutoff]
        kept = [base-x for x in f if x <= cutoff]
        severity[seconds] = dict(count=len(bad), chance8=hit(n, len(bad), 8),
                                 cost_share=sum(bad)/sum(f), remaining_mean=statistics.mean(kept))
    return dict(n=n, gain=gain, loss=loss, high_loss=excess, mean=statistics.mean(net),
                severity=severity,
                median=statistics.median(net), no_high=(gain-loss+excess)/(n-high),
                best=max(net), worst=min(net), outcomes=results)


def neighborhood(cost):
    b = cost[0]
    rows = []
    for j, origin in enumerate(cost):
        neighbors = [cost[j ^ (1 << i)] for i in range(5)]
        rows.append(dict(j=j, ms=origin, better=sum(y < origin for y in neighbors),
                         reach=sum(y <= b for y in neighbors),
                         material=sum(y <= b and origin-y >= 1 for y in neighbors)))
    return rows


def local_summary(rows):
    out = {}
    for label in ("better", "reach", "material"):
        hs = [r[label] for r in rows]
        out[label] = dict(n=len(hs), opportunities=sum(hs), impossible=hs.count(0),
                          histogram=[hs.count(h) for h in range(6)],
                          chances=[statistics.mean(hit(5, h, k) for h in hs) for k in range(1, 6)])
    return out


def static(t):
    b = t["base"]
    row = t["row"]["costs"]
    assert row["ABC"] == b
    costs = t["rows"]
    assert all(not v["risk"] and v["seconds"] == 7200 for v in costs.values())
    l, r, neighbor = [[costs[f"{a}{j:02}"]["ms"] for j in range(32)] for a in "LRN"]
    assert l[0] == b
    groups = {"single": [v for k, v in row.items() if k != "ABC"], "L": l[1:], "R": r}
    lists = {k: inventory(f, b, k == "R") for k, f in groups.items()}
    assert [v["n"] for v in lists.values()] == [30, 31, 32]
    rows = neighborhood(l)
    high = [dict(j=j, before=x, after=y) for j, (x, y) in enumerate(zip(r, neighbor)) if x > 1000]
    return dict(base=b, lists=lists, neighbors=rows, from_bad=local_summary([v for v in rows if v["ms"] > b]),
                high=high, incoming=sum(x <= 1000 < y for x, y in zip(r, neighbor)))


def path(seed, arm, old):
    records = initial.rows(paired.ROOT/f"{seed}-{arm}.jsonl")
    hi, costs, high_run, longest = [], [], 0, 0
    area, n = 0., 0
    for j, row in enumerate(records, 1):
        t = row["end"]
        a, m = paired.area(t), paired.count(t)
        if not t["risk"]["reason"] and j <= 168:
            assert t["report"]["time"] == 7200*j and m > n
            ms = 1000*(a-area)/(m-n)
            costs.append(ms)
            high_run = high_run+1 if ms > 1000 else 0
            if high_run:
                hi.append(j)
            longest = max(high_run, longest)
        area, n = a, m
    risk = t["risk"]["reason"]
    assert (not risk) == t["report"]["done"] == (old["status"] == "settled")
    assert risk == old["reason"] and area == old["J"]
    assert len(costs) == (len(records)-1 if risk else 168)
    endpoint = len(costs)+1 if risk else None
    return dict(first=hi[0] if hi else None, high_count=len(hi), longest=longest, peak=max(costs),
                scored=len(costs), reached=min(168, len(records)), missed=max(0, 168-len(records)),
                stop=endpoint, risk=risk, time=t["report"]["time"], paid=area, settled_ms=old["ms"],
                seconds_after_first=t["report"]["time"]-7200*hi[0] if hi and risk else None)


def pooled(points, name):
    rows = [p[name] for p in points if p[name]]
    n = sum(u["n"] for u in rows)
    gain = sum(max(u["gain"], 0) for u in rows)
    loss = sum(max(-u["gain"], 0) for u in rows)
    return dict(k=len(rows), n=n, wins=sum(u["gain"] > 0 for u in rows), gain=gain, loss=loss,
                net=1000*(gain-loss)/n, at_least_one=sum(u["ms"] >= 1 for u in rows))


def selection(log):
    sets = {"all": [], "settled": [], "risk": [], "common": []}
    for t in log["seeds"].values():
        rows = t["points"]
        sets["all"].extend(rows)
        sets[t["arms"]["B"]["status"]].extend(rows)
        sets["common"].extend(p for p in rows if p["cut"] <= 84)
    result = {}
    for name, points in sets.items():
        result[name] = {v: pooled(points, v) for v in ["first", "after"]}
    for v in ("first", "after"):
        initial.close(result["all"][v]["net"], log[v]["always"])
    return result


def survival(scenes):
    out = {}
    for label, risk in (("risk", True), ("settled", False)):
        rows = [p for t in scenes.values() for p in t["paths"].values() if bool(p["risk"]) == risk]
        out[label] = dict(arms=len(rows), paid=sum(p["paid"] for p in rows),
                          missed=sum(p["missed"] for p in rows), reached=sum(p["reached"] for p in rows),
                          scored=sum(p["scored"] for p in rows), high=sum(p["high_count"] for p in rows))
    assert sum(v["reached"]+v["missed"] for v in out.values()) == 12*168
    return out


def report():
    early = initial.current(initial.ROOT/"r1")
    layouts, dynamic = sample.report(), paired.report()
    sources = {}
    for k, root, digest in [
        (90, initial.ROOT/"r1", "a45042c3f2a70409070d54f6ce19cb44c7a18cabbb3eac4c8ccd85d62ad1c81e"),
        (94, sample.prev.RAW, "a013fef12574d940941c1995d4b329a0481a1431ee845acf579eef3abe967c19"),
        (96, sample.ROOT, "f7283e527feb23b9499f53ec7fa29a81dad40f9644ac680c6b5b82c3f27a90c7"),
        (97, paired.ROOT, "c272a508d26c9253bf477742f445eae9bcc5ee2ace753c3aad4465c5f148bc5b")]:
        assert initial.sha(root/"end.json") == digest
        sources[k] = dict(sha=json.loads((root/"manifest.json").read_bytes())["sha"], digest=digest)
    scenes, misses, origins = {}, [], []
    for seed, data in layouts["seeds"].items():
        t = static(data)
        misses.extend(v for v in t["neighbors"] if v["ms"] > t["base"])
        origins.append(t["neighbors"][0])
        d = dynamic["seeds"][seed]
        t["paths"] = {a: path(seed, a, d["arms"][a]) for a in "BXV"}
        t["unreached"] = sorted(set(paired.CUTS)-{p["cut"] for p in d["points"]})
        t["stress"] = early["per_seed"][int(seed)]["stress"]
        scenes[seed] = t
    assert len(misses) == 57
    git = shutil.which("git") or r"C:\tool\Git\Git\cmd\git.exe"
    return dict(analysis_sha=subprocess.check_output([git, "rev-parse", "HEAD"], text=True).strip(),
                inputs=sources, scenes=scenes, from_miss=local_summary(misses),
                from_base=local_summary(origins), selection=selection(dynamic), survival=survival(scenes))


if __name__ == "__main__":
    if not __debug__:
        raise ValueError("enable assertions")
    print(json.dumps(report(), sort_keys=True, indent=2, allow_nan=False))
