"""Finite sums over old physical controls. No rollout, network or parameter update."""
from collections import Counter
from hashlib import sha256
from itertools import combinations
from math import fsum, isclose, sqrt
from pathlib import Path
import json
import shutil
import subprocess

import report_rebuild106 as small
import report_rebuild97 as old

END = "c272a508d26c9253bf477742f445eae9bcc5ee2ace753c3aad4465c5f148bc5b"
K = 880200
SCALES = (0.5, 1, 5, 10, 30)
DISCOUNTS = (0.999, 0.99, 0.97, 0.95, 0.9, 0.8, 0.5)


def close(x, y):
    assert isclose(x, y, rel_tol=1e-7, abs_tol=1e-5), (x, y)


def trace(rows, start):
    prev = start
    area, counts, tail = [], [], []
    diff, ledger_gap = [], []
    for t, row in enumerate(rows, 1):
        z = row["end"]
        r, stop = z["report"], z["risk"]
        assert not old.stopped(prev) and row["period"] == t
        assert r["pending"] == r["arrived"] - r["completed"] == stop["pending"]
        close(r["delay"]+r["age"], old.area(z))
        ledger_gap.append(abs(r["delay"]+r["age"]-old.area(z)))
        delta = old.area(z)-old.area(prev)
        n = old.count(z)-old.count(prev)
        assert delta >= 0 and n >= 0
        if t > 168:
            assert not n and row["action"] == rows[167]["action"]
            tail.append(delta)
        else:
            if not stop["reason"]:
                assert n > 0 and r["time"] == t*7200
                close(delta, 900*fsum(z["occupancy"]))
                diff.append(abs(delta - 900*fsum(z["occupancy"])))
            area.append(delta)
            counts.append(n)
        prev = z
    assert old.stopped(prev)
    reason = stop["reason"]
    if reason & 1:
        close(stop["area"], 4436208000)
    if reason & 2:
        close(stop["high"], 3600)
    assert sum(counts) == r["arrived"]
    area[-1] += fsum(tail)
    reward = [-d/K for d in area]
    close(-K*fsum(reward), old.area(prev))
    result = dict(end_s=r["time"], reason=reason, pending=r["pending"],
                  decisions=len(area), complete_periods=len(diff), arrived=r["arrived"],
                  observed=old.area(prev), unfinished_elapsed=r["age"], tail=fsum(tail),
                  max_history_error=max(diff), max_report_error=max(ledger_gap),
                  reward_sum=fsum(reward))
    if reason:
        assert not r["done"]
        return result
    assert r["done"] and r["age"] == 0 and len(diff) == 168
    close(-K*fsum(reward), r["delay"])
    exact = 1000*r["delay"]/r["arrived"]
    window = [d/n for d, n in zip(area, counts, strict=True)]
    modes = dict(true_ms=exact, equal_periods=1000*fsum(window)/168)
    for cap in SCALES:
        modes[f"cap_{cap}"] = 1000*fsum(min(x, cap)*n for x, n in zip(window, counts))/sum(counts)
    for gamma in DISCOUNTS:
        numerator = fsum(d*gamma**i for i, d in enumerate(area))
        denominator = fsum(n*gamma**i for i, n in enumerate(counts))
        modes[f"gamma_{gamma}"] = 1000*numerator/denominator
    result.update(metrics=modes, above_one=sum(x > 1 for x in window),
                  peak_s=max(window), peak_t=1+window.index(max(window)),
                  over_one_share=fsum(a for a, w in zip(area, window) if w > 1)/fsum(area),
                  reconstructed_error_ms=abs(exact+1000*K*fsum(reward)/sum(counts)))
    return result


def credit():
    rows = small.load(94)["seeds"]["90000002"]["rows"]
    assert len(rows) == 31 and len({r["n"] for r in rows.values()}) == 1
    ms = {k: 1000*r["area"]/r["n"] for k, r in rows.items()}
    for k in rows:
        close(ms[k], rows[k]["ms"])
    def diff(values, q):
        w = {k: .5*(q if k == "E" else ((1-q) if "E" in k else 1)/15) for k in rows}
        close(fsum(w.values()), 1.)
        for present in (True, False):
            close(fsum(v for k, v in w.items() if ("E" in k) == present), .5)
        conditional = [2*fsum(v*w[k] for k, v in values.items() if ("E" in k) == x)
                       for x in (False, True)]
        mean = fsum(conditional)/2
        answer = dict(gap=conditional[1]-conditional[0], no_E_only_64=(1-q/2)**64)
        for name, baseline in [("zero", 0.), ("prefix", mean)]:
            estimates = {k: (v-baseline)*(.5 if "E" in k else -.5) for k, v in values.items()}
            g = fsum(v*w[k] for k, v in estimates.items())
            sd = sqrt(fsum((v-g)**2*w[k] for k, v in estimates.items()))
            close(g, answer["gap"]/4)
            answer[name] = dict(derivative=g, sd=sd)
        return answer

    a = fsum(v for k, v in ms.items() if "E" not in k)/15
    b = fsum(v for k, v in ms.items() if "E" in k and k != "E")/15
    assert max(v for k, v in ms.items() if k != "E") < 1000 < ms["E"]
    cap = {k: min(v, 1000) for k, v in ms.items()}
    return dict(no_E=a, joint=b, only_E=ms["E"], native_break=(a-b)/(ms["E"]-b),
                capped_break=(a-b)/(1000-b), raw=diff(ms, .005), capped=diff(cap, .005))


def report():
    raw = (old.ROOT/"end.json").read_bytes()
    assert sha256(raw).hexdigest() == END
    files = json.loads(raw)["files"]

    def read(name):
        buf = (old.ROOT/name).read_bytes()
        assert sha256(buf).hexdigest() == files[name]
        return json.loads(buf) if name.endswith(".json") else [json.loads(x) for x in buf.splitlines()]

    records, pairs, points = {}, {}, {}
    for seed, cfg in read("manifest.json")["design"].items():
        arms = {k: read(f"{seed}-{k}.jsonl") for k in "BXV"}
        out = {k: trace(v, cfg["start"]) for k, v in arms.items()}
        records[seed] = out
        for a, b in combinations("BXV", 2):
            for u, v in zip(arms[a][:168], arms[b][:168]):
                x, y = u["end"], v["end"]
                if not (x["risk"]["reason"] or y["risk"]["reason"]):
                    assert old.arrival_id(x) == old.arrival_id(y)
            if not (out[a]["reason"] or out[b]["reason"]):
                assert out[a]["arrived"] == out[b]["arrived"]
                pairs[seed+a+b] = {m: f-out[b]["metrics"][m] for m, f in out[a]["metrics"].items()}
        for j in old.CUTS:
            if len(arms["B"]) <= j:
                continue
            hold = read(f"{seed}-H{j:03}.jsonl")
            changed = read(f"{seed}-P{j:03}.jsonl")
            p = old.contrast(j, arms["B"], hold, changed, cfg["pair"])
            first, after = p["first"], p["after"]
            assert first is not None and not p["pulse_risk"] and not p["hold_risk"]
            result = dict(first_gain=first["gain"], first_ms=first["ms"],
                          settled_ms=p["settled"]["full_ms"] if p["settled"] else None)
            if after:
                result.update(four_gain=after["gain"], four_ms=after["ms"],
                              second_gain=after["gain"]-first["gain"])
            points[f"{seed}.{j}"] = result
    assert len(pairs) == 6 and len(points) == 32
    assert sum("four_gain" in v for v in points.values()) == 30
    assert sum(v["settled_ms"] is not None for v in points.values()) == 4
    traces = [x for scene in records.values() for x in scene.values()]
    assert Counter(x["reason"] for x in traces) == {0: 6, 1: 3, 2: 3}
    assert sum(x["complete_periods"] for x in traces) == 1732
    reversals = {m: [k for k, v in pairs.items() if v["true_ms"]*v[m] < 0]
                 for m in next(iter(pairs.values())) if m != "true_ms"}
    git = shutil.which("git") or r"C:\tool\Git\Git\cmd\git.exe"
    return dict(analysis_sha=subprocess.check_output([git, "rev-parse", "HEAD"], text=True).strip(),
                inputs={"94": small.HASH[94], "97": END}, records=records, pairs=pairs,
                reversals=reversals, points=points, credit=credit())


if __name__ == "__main__":
    if not __debug__:
        raise ValueError("requires assertions")
    print(json.dumps(report(), indent=2, sort_keys=True, allow_nan=False))
