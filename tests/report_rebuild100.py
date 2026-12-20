"""REBUILD100: feedback diagnostics using frozen paired records only."""
from itertools import combinations
import json
import math
from pathlib import Path
import shutil
import statistics
import subprocess

import report_rebuild90 as initial
import report_rebuild93 as replay
import report_rebuild96 as layouts
import report_rebuild97 as paired

ROOT = Path("runs/results")
SEEDS = range(90000001, 90000005)


def read(path):
    return json.loads(path.read_bytes())


def paid(t):
    r = t["report"]
    value = r["age"]+r["delay"]
    assert r["pending"] == r["arrived"]-r["completed"]
    initial.close(value, t["risk"]["area"])
    return value


def metrics(t, prev=None):
    r = t["report"]
    def delta(key):
        return r[key]-(prev["report"][key] if prev else 0)
    n = delta("arrived")
    cost = paid(t)-(paid(prev) if prev else 0)
    assert n > 0 and delta("completed") > 0
    return dict(ms=1000*cost/n, completed=1000*delta("delay")/delta("completed"),
                seconds=r["time"], pending=r["pending"], n=n, area=cost,
                age_fraction=delta("age")/cost, risk=t["risk"]["reason"])


def stress(seed):
    path = initial.ROOT/"r1"
    a, b = [initial.rows(path/f"{seed}-{arm}.jsonl")[2:] for arm in ("stress", "return")]
    assert a[0] == b[0] and a[-1]["risk"]["reason"] and b[-1]["risk"]["reason"]
    out = dict(first=metrics(a[0]))
    if len(a) > 1:
        assert len(a) == len(b) == 2 and paired.arrival_id(a[1]) == paired.arrival_id(b[1])
        out.update(keep=metrics(a[1], a[0]), restore=metrics(b[1], a[0]))
    return out


def replay_test():
    path = replay.RAW
    end = read(path/"end.json")
    digest = initial.sha(path/"end.json")
    assert digest == "1b08053084a44fff727976e300caf0a0bf1160ca7f3222f66f83d5cc31b779ea"
    assert all(initial.sha(path/k) == v for k, v in end["files"].items())
    results = {}
    for seed in SEEDS:
        data = replay.one_seed(seed, end["sha"])["scales"]
        results[seed] = {k: {z: v[z] for z in ("paired_positive", "paired_zero", "trials",
                                               "separate_positive", "comparisons")}
                         for k, v in data.items() if k in ("15", "60", "120")}
    return results


def edge(a, b):
    return {k: a[k]-b[k] for k in ("ms", "completed", "pending")}


def compare(edges):
    return dict(n=len(edges), area_ties=sum(e["ms"] == 0 for e in edges),
                **{key: dict(opposite=sum(e["ms"]*e[key] < 0 for e in edges),
                             tied=sum(e["ms"] != 0 and e[key] == 0 for e in edges))
                   for key in ("completed", "pending")})


def placement(seed, original):
    sets = {}
    for tag in ("L", "R"):
        rows = {}
        for j in range(32):
            k = f"{tag}{j:02}"
            t = read(layouts.ROOT/f"{seed}-{k}.json")["end"]
            rows[k] = metrics(t)
            assert not rows[k]["risk"] and rows[k]["seconds"] == 7200
            initial.close(rows[k]["ms"], original["rows"][k]["ms"])
        sets[tag] = rows
    cube = sets["L"]
    edges = [edge(cube[a], cube[b]) for a, b in combinations(cube, 2)
             if (int(a[1:]) ^ int(b[1:])).bit_count() == 1]
    assert len(edges) == 80
    return sets, edges


def trajectory(lane):
    prev, *seq = lane
    area = tail = 0.
    scored = []
    for j, t in enumerate(seq, 1):
        d = paid(t)-paid(prev)
        assert d >= 0
        if paired.count(t) == paired.count(prev):
            assert prev["report"]["time"] >= 168*7200
            tail += d
        elif not t["risk"]["reason"]:
            initial.close(d, 900*sum(t["occupancy"]))
            m = metrics(t, prev)
            scored.append(dict(period=j, ms=m["ms"], completed=m["completed"],
                               delta_age=t["report"]["age"]-prev["report"]["age"]))
        area += d
        prev = t
    r = prev["report"]
    assert bool(r["done"]) != bool(prev["risk"]["reason"])
    initial.close(area, paid(prev))
    if r["done"]:
        initial.close(area, r["delay"])
    return dict(windows=len(seq), scored=scored, settled=r["done"], risk=prev["risk"]["reason"],
                tail=tail, paid=area, time=r["time"], pending=r["pending"])


def pulse(seed, lane, point):
    j = point["cut"]
    prev, t, b = lane[j-1:j+2]
    x = initial.rows(paired.ROOT/f"{seed}-P{j:03}.jsonl")[0]["end"]
    assert paired.arrival_id(b) == paired.arrival_id(x)
    a, hold, change = metrics(t, prev), metrics(b, t), metrics(x, t)
    assert not hold["risk"] and not change["risk"] and hold["n"] == change["n"]
    e = edge(hold, change)
    assert math.isclose(e["ms"], point["first"]["ms"], abs_tol=1e-6, rel_tol=1e-7)
    before_after = a["ms"]-change["ms"]
    drift = a["ms"]-hold["ms"]
    assert math.isclose(before_after, e["ms"]+drift, abs_tol=1e-7)
    assert before_after and e["ms"] and a["area"] != change["area"]
    return dict(id=f"{seed%10}.{j:03}", **e, previous=a["ms"], hold=hold["ms"],
                change=change["ms"], drift=drift, before_after=before_after,
                raw_before_after=a["area"]-change["area"], gain=hold["area"]-change["area"],
                n=hold["n"], hold_pending=hold["pending"], change_pending=change["pending"])


def summary(rows):
    table = compare(rows)
    if not rows:
        return table
    table.update(bigger=sum(abs(p["drift"]) > abs(p["ms"]) for p in rows),
                 median_abs_drift=statistics.median(abs(p["drift"]) for p in rows),
                 median_abs_gain=statistics.median(abs(p["ms"]) for p in rows))
    for key in ["before_after", "raw_before_after"]:
        cells = {}
        for a, name in [(True, "win"), (False, "loss")]:
            for b, label in [(True, "better"), (False, "worse")]:
                pick = [p for p in rows if (p["ms"] > 0) == a and (p[key] > 0) == b]
                cells[name+"_"+label] = len(pick)
        table[key] = cells
    positive = [p for p in rows if p["gain"] > 0]
    if positive:
        table["missed_fraction"] = (sum(p["gain"] for p in positive if p["before_after"] < 0)
                                    /sum(p["gain"] for p in positive))
    return table


def report():
    initial.current(initial.ROOT/"r1")
    micro = replay_test()
    cube, dynamic = layouts.report(), paired.report()
    src = {}
    for k, path in [(90, initial.ROOT/"r1"), (93, replay.RAW), (96, layouts.ROOT), (97, paired.ROOT)]:
        src[k] = dict(run=read(path/"end.json")["sha"], digest=initial.sha(path/"end.json"))
    assert src[90]["digest"] == "a45042c3f2a70409070d54f6ce19cb44c7a18cabbb3eac4c8ccd85d62ad1c81e"
    assert src[97]["digest"] == "c272a508d26c9253bf477742f445eae9bcc5ee2ace753c3aad4465c5f148bc5b"
    cfg = read(paired.ROOT/"manifest.json")["design"]
    samples, edges, scenes = [], [], {}
    for seed in SEEDS:
        k = str(seed)
        sub, pairs = placement(seed, cube["seeds"][k])
        edges.extend(pairs)
        lanes = {a: [cfg[k]["start"]]+[r["end"] for r in initial.rows(paired.ROOT/f"{seed}-{a}.jsonl")]
                 for a in "BXV"}
        rows = [pulse(seed, lanes["B"], p) for p in dynamic["seeds"][k]["points"]]
        samples.extend(rows)
        scenes[k] = dict(stress=stress(seed), trajectories={a: trajectory(v) for a, v in lanes.items()},
                         layouts=sub, edges=compare(pairs), micro=micro[seed], summary=summary(rows))
    assert len(samples) == 32
    bands = {}
    for low, high in [(-1, .1), (.1, 1), (1, 10), (10, math.inf)]:
        bands[str(high)] = compare([e for e in edges if low < abs(e["ms"]) <= high])
    usual = [p for p in samples if max(p["hold"], p["change"]) <= 1000]
    git = shutil.which("git") or r"C:\tool\Git\Git\cmd\git.exe"
    return dict(analysis_sha=subprocess.check_output([git, "rev-parse", "HEAD"], text=True).strip(),
                inputs=src, scenes=scenes, edges=compare(edges), bands=bands,
                samples=samples, summary=summary(samples), both_under_second=summary(usual))


if __name__ == "__main__":
    if not __debug__:
        raise ValueError("enable assertions")
    print(json.dumps(report(), allow_nan=False, sort_keys=True, indent=2))
