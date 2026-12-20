"""REBUILD103. Offline audit of frozen role comparisons and old-scenario sensitivity."""
from collections import Counter
from itertools import permutations
import hashlib
import json
from pathlib import Path
import shutil
import statistics
import subprocess

import numpy as np
import report_rebuild94 as row
import report_rebuild97 as dynamic

RUN = Path("runs/results/REBUILD103/r1")
VERSION = "f3a1f460120b9a7cdc598738b514ad076f158a7a"
CODES = (7, 11, 15, 23, 19, 13, 21, 14, 22)
MOVES = ("ABD", "ABE", "ACD", "ACE", "BCD", "BCE")
ADD = ("ABCD", "ABCE")
EPS = 1e-6


def read(path):
    return json.loads(path.read_bytes())


def audit_inputs():
    cfg, end = read(RUN/"manifest.json"), read(RUN/"end.json")
    assert cfg["sha"] == end["sha"] == VERSION
    assert cfg["seeds"] == list(range(103790001, 103790009))
    assert tuple(cfg["codes"]) == CODES and cfg["horizon"] == 168
    assert cfg["engine"] == row.src.ENGINE and cfg["reference"] == row.src.sha(row.RAW/"end.json")
    protocol = Path("research/REBUILD103/PROTOCOL.md")
    assert cfg["protocol"] == row.src.sha(protocol)
    assert end["calls"] == 76 and end["seconds"] < 1200 and len(end["files"]) == 77
    assert all(row.src.sha(RUN/k) == v for k, v in end["files"].items())
    assert sum(p.stat().st_size for p in RUN.iterdir()) < 500_000_000
    calls = []
    for seed, code, suffix, source in [(90000001, k, "", row.RAW) for k in (7, 15)]+[
            (103790001, k, "-repeat", RUN) for k in (7, 11)]:
        item = read(RUN/f"{seed}-{code:02}{suffix}.json")
        ref = read(source/f"{seed}-{code:02}.json")
        assert item["sha"] == VERSION and item["end"] == ref["end"] and item["hosts"] == ref["hosts"]
        calls.append(item["call"])
    quota = np.array(cfg["quota_cost"])
    assert np.array_equal(quota, read(row.RAW/"manifest.json")["quota_cost"])
    scenes = {}
    for seed, m in cfg["design"].items():
        sites = row.sites(m, quota)
        frame = np.array(m["start"]["frame"])
        base = np.array(m["base"], np.uint8)
        assert base.shape == (22, 32) and base.sum() == 91
        data, anchor = {}, None
        for code in CODES:
            key = row.name(code)
            item = read(RUN/f"{seed}-{code:02}.json")
            assert (item["seed"], item["code"], item["sha"]) == (int(seed), code, VERSION)
            calls.append(item["call"])
            matrix = base.copy()
            matrix[10, m["nodes"]] = [(code >> j) & 1 for j in range(5)]
            assert matrix.any(axis=1).all() and (matrix.T@quota <= frame[32:96].reshape(2, 32).T).all()
            assert hashlib.sha256(matrix.tobytes()).hexdigest() == item["layout"]
            assert np.flatnonzero(matrix[10]).tolist() == item["hosts"]
            t = item["end"]
            r, risk, a = t["report"], t["risk"], t["audit"]
            assert r["arrived"] == sum(a["counts"]) == a["marks"]
            assert r["pending"] == r["arrived"]-r["completed"] == risk["pending"]
            assert not r["done"] and 0 < r["time"] == risk["time"] <= 7200
            row.src.close(r["age"]+r["delay"], risk["area"])
            row.src.close(sum(a["delay"]), r["delay"])
            row.src.close(sum(t["parts"]), r["delay"])
            v = dict(n=r["arrived"], area=risk["area"], pending=r["pending"],
                     time=r["time"], risk=risk["reason"], ms=None)
            if not risk["reason"]:
                assert r["time"] == 7200
                if anchor is None:
                    anchor = t
                assert dynamic.arrival_id(t) == dynamic.arrival_id(anchor)
                assert t["frame"] == anchor["frame"] and t["arrivals"] == anchor["arrivals"]
                counts = np.array(t["arrivals"]).reshape(8, 32, 8).sum((0, 1))*900
                np.testing.assert_allclose(counts, a["counts"], rtol=0, atol=1e-5)
                row.src.close(900*sum(t["occupancy"]), risk["area"])
                arrivals = 900*np.array(t["arrivals"]).reshape(8, 256).sum(1)[::-1]
                areas = 900*np.array(t["occupancy"]).reshape(8, 256).sum(1)[::-1]
                assert (arrivals > 0).all()
                v.update(ms=1000*risk["area"]/r["arrived"], counts=a["counts"],
                         quarters=(1000*areas/arrivals).tolist(), bins=arrivals.tolist(),
                         cpu=sum(t["busy"][:32]), wire=sum(t["busy"][32:]))
            data[key] = v
        scenes[seed] = dict(sites=sites, rows=data)
    assert sorted(calls) == list(range(1, 77)) and set(scenes) == set(map(str, cfg["seeds"]))
    return scenes, end


def score(data):
    r = data["rows"]
    b = r["ABC"]
    gains, breakdown = {}, {}
    for k in ADD+MOVES:
        t = r[k]
        gains[k] = None
        if b["ms"] is not None and t["ms"] is not None:
            assert b["n"] == t["n"]
            g = gains[k] = b["ms"]-t["ms"]
            cpu, wire = [(b[name]-t[name])*1000/b["n"] for name in ("cpu", "wire")]
            increments = [x-y for x, y in zip(b["quarters"], t["quarters"])]
            if "bins" in b:
                np.testing.assert_allclose(np.average(increments, weights=b["bins"]), g, atol=1e-6)
            breakdown[k] = dict(cpu=cpu, wire=wire, remainder=g-cpu-wire, bins=increments)
    def best(keys):
        if all(gains[k] is not None for k in keys):
            return max(keys, key=gains.get)
    move, add = best(MOVES), best(ADD)
    gap = gains[move]-gains[add] if move and add else None
    def sign(k, direction):
        return None if gains[k] is None else direction*gains[k] > EPS
    drops = [sign(k, -1) for k in ("BCD", "BCE")]
    tests = dict(add_D=sign("ABCD", 1), move_CD=sign("ABD", 1),
                 keep_A=None if None in drops else all(drops),
                 near=None if gap is None else abs(gap) <= .1,
                 fine=None if gap is None else abs(gap) <= .0001)
    return dict(n=b["n"], base=b["ms"], gain=gains, breakdown=breakdown, move=move,
                add=add, gap=gap, tests=tests)


def hindsight(rows, keys):
    best = [max(r["gain"][k] for k in keys) for r in rows]
    n = sum(r["n"] for r in rows)
    def pooled(v):
        return sum(x*r["n"] for x, r in zip(v, rows))/n
    return dict(n=n, fixed={k: pooled([r["gain"][k] for r in rows]) for k in keys},
                best=pooled(best), with_hold=pooled([max(g, 0) for g in best]),
                positive=sum(g > EPS for g in best), above01=sum(g > .1 for g in best),
                above1=sum(g > 1 for g in best))


def summarize(group):
    rows = list(group.values())
    tests = {k: dict(yes=sum(r["tests"][k] is True for r in rows),
                     no=sum(r["tests"][k] is False for r in rows),
                     unknown=sum(r["tests"][k] is None for r in rows)) for k in rows[0]["tests"]}
    arms = {}
    for k in ADD+MOVES:
        pairs = [(r["gain"][k], r["n"]) for r in rows if r["gain"][k] is not None]
        g = [x for x, _ in pairs]
        arms[k] = dict(n=len(g), wins=sum(x > EPS for x in g), losses=sum(x < -EPS for x in g),
                       above01=sum(x > .1 for x in g), above1=sum(x > 1 for x in g),
                       below01=sum(x < -.1 for x in g), below1=sum(x < -1 for x in g),
                       median=statistics.median(g) if g else None,
                       weighted=sum(x*n for x, n in pairs)/sum(n for _, n in pairs) if pairs else None)
    complete = [r for r in rows if r["gap"] is not None]
    return dict(tests=tests, arms=arms, winners=dict(Counter(r["move"] or "unknown" for r in rows)),
                moves=hindsight(complete, MOVES) if complete else None,
                adds=hindsight(complete, ADD) if complete else None)


def recurring(seeds, category):
    groups = {}
    for s, t in seeds.items():
        for e in t[category]:
            assert e["status"] == "paired"
            key = e["old"]+"-"+e["new"]
            groups.setdefault(key, {})[s] = -e["delta"]
    assert len(groups) == (75 if category == "adds" else 80)
    assert all(len(g) == 4 for g in groups.values())
    ranges = [(min(g.values()), max(g.values())) for g in groups.values()]
    return dict(n=len(groups), mixed=sum(a < -EPS and b > EPS for a, b in ranges),
                material=sum(a <= -.1 and b >= .1 for a, b in ranges),
                positive=sum(a > EPS for a, _ in ranges), negative=sum(b < -EPS for _, b in ranges),
                all_zero=sum(a >= -EPS and b <= EPS for a, b in ranges))


def report():
    hold, end = audit_inputs()
    old, pulses = row.report(), dynamic.report()
    assert pulses["input_sha256"] == "c272a508d26c9253bf477742f445eae9bcc5ee2ace753c3aad4465c5f148bc5b"
    old_scores = {k: score(t) for k, t in old["seeds"].items()}
    new_scores = {k: score(t) for k, t in hold.items()}
    copied = []
    for a, b in permutations(old_scores, 2):
        label = old_scores[a]["move"]
        target = old_scores[b]
        g = target["gain"][label]
        copied.append(dict(source=a, target=b, choice=label, gain=g,
                           regret=target["gain"][target["move"]]-g))
    common = {}
    for j in (1, 12, 36, 60, 84):
        common[j] = {s: next(p["first"]["ms"] for p in t["points"] if p["cut"] == j)
                     for s, t in pulses["seeds"].items()}
    git = shutil.which("git") or r"C:\tool\Git\Git\cmd\git.exe"
    return dict(analysis_sha=subprocess.check_output([git, "rev-parse", "HEAD"], text=True).strip(),
                run=VERSION, digest=row.src.sha(RUN/"end.json"), seconds=end["seconds"],
                calls=end["calls"], old=[old["input_sha256"], pulses["input_sha256"]],
                data=hold, discovery=old_scores, replication=new_scores,
                prior=summarize(old_scores), fresh=summarize(new_scores), copied=copied, common=common,
                edges={k: recurring(old["seeds"], k) for k in ("adds", "swaps")},
                zero_in_eight_upper=1-.05**(1/8))


if __name__ == "__main__":
    if not __debug__:
        raise ValueError("enable assertions")
    print(json.dumps(report(), indent=2, sort_keys=True, allow_nan=False))
