"""Recompute finite differences from local evidence only. No simulation."""
import hashlib
import itertools
import json
from pathlib import Path
import shutil
import subprocess

import numpy as np
import report_rebuild94 as prev

RAW = Path("runs/results/REBUILD95/r1")
SHA = "e1d9273094d84c54228b3c443637ab6c8d701fe8"
LAST = [1, 4, 7, 10, 13, 16, 19, 21]


def square(f):
    x, y = f[1]-f[0], f[2]-f[0]
    interaction = (f[3]-f[2])-x
    chosen = int(x < 0)+2*int(y < 0)
    loss = f[chosen]-min(f)
    assert loss <= abs(interaction)+1e-9
    after = [f[3]-f[2], f[3]-f[1]]
    flips = [i for i, (u, v) in enumerate(zip([x, y], after)) if u*v < 0]
    return dict(f=f, x=x, y=y, I=interaction, after=after, flips=flips,
                chosen=chosen, best=[k for k, v in enumerate(f) if v == min(f)], loss=loss)


def within(rows):
    def cost(mask):
        return rows[prev.name(mask)]["ms"]
    pairs, triples = [], []
    for a, b in itertools.combinations(prev.BITS, 2):
        for m in prev.MASKS:
            if not m & (a+b):
                vals = [cost(m+v) for v in (0, a, b, a+b)]
                pairs.append(dict(bg=prev.name(m), pair=prev.name(a+b), **square(vals)))
    for a, b, c in itertools.combinations(prev.BITS, 3):
        for m in prev.MASKS:
            if not m & (a+b+c):
                def second(n):
                    return square([cost(n+v) for v in (0, a, b, a+b)])["I"]
                lo, hi = second(m), second(m+c)
                triples.append(dict(bg=prev.name(m), triple=prev.name(a+b+c),
                                    before=lo, after=hi, third=hi-lo))
    assert len(pairs) == 70 and len(triples) == 30
    return dict(pairs=pairs, triples=triples)


def validate(r, cfg, key, costs, ref):
    t = r["end"]
    u, audit = t["report"], t["audit"]
    n = u["arrived"]
    assert r["key"] == key and r["sha"] == SHA
    assert not t["risk"]["reason"] and u["time"] == 7200 and not u["done"]
    assert u["pending"] == n-u["completed"] == t["risk"]["pending"]
    assert t["arrivals"] == ref["arrivals"] and t["frame"] == ref["frame"]
    for k in ("counts", "marks", "fingerprint"):
        assert audit[k] == ref["audit"][k]
    assert sum(audit["counts"]) == n == audit["marks"]
    m = np.array(cfg["base"], np.uint8)
    targets = []
    if key != "base":
        for s in key.split("-"):
            i, h = int(s[:-1]), cfg["nodes"]["ABCDE".index(s[-1])]
            targets.append((i, h))
            m[i, h] ^= 1
    assert r["watch"] == ([32*i+h for i, h in targets] if len(targets) == 2 else [])
    assert r["layout"] == hashlib.sha256(m.tobytes()).hexdigest()
    quota = np.array(cfg["start"]["frame"][32:96]).reshape(2, 32).T
    assert m.any(axis=1).all() and np.all(m.T @ costs <= quota)
    d = np.array(r["dispatch"])
    assert not d[m == 0].any() and (d >= 0).all() and (np.floor(d) == d).all()
    start = 0
    for count, last in zip(audit["counts"], LAST):
        chain = d[start:last+1].sum(1).tolist()
        assert sorted([count, *chain], reverse=True) == [count, *chain]
        start = last+1
    assert n-d[LAST].sum() <= u["pending"]
    arrival, area = [900*np.array(t[k]).reshape(8, 32, 8)[::-1].sum(1)
                     for k in ["arrivals", "occupancy"]]
    np.testing.assert_allclose(arrival.sum(0), audit["counts"], atol=1e-5, rtol=0)
    ages = area.sum(0)-audit["delay"]
    assert min(ages) >= -1e-5
    np.testing.assert_allclose([ages.sum(), area.sum(), sum(t["parts"]), sum(audit["delay"])],
                               [u["age"], t["risk"]["area"], u["delay"], u["delay"]],
                               atol=1e-5, rtol=1e-9)
    busy, shared = map(np.array, [t["busy"], t["shared"]])
    res, overlap = map(np.array, [r["residence"], r["overlap"]])
    assert (overlap >= 0).all() and (overlap <= shared+1e-6).all()
    assert (shared <= busy+1e-6).all() and (res >= shared+busy-1e-5).all()
    wireless = t["risk"]["area"]-res.sum()
    assert t["parts"][0]-1e-4 <= wireless <= t["parts"][0]+u["age"]+1e-4
    if len(targets) < 2 or not all(d[k] for k in targets):
        assert not overlap.any()
    if len(targets) == 2:
        assert all(j == targets[0][1] == targets[1][1] for j in np.flatnonzero(overlap[:32]))
    return dict(ms=t["risk"]["area"]*1000/n, dispatch=d,
                quarters=1000*area.sum(1)/arrival.sum(1), weights=arrival.sum(1)/n,
                service=1000*area.sum(0)/n, resources=1000*res/n, busy=1000*busy/n,
                wireless=wireless, overlap=overlap)


def analyze(pair, cfg, data):
    a, b = pair["a"], pair["b"]
    rows = [data[k] for k in ["base", a, b, a+"-"+b]]
    result = square([r["ms"] for r in rows])

    def diff(k):
        z, x, y, xy = [r[k] for r in rows]
        return (xy-y)-(x-z)

    cpu, wire = diff("resources")[:32], diff("resources")[32:]
    busy = diff("busy")
    service, quarters = diff("service"), diff("quarters")
    np.testing.assert_allclose([cpu.sum()+wire.sum(), service.sum(), quarters @ rows[0]["weights"]],
                               result["I"], rtol=0, atol=1e-6)
    overlap = rows[-1]["overlap"]
    links = np.flatnonzero(overlap[32:]).tolist()
    if "common" in pair:
        assert set(links) <= set(pair["common"])
    jobs, touched, edges = [], set(), []
    for s in [a, b]:
        i, h = int(s[:-1]), cfg["nodes"]["ABCDE".index(s[-1])]
        jobs.append([int(r["dispatch"][i, h]) for r in rows])
        owner = next(j for j, end in enumerate(LAST) if i <= end)
        touched.add(owner)
        step = 1 if s == a else 2
        for bg in [0, 3-step]:
            delta = rows[bg+step]["service"]-rows[bg]["service"]
            total = rows[bg+step]["ms"]-rows[bg]["ms"]
            np.testing.assert_allclose(delta.sum(), total, rtol=0, atol=1e-6)
            edges.append(dict(action=s, background=["base", a, b][bg], owner=owner+1,
                              own=delta[owner], total=total, services=delta.tolist(),
                              quarters=(rows[bg+step]["quarters"]-rows[bg]["quarters"]).tolist()))
    external = sum(v for j, v in enumerate(service) if j not in touched)
    return dict(pair, **result, jobs=jobs, edges=edges, cpu=cpu.sum(), wire=wire.sum(),
                busy_cpu=busy[:32].sum(), busy_wire=busy[32:].sum(),
                extra=result["I"]-busy.sum(), details=diff("resources").tolist(),
                services=service.tolist(), external=external, quarters=quarters.tolist(),
                overlap_cpu=overlap[:32].sum(), overlap_wire=overlap[32:].sum(), links=links)


def report():
    assert prev.src.sha(RAW/"end.json") == "089d9fbe3a35c41c2b2f6214dada8244ee684ba1f55b2db4a925c246bd07d3f1"
    meta, end = [json.loads((RAW/k).read_text()) for k in ["manifest.json", "end.json"]]
    assert SHA == meta["sha"] == end["sha"]
    assert end["calls"] == 110 and len(end["files"]) == 111
    assert all(prev.src.sha(RAW/k) == h for k, h in end["files"].items())
    old = prev.report()
    assert old["input_sha256"] == meta["reference"]
    cfg94 = json.loads((prev.RAW/"manifest.json").read_text())
    assert meta["quota_cost"] == cfg94["quota_cost"]
    assert prev.src.sha(RAW.parent/"engine.dll") == meta["engine"]
    calls, seeds, edges = [], {}, {}
    for seed, cfg in meta["design"].items():
        assert all(cfg[k] == v for k, v in cfg94["design"][seed].items())
        base = np.array(cfg["base"])
        costs = np.array(meta["quota_cost"])
        quota = np.array(cfg["start"]["frame"][32:96]).reshape(2, 32).T
        h = cfg["nodes"][3]
        assert not base[:, h].any() and (costs[[9, 10]] <= quota[h]).all()
        assert (costs[[9, 10]].sum(0) > quota[h]).any()
        if seed == "90000001":
            left = quota-base.T @ costs
            assert left[[0, 13]].tolist() == [[6, 172], [2, 44]]
            for i, j, host in [(1, 7, 0), (7, 1, 13)]:
                assert base[i, host] and not base[j, host] and base[i].sum() > 1
                assert min(left[host]-costs[j]) < 0 <= min(left[host]+costs[i]-costs[j])
        data = {}
        ref = json.loads((prev.RAW/f"{seed}-07.json").read_text())["end"]
        for key in cfg["keys"]:
            r = json.loads((RAW/f"{seed}-{key}.json").read_text())
            assert r["seed"] == int(seed)
            calls.append(r["call"])
            data[key] = validate(r, cfg, key, np.array(meta["quota_cost"]), ref)
        for k, mask in [("base", 7), ("10A", 6), ("10D", 15), ("10E", 23)]:
            before = json.loads((prev.RAW/f"{seed}-{mask:02d}.json").read_text())
            assert before["end"] == json.loads((RAW/f"{seed}-{k}.json").read_text())["end"]
            for h, side in zip(cfg["nodes"][3:], "DE"):
                assert data[k]["dispatch"][10, h] == old["seeds"][seed]["rows"][prev.name(mask)]["dispatch"][side]
        ws = [r["wireless"] for r in data.values()]
        assert max(ws)-min(ws) < 1e-4
        pairs = [analyze(p, cfg, data) for p in cfg["pairs"]]
        assert len(pairs) == 12
        for pair in pairs:
            for edge in pair["edges"]:
                tag = (seed, edge["action"], edge["background"])
                assert edges.setdefault(tag, edge) == edge
        seeds[seed] = dict(n=ref["report"]["arrived"], nodes=cfg["nodes"], pairs=pairs,
                           wireless_range=max(ws)-min(ws), within=within(old["seeds"][seed]["rows"]))
    assert sorted(calls) == list(range(1, 111))
    assert len(edges) == 154
    git = shutil.which("git") or r"C:\tool\Git\Git\cmd\git.exe"
    return dict(sha=SHA, engine=meta["engine"], calls=end["calls"], seconds=end["seconds"],
                input_sha256=prev.src.sha(RAW/"end.json"), seeds=seeds, distinct_edges=len(edges),
                analysis_sha=subprocess.check_output([git, "rev-parse", "HEAD"], text=True).strip())


if __name__ == "__main__":
    if not __debug__:
        raise ValueError("enable assertions")
    print(json.dumps(report(), indent=2, sort_keys=True, allow_nan=False))
