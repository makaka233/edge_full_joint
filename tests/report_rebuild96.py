"""REBUILD96. Read archived first periods, no DLL, stepping or policy calls."""
import collections
import hashlib
import itertools
import json
import math
from pathlib import Path
import shutil
import statistics
import subprocess

import numpy as np
import report_rebuild94 as prev

ROOT = Path("runs/results/REBUILD96/r1")
SHA = "d2457e7a7fa559372f6269af9d0862a4743fd509"
LEVELS = (0.95, 1.0, 1.05)
CLASSES = [(40, 640), (40, 384), (20, 448), (16, 384), (24, 640)]


def wilson(x, n):
    z = 1.959963984540054
    center = (x+z*z/2)/(n+z*z)
    half = z*math.sqrt(x*(1-x/n)+z*z/4)/(n+z*z)
    return [max(0., center-half), min(1., center+half)]


def distribution(f, base, sample=False):
    live = {k: v for k, v in f.items() if v is not None}
    hits = [sum(v <= q*base for v in live.values()) for q in LEVELS]
    vals = list(live.values())
    return dict(n=len(f), risk=len(f)-len(live), hits=hits,
                intervals=[wilson(h, len(f)) for h in hits] if sample else None,
                over_second=sum(v > 1000 for v in vals),
                best=min(live, key=live.get) if vals else None,
                stats=prev.stats(vals), ratio=prev.stats([v/base for v in vals]))


def transitions(f, edges, base):
    stats = {}
    for name, passed in [("good", True), ("other", False)]:
        choices = [(a, b) for a, b in edges if f[a] is not None and (f[a] <= base) == passed]
        comparable = [(a, b) for a, b in choices if f[b] is not None]
        delta = [f[b]-f[a] for a, b in comparable]
        cross = [(a, b) for a, b in choices if (f[b] is not None and f[b] <= base) != passed]
        stats[name] = dict(n=len(choices), origins=len({a for a, b in choices}),
                           down=sum(x < 0 for x in delta), up=sum(x > 0 for x in delta),
                           equal=delta.count(0), small=sum(abs(x) < .1 for x in delta),
                           crossed=len(cross), exposed=len({a for a, b in cross}),
                           risk=len(choices)-len(delta), large=sum(f[b] > 1.05*f[a] for a, b in comparable),
                           worst=max(((f[b]-f[a], a, b) for a, b in comparable), default=None))
    stats["unavailable_source"] = sum(f[a] is None for a, b in edges)
    assert sum(stats[k]["n"] for k in ("good", "other"))+stats["unavailable_source"] == len(edges)
    return stats


def components(vertices, adj):
    left, result = set(vertices), []
    while left:
        queue = [min(left)]
        left.remove(queue[0])
        for a in queue:
            for b in sorted(left & adj[a]):
                left.remove(b)
                queue.append(b)
        result.append(sorted(queue))
    return sorted(result, key=lambda c: (-len(c), c))


def paths(f, edges, base):
    """Only undirected complete enumerations. The random walk uses oracle costs."""
    if any(v is None for v in f.values()):
        return None
    adj = {a: set() for a in f}
    for a, b in edges:
        adj[a].add(b)
    assert all(a in adj[b] for a in adj for b in adj[a])
    order = sorted(f, key=lambda x: (f[x], x))
    good = [a for a in order if f[a] <= base]
    bad = [a for a in order if f[a] > base]
    result = dict(components=components(good, adj), good=good, bad=bad,
                  neighbors={a: sorted(v) for a, v in adj.items()})
    for name, eps in [("strict", 0), ("material", .1)]:
        chance, shortest = {}, {}
        for a in order:
            moves = sorted(b for b in adj[a] if f[b] < f[a] and f[a]-f[b] >= eps)
            if a in good:
                chance[a], shortest[a] = 1., [a]
            else:
                chance[a] = statistics.mean(chance[b] for b in moves) if moves else 0.
                ways = [[a]+shortest[b] for b in moves if shortest[b]]
                shortest[a] = min(ways, key=lambda p: (len(p), p)) if ways else []
            assert (chance[a] > 0) == bool(shortest[a])
        result[name] = dict(paths=shortest, probabilities=chance,
                            reachable=sum(bool(shortest[a]) for a in bad),
                            sum_probability=sum(chance[a] for a in bad),
                            guaranteed=sum(chance[a] == 1 for a in bad))
    # Multi-source minimax path. The key is the highest cost paid on the path.
    peak = {a: f[a] for a in good}
    route = {a: [a] for a in good}
    fixed = set()
    while peak.keys()-fixed:
        a = min(peak.keys()-fixed, key=lambda x: (peak[x], x))
        fixed.add(a)
        for b in sorted(adj[a]-fixed):
            via = max(peak[a], f[b])
            if b not in peak or via < peak[b]:
                peak[b], route[b] = via, [b]+route[a]
    barriers = {}
    for a in bad:
        if a not in peak:
            barriers[a] = None
            continue
        assert max(f[b] for b in route[a]) == peak[a] and route[a][-1] in good
        assert peak[a] == f[a] or not result["strict"]["paths"][a]
        if peak[a] > f[a]:
            lower = components([b for b in f if f[b] < peak[a]], adj)
            assert not any(a in block and set(block).intersection(good) for block in lower)
        barriers[a] = dict(rise=peak[a]-f[a], route=route[a])
    result["barriers"] = barriers
    return result


def row_report(records, base):
    f = {k: x["ms"] for k, x in records.items()}
    assert f["ABC"] == base
    edges = {"add": [], "drop": [], "move": []}
    for a, b in itertools.permutations(f, 2):
        edit = len(set(b)-set(a)), len(set(a)-set(b))
        kind = {(1, 0): "add", (0, 1): "drop", (1, 1): "move"}.get(edit)
        if kind:
            edges[kind].append((a, b))
    assert list(map(len, edges.values())) == [75, 75, 160]
    toggle = edges["add"]+edges["drop"]
    return dict(distribution=distribution(f, base), costs=f,
                transitions={k: transitions(f, e, base) for k, e in edges.items()},
                toggle=paths(f, toggle, base), move=paths(f, edges["move"], base),
                combined=paths(f, toggle+edges["move"], base))


def verify_design(cfg):
    """Reproduce the generator independently, including all input column labels."""
    q = np.array(cfg["start"]["frame"][32:96]).reshape(2, 32).T
    m = np.array(cfg["base"], np.uint8)
    groups = collections.defaultdict(list)
    for h, kind in enumerate(map(tuple, q)):
        groups[kind].append(h)
    orbit = 1
    for hs in groups.values():
        multiplicity = collections.Counter(m[:, h].tobytes() for h in hs)
        orbit *= math.factorial(len(hs))//math.prod(math.factorial(x) for x in multiplicity.values())
    for kind, pair in zip(CLASSES, cfg["pairs"], strict=True):
        assert tuple(pair) == min((a, b) for a, b in itertools.combinations(groups[kind], 2)
                                  if (m[:, a] != m[:, b]).any())
    return q, m, groups, orbit


def validate_sample(seed, cfg, cost, ref, calls):
    q, m, groups, orbit = verify_design(cfg)
    rng = np.random.Generator(np.random.PCG64([96, int(seed)]))
    rows, layouts = {}, {}
    for j in range(32):
        local = np.arange(32)
        for k, pair in enumerate(cfg["pairs"]):
            if j & (1 << k):
                local[pair] = local[pair[::-1]]
        sample = np.arange(32)
        for _, hosts in sorted(groups.items()):
            sample[hosts] = rng.permutation(hosts)
        axis = int(rng.integers(5))
        assert axis == cfg["axes"][j]
        a, b = cfg["pairs"][axis]
        neighbor = np.where(sample == a, b, np.where(sample == b, a, sample))
        for letter, perm in zip("LRN", [local, sample, neighbor]):
            key = f"{letter}{j:02}"
            layout = np.ascontiguousarray(m[:, perm])
            assert perm.tolist() == cfg["perms"][key] and np.array_equal(q[perm], q)
            assert np.all(layout.T @ cost <= q) and np.array_equal(layout.sum(1), m.sum(1))
            record = json.loads((ROOT/f"{seed}-{key}.json").read_bytes())
            assert (record["sha"], record["key"], record["seed"]) == (SHA, key, int(seed))
            assert record["layout"] == hashlib.sha256(layout.tobytes()).hexdigest()
            layouts[key] = record["layout"]
            calls.append(record["call"])
            t = record["end"]
            if key == "L00":
                assert t == ref
            risk, audit, u = t["risk"], t["audit"], t["report"]
            assert u["arrived"] == sum(audit["counts"]) == audit["marks"]
            assert u["pending"] == u["arrived"]-u["completed"] == risk["pending"]
            assert u["time"] == risk["time"] <= 7200
            prev.src.close(u["age"]+u["delay"], risk["area"])
            prev.src.close(sum(audit["delay"]), u["delay"])
            prev.src.close(sum(t["parts"]), u["delay"])
            ms, diagnostic = None, {}
            if not risk["reason"]:
                assert u["time"] == 7200 and not u["done"]
                for field in ["arrivals", "frame"]:
                    assert t[field] == ref[field]
                for field in ["fingerprint", "counts", "marks"]:
                    assert audit[field] == ref["audit"][field]
                prev.src.close(900*sum(t["occupancy"]), risk["area"])
                ms = 1000*risk["area"]/u["arrived"]
                # Post-hoc first-period diagnostics, not a change of the pass rule.
                busy = np.asarray(t["busy"][32:])
                left = np.asarray(t["residual"][64:])
                assert len(left) == len(busy) == 104 and min(left) >= -1e-7
                jmax = int(np.argmax(busy+left))
                by_service = np.asarray(t["occupancy"]).reshape(8, 32, 8).sum((0, 1))*900
                prev.src.close(sum(by_service), risk["area"])
                assert min(by_service-np.asarray(audit["delay"])) >= -1e-5
                diagnostic = dict(link=jmax, link_busy=busy[jmax], link_left=left[jmax],
                                  ratio=(busy[jmax]+left[jmax])/7200, max_cpu=max(t["busy"][:32])/7200,
                                  service_ms=(1000*by_service/u["arrived"]).tolist())
            rows[key] = dict(ms=ms, peak=t["peak"], pending=u["pending"], age=u["age"],
                             risk=risk["reason"], seconds=u["time"], area=risk["area"],
                             changes=int((layout != m).sum()), **diagnostic)
    return rows, orbit, len(set(layouts.values()))


def analyze(seed, cfg, cost, prior, calls):
    ref = json.loads((prev.RAW/f"{seed}-07.json").read_bytes())["end"]
    rows, orbit, distinct = validate_sample(seed, cfg, cost, ref, calls)
    f = {k: v["ms"] for k, v in rows.items()}
    base = f["L00"]
    local = {k: v for k, v in f.items() if k.startswith("L")}
    broad = {k: v for k, v in f.items() if k.startswith("R")}
    directed = [(f"L{j:02}", f"L{j^(1 << i):02}") for j in range(32) for i in range(5)]
    paired = [(f"R{j:02}", f"N{j:02}") for j in range(32)]
    matrix = np.array(cfg["base"])
    hamming = [2*int((matrix[:, a] != matrix[:, b]).sum()) for a, b in cfg["pairs"]]
    assert all(rows[f"L{1 << i:02}"]["changes"] == d for i, d in enumerate(hamming))
    return dict(base=base, orbit=orbit, distinct=distinct, rows=rows, pairs=cfg["pairs"],
                axes=cfg["axes"], hamming=hamming, row=row_report(prior, base),
                local=distribution(local, base), broad=distribution(broad, base, True),
                local_edges=transitions(f, directed, base), broad_edges=transitions(f, paired, base),
                local_path=paths(local, directed, base),
                strict_target=paths(local, directed, .95*base),
                loose_target=paths(local, directed, 1.05*base),
                sensitivity={str(q): dict(local=transitions(f, directed, q*base),
                                          broad=transitions(f, paired, q*base)) for q in LEVELS})


def report():
    assert prev.src.sha(ROOT/"end.json") == "f7283e527feb23b9499f53ec7fa29a81dad40f9644ac680c6b5b82c3f27a90c7"
    meta, end = [json.loads((ROOT/key).read_bytes()) for key in ("manifest.json", "end.json")]
    assert meta["sha"] == end["sha"] == SHA
    assert end["calls"] == 384 and len(end["files"]) == 385
    assert all(prev.src.sha(ROOT/k) == v for k, v in end["files"].items())
    assert meta["engine"] == prev.src.ENGINE and meta["horizon"] == 168
    assert meta["seeds"] == list(range(90000001, 90000005))
    old = prev.report()
    assert meta["reference"] == old["input_sha256"]
    orig = json.loads((prev.RAW/"manifest.json").read_bytes())
    assert meta["quota_cost"] == orig["quota_cost"]
    calls, seeds = [], {}
    for seed, cfg in meta["design"].items():
        assert all(cfg[k] == v for k, v in orig["design"][seed].items())
        seeds[seed] = analyze(seed, cfg, np.array(meta["quota_cost"]), old["seeds"][seed]["rows"], calls)
    assert sorted(calls) == list(range(1, 385))
    git = shutil.which("git") or r"C:\tool\Git\Git\cmd\git.exe"
    return dict(sha=SHA, input_sha256=prev.src.sha(ROOT/"end.json"), seeds=seeds,
                calls=end["calls"], seconds=end["seconds"], engine=meta["engine"],
                analysis_sha=subprocess.check_output([git, "rev-parse", "HEAD"], text=True).strip())


if __name__ == "__main__":
    if not __debug__:
        raise ValueError("enable assertions")
    print(json.dumps(report(), sort_keys=True, indent=2, allow_nan=False))
