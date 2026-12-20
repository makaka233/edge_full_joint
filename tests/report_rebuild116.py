"""Offline visit counts over already frozen REBUILD115/116 actions and physical traces."""
from collections import Counter, defaultdict
from hashlib import sha256
from pathlib import Path
import json
import math

import networkx as nx
import numpy as np

OLD = Path("runs/results/REBUILD115")
ROOT = Path("runs/results/REBUILD116/r1")
LARGE = [6, 12]
SMALL = [2, 5, 8, 11, 14, 17]
SERVICE = np.repeat(np.arange(8), [2, 3, 3, 3, 3, 3, 3, 2])
METHODS = ("tree", "column")


def read_file(p, expected=None):
    raw = p.read_bytes()
    if expected:
        assert sha256(raw).hexdigest() == expected
    return json.loads(raw)


def structure(x):
    count = x.sum(1)
    a, b = x[LARGE], count[LARGE]
    return dict(both_multiple=bool(min(b) >= 2),
                both_halves=bool(a[:, :16].any(1).all() and a[:, 16:].any(1).all()),
                both_single=bool(max(b) == 1),
                small2=bool(min(count[SMALL]) >= 2),
                small4=bool(min(count[SMALL]) >= 4),
                total100=bool(count.sum() >= 100))


def old_groups():
    manifest = read_file(OLD/"r1-audit.json",
                         "1e70cfb15130257b2371f55ba2c184f7c64369183f44a435ed3091c07c4a4124")
    blocks = defaultdict(list)
    for fname, h in sorted(manifest["files"].items()):
        _, frame, rev, mode, init = fname[:-4].split("-")
        f = OLD/fname
        assert sha256(f.read_bytes()).hexdigest() == h
        with np.load(f) as z:
            x = z["x"]
        assert x.shape == (128, 22, 32)
        tag = mode + ("-net" if int(init) else "-zero")
        flags = [structure(v) for v in x]
        for b in (1, 4, 16, 64, 128):
            for i in range(0, 128, b):
                t = x[i:i+b]
                row = {k: sum(y[k] for y in flags[i:i+b]) for k in flags[0]}
                row["locations"] = t[:, LARGE].any(0).sum(1).tolist()
                row["unique"] = len(set(v.tobytes() for v in t))
                blocks[tag, b].append(row)
    out = {}
    for (tag, b), items in blocks.items():
        n = len(items)
        loc = np.array([item["locations"] for item in items])
        out[f"{tag}-{b}"] = dict(n=n, locations=loc.mean(0).tolist(),
            min_locations=loc.min(0).tolist(), max_locations=loc.max(0).tolist(),
            unique_min=min(v["unique"] for v in items),
            events={k: [sum(v[k] >= j for v in items) for j in (1, 2)]
                    for k in flags[0]})
    return out


def first_half():
    # Use only the saved scores. As proved in REBUILD112 any 16 hosts can
    # cover all stages, so choices in the first half are independent by column.
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    import verify_rebuild115 as v
    columns = {c: v.options(c)[1] for c in v.CAP}
    assert all((a[:, LARGE].sum(1) <= 1).all() for a in columns.values())
    table = {}
    for f in sorted(OLD.glob("r1-*-column-*.npz")):
        _, frame, rev, mode, seed = f.stem.split("-")
        if not int(seed):
            continue
        stride = 1-2*int(rev)
        with np.load(f) as z:
            u = z["scores"][:, ::stride]
            caps = z["caps"][::stride]
        half = np.exp(u[LARGE].reshape(2, 2, 16).mean(2))
        left, right = half.T
        z = left+right+left*right
        tree_cross = float(np.prod(left*right/z))
        tree_front = float(np.prod((left+left*right)/z))
        probs = []
        for j, cap in enumerate(caps[:16]):
            a = columns[tuple(cap)]
            w = np.exp((a*u[:, j]).sum(1))
            probs.append((a[:, LARGE]*w[:, None]).sum(0)/w.sum())
        p = np.array(probs)
        col_front = float(1-(1-p).prod(0).sum()+(1-p.sum(1)).prod())
        assert 0 < col_front < 1 and 0 < tree_cross < tree_front < 1
        table[f.stem] = [tree_front, tree_cross, col_front]
    assert len(table) == 16
    return table


def pressure(x, frame, counts, elapsed):
    """One necessary CPU budget check using only arrivals up to the observed endpoint."""
    # Find a subset of stages whose required work exceeds all their hosts.
    # Rounding work down and capacity up makes this check conservative.
    need = np.array(counts)[SERVICE]*frame[112:134]
    cap = frame[:32]*elapsed
    u = 1000
    dem = np.floor(need*u).astype(np.int64)
    room = np.ceil(cap*u).astype(np.int64)
    g = nx.DiGraph()
    g.add_weighted_edges_from([("s", k, int(d)) for k, d in enumerate(dem)], weight="capacity")
    g.add_weighted_edges_from([(22+j, "t", int(c)) for j, c in enumerate(room)], weight="capacity")
    inf = int(dem.sum()+1)
    g.add_weighted_edges_from([(int(k), 22+int(j), inf) for k, j in zip(*x.nonzero())],
                              weight="capacity")
    val, (side, _) = nx.minimum_cut(g, "s", "t")
    deficit = int(dem.sum()-val)
    if not deficit:
        return dict(gap=0., stages=[], min_pending=0, single_cut=False)
    rows = [k for k in range(22) if k in side]
    hosts = x[rows].any(0)
    assert deficit == int(dem[rows].sum()-room[hosts].sum())
    work = np.bincount(SERVICE[rows], weights=frame[112:134][rows])
    bound = math.floor(deficit/u/work.max())
    return dict(gap=deficit/u, stages=rows, min_pending=bound,
                single_cut=bool((dem > x @ room).any()))


def measured():
    end = read_file(ROOT/"end.json")
    assert end["count"] == 388 and len(end["files"]) == 389
    def read(f):
        return read_file(ROOT/f, end["files"][f])
    manifest = read("manifest.json")
    assert manifest["sha"] == end["sha"]
    data, paired, repeat, calls = [], {}, 0, set()
    for label, a in sorted(manifest["actions"].items()):
        record = read(label+".json")
        calls.add(record["call"])
        seed, init, rev, mode, j = record["key"]
        assert record["sha"] == end["sha"] and label == "-".join(map(str, record["key"]))
        t = record["end"]
        if label+"-repeat.json" in end["files"]:
            rep = read(label+"-repeat.json")
            assert rep["end"] == t and rep["repeat"] and rep["key"] == record["key"]
            calls.add(rep["call"])
            repeat += 1
        frame = np.array(manifest["initial"][str(seed)]["frame"])
        x = np.unpackbits(np.frombuffer(bytes.fromhex(a["packed"]), np.uint8)).reshape(22, 32)
        r, risk, audit = t["report"], t["risk"], t["audit"]
        assert r["arrived"] == r["pending"]+r["completed"] == sum(audit["counts"])
        assert math.isclose(r["delay"]+r["age"], risk["area"], rel_tol=1e-8, abs_tol=1e-6)
        p = pressure(x, frame, audit["counts"], r["time"])
        assert p["min_pending"] <= r["pending"]
        y = occ = None
        if not risk["reason"]:
            assert r["time"] == 7200
            ident = [audit[k] for k in ("counts", "marks", "fingerprint")] + [t["arrivals"], t["frame"]]
            assert paired.setdefault(seed, ident) == ident
            y = (r["delay"]+r["age"])/r["arrived"]
            occ = np.array(t["occupancy"]).reshape(8, -1).sum(1)[::-1].tolist()
            assert math.isclose(900*sum(occ), risk["area"], rel_tol=1e-7, abs_tol=.001)
        data.append(dict(seed=seed, init=init, rev=rev, mode=mode, j=j, bits=a["bits"],
                         flags=structure(x), copies=int(x.sum()), per_row=x.sum(1).tolist(),
                         hash=sha256(x.tobytes()).hexdigest(), risk=risk["reason"], t=r["time"],
                         arrived=r["arrived"], pending=r["pending"], occupied=occ,
                         y=y, hit=y is not None and y < 1, pressure=p))
    assert len(data) == 384 and repeat == 4 and calls == set(range(1, 389)) and len(paired) == 4
    return data


def quantile(x):
    return np.quantile(x, [0, .25, .5, .75, 1]).tolist() if x else []


def summary(rows):
    hits = [v for v in rows if v["hit"]]
    full = [v for v in rows if v["y"] is not None]
    risk = [v for v in rows if v["risk"]]
    gap = [v for v in rows if v["pressure"]["gap"]]
    return dict(n=len(rows), thresholds=[sum(v["y"] < c for v in full) for c in (.5, 1, 2)],
                full=len(full), risk=len(risk), gap=len(gap), hit=len(hits),
                gap_hit=sum(v["hit"] for v in gap),
                gap_risk=sum(bool(v["risk"]) for v in gap),
                any_single_gap=sum(v["pressure"]["single_cut"] for v in gap),
                y=quantile([v["y"] for v in full]), hit_y=quantile([v["y"] for v in hits]),
                pending_full=quantile([v["pending"] for v in full]),
                pending_hit=quantile([v["pending"] for v in hits]),
                pending_nonhit=quantile([v["pending"] for v in full if not v["hit"]]),
                risk_time=quantile([v["t"] for v in risk]),
                full_over_100=sum(v["y"] > 100 for v in full),
                hit_over_1000_pending=sum(v["pending"] >= 1000 for v in hits),
                copies=quantile([v["copies"] for v in rows]))


def visits(rows):
    cells = defaultdict(list)
    for v in rows:
        cells[v["seed"], v["init"], v["rev"]].append(v)
    counts = {}
    for k, vs in sorted(cells.items()):
        assert sorted(v["j"] for v in vs) == list(range(6))
        s = sorted(vs, key=lambda v: v["j"])
        counts["-".join(map(str, k))] = "".join("+" if v["hit"] else "R" if v["risk"]
                                               else "." for v in s)
    # Exhaust all subsets within each condition, no cross-condition resampling.
    curve = []
    for b in range(1, 7):
        p = []
        for x in counts.values():
            h, r, z = x.count("+"), x.count("R"), x.count(".")
            d = math.comb(6, b)
            no_hit, no_risk = math.comb(6-h, b), math.comb(6-r, b)
            once = h * math.comb(6-h, b-1)
            p.append([(d-no_hit)/d, (d-no_hit-once)/d, (d-no_risk)/d,
                      (no_risk-math.comb(z, b))/d])
        curve.append(np.mean(p, axis=0).tolist())
    return dict(cells=counts, curve=curve,
                visits=[sum(x.count("+") == i for x in counts.values()) for i in range(7)],
                first=[sum("+" in x[:i] for x in counts.values()) for i in range(1, 7)],
                at_least_two=[sum(x[:i].count("+") >= 2 for x in counts.values()) for i in range(1, 7)],
                any_risk=sum("R" in x for x in counts.values()),
                mixed=sum("R" in x and "+" in x for x in counts.values()),
                multiple_hits_and_risk=sum("R" in x and x.count("+") >= 2 for x in counts.values()),
                distinct_hit_delays=sum(len({v["y"] for v in vs if v["hit"]}) >= 2 for vs in cells.values()))


def main():
    data = measured()
    groups, freq = {}, {}
    for method in METHODS:
        rows = [v for v in data if v["mode"] == method]
        assert len(rows) == 192
        groups[method] = summary(rows)
        freq[method] = visits(rows)
        for k in ("seed", "init", "rev"):
            for key in sorted({v[k] for v in rows}):
                z = [v for v in rows if v[k] == key]
                groups[f"{method}-{k}-{key}"] = summary(z)
        for k in rows[0]["flags"]:
            for val in (0, 1):
                groups[f"{method}-{k}-{val}"] = summary([v for v in rows if v["flags"][k] == val])
    paired = {}
    for n in [1, 2]:
        paired[n] = Counter("".join("Y" if freq[m]["cells"][k].count("+") >= n else "N"
                                    for m in METHODS) for k in freq["tree"]["cells"])
    assert sum(paired[1].values()) == 32
    print(json.dumps(dict(source=sha256((ROOT/"end.json").read_bytes()).hexdigest(),
                          sha=read_file(ROOT/"end.json")["sha"], nx=nx.__version__,
                          structures=old_groups(), prefix=first_half(), groups=groups, freq=freq, paired=paired,
                          rows=data), allow_nan=False, indent=2))


if __name__ == "__main__":
    main()
