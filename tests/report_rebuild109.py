"""REBUILD109 offline capacity proofs. No simulator, policy or timing data."""
from collections import Counter
from pathlib import Path
import hashlib
import json
import shutil
import subprocess

import numpy as np
import scipy
from scipy.optimize import Bounds, LinearConstraint, milp

import report_rebuild107 as prior

I = [0, 3, 6, 9, 12, 15, 18, 20]
V = [k+1 for k in I]
P = sorted(set(range(22))-set(I+V))
CHAINS = [[k, k+1] if k in (0, 20) else [k-1, k, k+1] for k in I]
M = [16, 18, 20, 16, 20, 18, 18, 16]
SMALL = [0, 3, 7]


def catalog(m, detail=256):
    d = [(2, 4)]*22
    for k, x in zip(I, m, strict=True):
        assert x*detail % 16 == 0
        d[k], d[k+1] = (x+2, x+4), (8, x*detail//16+8)
    return d


def cases(base):
    yield "current", base
    for original, target in ((22, 20), (18, 16)):
        yield f"I{original}to{target}", [(target if r == original else r, s) for r, s in base]
    for disk in (256, 237, 236, 233, 232):
        d = base.copy()
        for j in SMALL:
            d[V[j]] = (8, disk)
        yield f"V{disk}", d
    yield "detail224", catalog(M, 224)
    for new in (15, 14):
        yield f"m16to{new}", catalog([new if x == 16 else x for x in M])
    yield "allMinus2", catalog([x-2 for x in M])


def match_chains(eligible, d, caps):
    # Every chain needs >=24 GiB RAM. Even two smallest chains exceed 40.
    assert 2*min(prior.used(c, d)[0] for c in CHAINS) > max(r for r, _ in caps)
    matching = {}

    def augment(j, seen):
        for node in eligible[j]:
            if node not in seen:
                seen.add(node)
                if node not in matching or augment(matching[node], seen):
                    matching[node] = j
                    return True
        return False

    for j in range(8):
        augment(j, set())
    # Independent upper bound and explicit completion of unmatched rows.
    assert len(matching) == min(8, len(set().union(*eligible)))
    cols = [set(CHAINS[matching[i]]) if i in matching else set() for i in range(32)]
    for k in sorted(set(range(22))-set.union(*cols)):
        next(c for c, b in zip(cols, caps) if prior.fits(prior.used(c | {k}, d), b)).add(k)
    prior.valid(cols, d, caps)
    return len(matching), [sorted(c) for c in cols]


def maxima(d, caps):
    # Enumerate legal subsets by stage identity. Aggregate only equal demands.
    groups = list(dict.fromkeys(caps))
    kinds = sorted(set(d))
    labels = [[i for i, t in enumerate(d) if t == z] for z in kinds]
    sizes = np.array(list(map(len, labels)))
    types = [kinds.index(t) for t in d]
    assert not set(types[k] for k in P) & set(types[k] for k in I+V)
    rows, maxima, weights = [], [], []
    for j, b in enumerate(groups):
        subsets = list(prior.subsets(d, b))
        maxima.append([max(len(set(c).intersection(ids)) for c in subsets) for ids in (I, V, I+V)])
        patterns = sorted({tuple(sorted(types[k] for k in c)) for c in subsets})
        for p in patterns:
            rows.append([p.count(i) for i in range(len(kinds))]+[int(k == j) for k in range(7)])
            weights.append(sum(kinds[t] != (2, 4) for t in p))
    n = np.array([caps.count(b) for b in groups])
    upper = (n @ np.array(maxima)).tolist()
    assert max(weights) == max(m[-1] for m in maxima)
    matrix = np.array(rows).T

    def witness(copies=None):
        # Prove attainability of a separately computed bound with a feasible point.
        lo = np.r_[sizes if copies is None else copies*sizes, n]
        hi = np.r_[32*sizes, n] if copies is None else lo
        system = [LinearConstraint(matrix, lo, hi)]
        if copies is None:
            system.append(LinearConstraint(weights, upper[-1], upper[-1]))
        res = milp(np.zeros(len(rows)), integrality=1, bounds=Bounds(0, np.inf),
                   constraints=system, options={"time_limit": 10})
        assert res.success, res.message
        numbers = np.rint(res.x).astype(int)
        assert min(numbers) >= 0 and (lo <= matrix @ numbers).all() and (matrix @ numbers <= hi).all()
        counters, cols = Counter(), []
        for row, count in zip(rows, numbers, strict=True):
            for _ in range(count):
                col = set()
                for t, ids in enumerate(labels):
                    assert row[t] <= len(ids)
                    for _ in range(row[t]):
                        col.add(ids[counters[t] % len(ids)])
                        counters[t] += 1
                assert len(col) == sum(row[:len(kinds)])
                cols.append(col)
        prior.valid(cols, d, caps)
        actual = [sum(k in c for c in cols) for k in range(22)]
        if copies is None:
            assert sum(actual[k] for k in I+V) == upper[-1]
        else:
            assert actual == [copies]*22
        return [sorted(c) for c in cols]

    equal = upper[-1]//16
    return dict(local=maxima, bounds=upper, equal=equal, equal_proof=witness(equal),
                maximum_proof=witness())


def inputs(base, caps, digests):
    data = {}
    for r in (94, 103):
        path = Path(f"runs/results/REBUILD{r}/r1/manifest.json")
        raw = path.read_bytes()
        digests[path.as_posix()] = hashlib.sha256(raw).hexdigest()
        if r == 103:
            assert digests[path.as_posix()] == "19cfe578cef96dc6f3f6b535519331024ffa7e5ee14da2c991d3d89c22438a84"
        m = json.loads(raw)
        assert list(map(tuple, m["quota_cost"])) == base
        for seed, item in m["design"].items():
            q = np.array(item["base"])
            b = np.array(item["start"]["frame"][32:96]).reshape(2, 32).T
            assert Counter(map(tuple, b)) == Counter(caps) and seed not in data
            assert q.shape == (22, 32) and np.isin(q, [0, 1]).all() and q.sum() == 91
            assert [int(q[g].sum()) for g in (P, I, V)] == [54, 16, 21]
            data[seed] = (q, b.astype(int))
    assert len(data) == 12
    return data


def simultaneous(q, rem, d, ok):
    # Only add to previously unoccupied entries. The existing matrix covers
    # every stage, so choices on different nodes are independent here.
    by_node = []
    for node in range(32):
        ids = [k for k in I+V if not q[k, node]]
        subsets = [set(ids[t] for t in z)
                   for z in prior.subsets([d[k] for k in ids], rem[node])]
        assert set.union(*subsets) == {k for k in I+V if ok[k, node]}
        by_node.append([max(len(c.intersection(g)) for c in subsets) for g in (I, V, I+V)])
    a = np.array(by_node)
    return dict(hosts=(a > 0).sum(axis=0).tolist(), extra=a.sum(axis=0).tolist(),
                by_node=by_node)


def additions(d, data, baseline):
    out = {}
    for seed, (q, b) in data.items():
        rem = b-q.T @ np.array(d)
        assert rem.min() >= 0 and q.sum(axis=1).min() >= 1
        # 0=feasible, 1=RAM only, 2=SSD only, 3=both.
        flags = (np.array(d)[:, None, :] > rem[None, :, :]) @ [1, 2]
        ok = (flags == 0) & (q == 0)
        if seed in baseline:
            assert not (baseline[seed] & ~ok).any()
        else:
            baseline[seed] = ok
        counts = {}
        for name, ids in zip("PIV", (P, I, V)):
            counts[name] = np.bincount(flags[ids][q[ids] == 0], minlength=4).tolist()
            assert sum(counts[name]) == 32*len(ids)-q[ids].sum()
        out[seed] = dict(blocks=counts, per_row=ok.sum(axis=1).tolist(),
                         simultaneous=simultaneous(q, rem, d, ok),
                         no_destination=[int((ok[g].sum(axis=1) == 0).sum()) for g in (I, V)])
    return out


def main():
    assert __debug__
    base, caps, digests = prior.catalog()
    assert base == catalog(M)
    data = inputs(base, caps, digests)
    git = shutil.which("git") or r"C:\tool\Git\Git\cmd\git.exe"
    result = dict(analysis_sha=subprocess.check_output([git, "rev-parse", "HEAD"], text=True).strip(),
                  inputs=digests, numpy=np.__version__, scipy=scipy.__version__, caps=caps, cases={})
    baseline = {}
    for name, d in cases(base):
        assert np.all(np.array(d) <= np.array(base))

        def hosts(c):
            return [j for j, b in enumerate(caps) if prior.fits(prior.used(c, d), b)]

        eligible = [hosts(c) for c in CHAINS]
        count, proof = match_chains(eligible, d, caps)
        add = additions(d, data, baseline)
        totals = {key: np.sum([v["blocks"][key] for v in add.values()], axis=0).tolist() for key in "PIV"}
        result["cases"][name] = dict(
            demand=d, one_copy=np.sum(d, axis=0).tolist(), single=[len(hosts([k])) for k in range(22)],
            pairs=[len(hosts([k, k+1])) for k in I], chains=list(map(len, eligible)),
            together=count, together_proof=proof, **maxima(d, caps),
            additions=add, totals=totals)
    print(json.dumps(result, sort_keys=True, allow_nan=False))


if __name__ == "__main__":
    main()
