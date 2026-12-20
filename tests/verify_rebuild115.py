"""REBUILD115. Full initial actions only. No simulator construction or policy update."""
from functools import lru_cache
from hashlib import sha256
from itertools import product
from math import comb, prod, log2
from pathlib import Path
import json
import os
import shutil
import subprocess
import sys
from threading import Timer
from time import perf_counter

import numpy as np
import torch
from torch import nn
from training.environment import CURRENT_ENGINE, load_library, read_catalog

OUT = Path("runs/results/REBUILD115")
CAP = {(24, 256): 3, (26, 256): 6, (32, 384): 3, (24, 384): 4,
       (24, 424): 8, (24, 640): 4, (36, 640): 1, (40, 640): 3}
TYPES = [(2, 4), (16, 18), (20, 22), (22, 24), (8, 232), (8, 296), (8, 328)]
ROW = np.array([1,4,0,2,5,0,3,6,0,1,4,0,3,6,0,2,5,0,2,5,1,4])
NEED = np.array(TYPES)[ROW]
GROUPS = [tuple(np.flatnonzero(ROW == i).tolist()) for i in range(7)]
SHAPE = tuple(len(g)+1 for g in GROUPS)
STRIDE = np.array([prod(SHAPE[i+1:]) for i in range(7)])
BITS = 1 << np.arange(22)
ALL = (1 << 22)-1
VECTORS = np.indices(SHAPE).reshape(7, -1).T
USE = VECTORS @ np.array(TYPES)
LIMITS = {cap: (USE <= cap).all(1).reshape(SHAPE) for cap in CAP}


def exact_reference():
    # Number of subsets available when given counts of distinct allowed rows.
    f = np.stack(list(LIMITS.values())).astype(np.int64)
    for axis, d in enumerate(SHAPE, 1):
        mat = np.array([[comb(n, k) for k in range(d)] for n in range(d)])
        f = np.moveaxis(np.tensordot(mat, f, axes=(1, axis)), 0, axis)
    values = f.reshape(len(CAP), -1).T.tolist()
    sizes = list(CAP.values())
    unconstrained = prod(n**m for n, m in zip(values[-1], sizes))
    assert sum(n*m for n, m in zip(values[-1], sizes)) == 80242
    # Pack the 33 nonnegative coefficients into a single Python integer.
    base = 1 << 384
    assert unconstrained < base
    counts = VECTORS.tolist()
    width = [n-1 for n in SHAPE]
    weights = [(-1)**(22-sum(a))*prod(comb(n, b) for n, b in zip(width, a))
               for a in counts]
    total = sum(w*prod(u**m for u, m in zip(v, sizes)) for v, w in zip(values, weights))
    assert 0 < total < unconstrained
    pmfs = []
    for i, stride in enumerate(STRIDE.tolist()):
        packed = 0
        for j, a in enumerate(counts):
            if a[i]:
                w = weights[j]*a[i]//width[i]
                packed += w * prod((v + (u-v)*base)**m for u, v, m in
                                   zip(values[j], values[j-stride], sizes))
        freq = [(packed >> (384*k)) % base for k in range(33)]
        assert sum(freq[1:]) == total and 0 <= packed < base**33
        pmfs.append([0.] + [x/total for x in freq[1:]])
    return dict(total=str(total), bits=log2(total), fraction=total/unconstrained,
                sets=values[-1], pmfs=pmfs)


def options(cap):
    masks = []
    def visit(k, r, s, mask):
        masks.append(mask)
        for j in range(k, 22):
            a, b = NEED[j]
            if a <= r and b <= s:
                visit(j+1, r-a, s-b, mask | (1 << j))
    visit(0, *cap, 0)
    masks = np.array(masks)
    return masks, ((masks[:, None] & BITS) != 0).astype(float)


def add_leaf(prev, cap):
    # Feasibility for exact coverage of given distinct rows, one copy suffices.
    if prev.flat[-1]:
        return prev
    result = np.zeros(SHAPE, bool)
    for count in np.argwhere(LIMITS[cap]):
        dest = tuple(slice(x, None) for x in count)
        src = tuple(slice(0, d-x) for d, x in zip(SHAPE, count))
        result[dest] |= prev[src]
    return result


def feasible(caps):
    if len(caps) == 1:
        return LIMITS[caps[0]]
    f = LIMITS[caps[0]]
    for c in caps[1:]:
        f = add_leaf(f, c)
    return f


def codes():
    out = np.zeros(1 << 22, dtype=np.int32)
    for n, stride in zip(BITS, STRIDE[ROW]):
        out[n:2*n] = out[:n]+stride
    assert out[-1] == prod(SHAPE)-1
    return out


def draw(w, rng):
    cdf = np.cumsum(w)
    z = cdf[-1]
    assert z > 0 and np.isfinite(z)
    j = int(cdf.searchsorted(min(rng.random()*z, np.nextafter(z, 0)), side='right'))
    assert w.flat[j] > 0
    return j, log2(z/w.flat[j])


def column_weights(w, masks, left, future, code):
    if future[-1]:
        return w
    return w * future[code[left & ~masks]]


def column_plan(order, caps, opts):
    f = np.zeros(SHAPE, bool)
    f.flat[0] = True
    plan = []
    for n in reversed(order):
        plan.append((n, *opts[caps[n]], f.ravel()))
        f = add_leaf(f, caps[n])
    assert f.flat[-1] and plan[15][-1][-1]
    return plan[::-1]


def column_sampler(plan, scores, code):
    data = []
    for n, masks, positions, future in plan:
        logits = (positions*scores[:, n]).sum(1)
        w = np.exp(logits-logits.max())
        data.append((n, masks, positions, future, w))

    def sample(rng):
        left, bits, x = ALL, 0., np.zeros((22, 32), np.int8)
        for n, masks, positions, future, w in data:
            weights = column_weights(w, masks, left, future, code)
            j, part = draw(weights, rng)
            x[:, n] = positions[j]
            bits += part
            left &= ~int(masks[j])
        assert not left
        return x, bits
    return sample


@lru_cache(None)
def patterns(n):
    ternary = np.array(list(product((1, 2, 3), repeat=n)))
    l, r = ternary & 1, ternary >> 1
    idx = (l.sum(1)*(n+1)+r.sum(1)).astype(int)
    lookup = [np.flatnonzero(idx == j) for j in range((n+1)**2)]
    return np.column_stack((l, r)), idx, lookup


def factor(g, scores):
    n = len(g)
    inds, ids, lookup = patterns(n)
    z = inds @ scores[:, g].ravel()
    w = np.exp(z-z.max())
    mat = np.bincount(ids, weights=w, minlength=(n+1)**2).reshape(n+1, n+1)
    return mat, w, lookup, inds


def split_weights(mats, right):
    a = right.astype(float)
    for mat in mats:
        a = np.tensordot(a, mat, axes=(0, 1))
    return a


def given_left(mats, left, right_ok):
    a = right_ok.astype(float)
    for i, (m, k) in enumerate(zip(mats, left)):
        a *= m[k].reshape((1,)*i+(-1,)+(1,)*(len(mats)-i-1))
    return a


def check_small(code):
    # Two actual 24/256 hosts. Check every possible grouped split against
    # direct enumeration, including two distinct rows with identical demand.
    cap = (24, 256)
    groups = [(2, 5), (0,), (1,)]
    score = np.linspace(-.8, .9, 44).reshape(2, 22)
    idx = tuple(slice(n+1) for n in (2, 1, 0, 0, 1, 0, 0))
    ok = LIMITS[cap][idx].reshape(3, 2, 2)
    factors = [factor(g, score) for g in groups]
    mats = [f[0] for f in factors]
    lmass = ok*split_weights(mats, ok)
    rows = [k for g in groups for k in g]
    probs, weights = [], []
    for t in product((1, 2, 3), repeat=4):
        x = np.array([[k & 1, k >> 1] for k in t])
        if (x.T @ NEED[rows] > cap).any():
            continue
        l, r = np.array([x[:2].sum(0), x[2], x[3]]).T
        rmass = given_left(mats, l, ok)
        p = lmass[tuple(l)]/lmass.sum()*rmass[tuple(r)]/rmass.sum()
        for i, tt in enumerate([t[:2], t[2:3], t[3:]]):
            mat, w, lookup, inds = factors[i]
            j = sum((b-1)*3**v for v, b in enumerate(reversed(tt)))
            assert j in lookup[l[i]*len(mat)+r[i]]
            p *= w[j]/mat[l[i], r[i]]
        probs.append(p)
        weights.append(np.exp((x.T*score[:, rows]).sum()))
    np.testing.assert_allclose(probs, weights/np.sum(weights), rtol=1e-12)
    masks = np.array([sum(1 << k for k, b in zip(rows, t) if b)
                      for t in product(range(2), repeat=4)])
    sub = (masks[:, None] & BITS) != 0
    present = (sub @ NEED <= cap).all(1)
    masks, sub = masks[present], sub[present]
    future = LIMITS[cap].ravel()
    left = sum(1 << k for k in rows)
    cnt = 0
    for pending, limits, last in [(left, future, False)] + [
            (left & ~int(m), np.arange(prod(SHAPE)) == 0, True) for m in masks]:
        w = np.exp(sub @ score[int(last)])
        a = column_weights(w, masks, pending, limits, code)
        remaining = ((pending & ~masks)[:, None] & BITS) != 0
        expected = w*((remaining @ NEED <= (0 if last else cap)).all(1))
        if expected.sum():
            np.testing.assert_allclose(a/a.sum(), expected/expected.sum(), rtol=1e-12)
            cnt += 1
        else:
            assert not a.any()
    assert cnt > 1
    return [len(probs), cnt]



def tree_plan(order, caps):
    plan = {}
    for width in (32, 16, 8, 4, 2):
        for i in range(0, 32, width):
            kids = [order[j:j+width//2] for j in (i, i+width//2)]
            f = [feasible([caps[n] for n in part]) for part in kids]
            if width == 32:
                assert all(a.flat[-1] for a in f)
            plan[i, width] = (kids, *f)
    return plan


def tree_sampler(order, plan, scores):
    data = {}
    for key, (kids, l, r) in plan.items():
        u = np.array([scores[:, part].mean(1) for part in kids])
        data[key] = (l, r, u)

    @lru_cache(4096)
    def cached(i, width, group):
        return factor(group, data[i, width][2])

    def sample(rng):
        x = np.zeros((22, 32), np.int8)

        def descend(i, width, groups):
            if not any(groups):
                return 0.
            if width == 1:
                for g in groups:
                    for k in g:
                        x[k, order[i]] = 1
                return 0.
            left_ok, right_ok, u = data[i, width]
            ix = tuple(slice(len(g)+1) if g else 0 for g in groups)
            a, b = left_ok[ix], right_ok[ix]
            factors = [cached(i, width, g) for g in groups if g]
            mats = [f[0] for f in factors]
            flat, bits = draw(a*split_weights(mats, b), rng)
            lc = np.unravel_index(flat, a.shape)
            flat, more = draw(given_left(mats, lc, b), rng)
            rc = np.unravel_index(flat, b.shape)
            bits += more
            active = iter(zip(factors, lc, rc))
            left, right = [], []
            for g in groups:
                if not g:
                    left.append(())
                    right.append(())
                    continue
                (mat, w, lookup, inds), nl, nr = next(active)
                ids = lookup[nl*len(mat)+nr]
                if len(ids) == 1:
                    chosen = ids[0]
                else:
                    j, part = draw(w[ids], rng)
                    bits += part
                    chosen = ids[j]
                part = inds[chosen]
                left.append(tuple(k for k, v in zip(g, part[:len(g)]) if v))
                right.append(tuple(k for k, v in zip(g, part[len(g):]) if v))
            half = width//2
            return bits + descend(i, half, left) + descend(i+half, half, right)
        bits = descend(0, 32, GROUPS)
        return x, bits
    return sample


class Sites(nn.Module):
    def __init__(self):
        super().__init__()
        self.site = nn.Sequential(nn.Linear(86, 16), nn.Tanh())
        self.readout = nn.Linear(32, 1)

    def forward(self, obs):
        x = self.site(obs)
        global_x = x.mean((0, 1)).expand_as(x)
        return self.readout(torch.cat([x, global_x], -1)).squeeze(-1)


def observation(cat, caps):
    # Missing history: 24 times (arrivals, occupancy, validity) all zero.
    a = np.zeros((22, 32, 86))
    a[:, :, 72:78] = cat.stages[:, None, [1, 2, 3, 4, 6, 7]]/[2, 3, 1, 100, 24, 384]
    a[:, :, 78] = cat.nodes[:, 0]/30
    a[:, :, 79:81] = np.array(caps)/[40, 640]
    # Remaining work, old deployment, old validity, undecided, second work field.
    a[:, :, 84] = 1
    assert np.isfinite(a).all()
    return torch.from_numpy(a)


@torch.no_grad()
def main():
    start = perf_counter()
    assert __debug__ and sys.argv[1:] == ["rebuild115"]
    torch.set_num_threads(1)
    torch.set_default_dtype(torch.float64)
    git = shutil.which("git") or r"C:\tool\Git\Git\cmd\git.exe"
    sha = subprocess.check_output([git, "rev-parse", "HEAD"], text=True).strip()
    digest = sha256(Path(CURRENT_ENGINE).read_bytes()).hexdigest()
    assert digest == "3b6c3633dd11c191914e28bfaea718643b6d1845c8042b4791f82059b57e072d"
    cat = read_catalog(load_library())
    np.testing.assert_array_equal(cat.stages[:, 6:], NEED)
    opts = {c: options(c) for c in CAP}
    code = codes()
    small = check_small(code)
    print("small cases passed", small, flush=True)
    ref = exact_reference()
    assert ref["sets"] == [len(v[0]) for v in opts.values()]
    print("reference passed", ref["bits"], flush=True)
    seeds = [11501, 11502, 11503, 11504]
    nets = []
    for seed in seeds:
        torch.manual_seed(seed)
        nets.append(Sites().eval())
    samples, calls = 0, 0
    config = dict(sha=sha, engine=digest, torch=torch.__version__, numpy=np.__version__,
                  seeds=seeds, types=TYPES, groups=GROUPS, reference=ref, small=small)
    slots = [c for c, m in CAP.items() for _ in range(m)]
    for layout in (115401, 115402):
        caps = [slots[j] for j in np.random.default_rng(layout).permutation(32)]
        obs = observation(cat, caps)
        scores = {0: np.zeros((22, 32))}
        for seed, net in zip(seeds, nets):
            calls += 1
            assert calls <= 8
            scores[seed] = net(obs).numpy()
            assert np.isfinite(scores[seed]).all()
        for rev in [0, 1]:
            order = list(range(32))[::1-2*rev]
            cp = column_plan(order, caps, opts)
            tp = tree_plan(order, caps)
            for m, name in enumerate(("tree", "column")):
                for seed, u in scores.items():
                    sampler = tree_sampler(order, tp, u) if m == 0 else column_sampler(cp, u, code)
                    rng = np.random.default_rng([layout, rev, m, seed])
                    paths, info = [], []
                    for _ in range(128):
                        samples += 1
                        assert samples <= 5120
                        x, b = sampler(rng)
                        assert x.shape == (22, 32) and ((x == 0) | (x == 1)).all()
                        assert x.any(1).all() and (x.T @ NEED <= caps).all()
                        assert np.isfinite(b) and b > 0
                        if samples == 1:
                            print("first layout passed", int(x.sum()), flush=True)
                        paths.append(x)
                        info.append(b)
                    tag = f"r1-{layout}-{rev}-{name}-{seed}.npz"
                    with (OUT/tag).open("xb") as f:
                        np.savez(f, sha=sha, x=paths, bits=info, caps=caps, scores=u)
            print("completed", layout, rev, samples, round(perf_counter()-start, 2), flush=True)
    assert samples == 5120 and calls == 8
    config.update(samples=samples, forwards=calls, elapsed=perf_counter()-start,
                  files={p.name: sha256(p.read_bytes()).hexdigest() for p in OUT.glob("r1-*.npz")})
    assert len(config["files"]) == 40
    with (OUT/"r1-audit.json").open("x", encoding="utf8") as f:
        json.dump(config, f, indent=2, allow_nan=False)


if __name__ == "__main__":
    if not __debug__:
        raise ValueError("requires assertions")
    watchdog = Timer(1190, lambda: os._exit(124))
    watchdog.daemon = True
    watchdog.start()
    try:
        main()
    finally:
        watchdog.cancel()
