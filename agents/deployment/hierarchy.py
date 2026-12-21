"""Exact hierarchical deployment sampler and differentiable joint log probability.

The grouped coverage recursion is from REBUILD115, the normalizer from
REBUILD117 and the five shared latent choices from REBUILD122. No test imports.
"""
from functools import lru_cache
from itertools import product
from math import log2

import numpy as np
import torch

WIDTHS = (32, 16, 8, 4, 2)
CAP = {(24, 256): 3, (26, 256): 6, (32, 384): 3, (24, 384): 4,
       (24, 424): 8, (24, 640): 4, (36, 640): 1, (40, 640): 3}
TYPES = [(2, 4), (16, 18), (20, 22), (22, 24), (8, 232), (8, 296), (8, 328)]
ROW = np.array([1,4,0,2,5,0,3,6,0,1,4,0,3,6,0,2,5,0,2,5,1,4])
NEED = np.array(TYPES)[ROW]
GROUPS = [tuple(np.flatnonzero(ROW == i).tolist()) for i in range(7)]
SHAPE = tuple(len(g)+1 for g in GROUPS)
VECTORS = np.indices(SHAPE).reshape(7, -1).T
USE = VECTORS @ np.array(TYPES)
LIMITS = {cap: (USE <= cap).all(1).reshape(SHAPE) for cap in CAP}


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


def draw(w, rng):
    cdf = np.cumsum(w)
    z = cdf[-1]
    assert z > 0 and np.isfinite(z)
    j = int(cdf.searchsorted(min(rng.random()*z, np.nextafter(z, 0)), side='right'))
    assert w.flat[j] > 0
    return j, log2(z/w.flat[j])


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


def tree_logp(x, u, plan):
    result = u.new_zeros(())
    for kids, fl, fr in plan.values():
        chosen = np.stack([x[:, part].any(1) for part in kids])
        active = chosen.any(0)
        if not active.any():
            continue
        groups = [tuple(i for i in g if active[i]) for g in GROUPS]
        ix = tuple(slice(len(g)+1) if g else 0 for g in groups)
        left = torch.as_tensor(fl[ix], dtype=u.dtype)
        z = torch.as_tensor(fr[ix], dtype=u.dtype)
        scores = torch.stack([u[:, part].mean(1) for part in kids])
        # Same grouped normalizer as the sampler. The sampled numerator is
        # already known from the union of final placements under each child.
        for g in groups:
            if not g:
                continue
            ind, ids, _ = patterns(len(g))
            w = (torch.as_tensor(ind, dtype=u.dtype) @ scores[:, g].reshape(-1)).exp()
            size = len(g)+1
            mat = u.new_zeros(size**2).index_add(0, torch.as_tensor(ids), w).reshape(size, size)
            z = torch.tensordot(z, mat, dims=([0], [1]))
        result = result + (scores*torch.as_tensor(chosen)).sum() - (left*z).sum().log()
    return result


@lru_cache(16)
def plans(caps):
    plan = tree_plan(list(range(32)), caps)
    return [{key: x for key, x in plan.items() if key[1] == w} for w in WIDTHS]


def split(active, layer, u, rng):
    mask = np.zeros_like(active)
    bits = 0.
    for kids, fl, fr in layer.values():
        rows = active[:, kids[0][0]]
        if not rows.any():
            continue
        groups = [tuple(k for k in g if rows[k]) for g in GROUPS]
        ix = tuple(slice(len(g)+1) if g else 0 for g in groups)
        scores = np.stack([u[:, part].mean(1) for part in kids])
        factors = [factor(g, scores) for g in groups if g]
        mats = [f[0] for f in factors]
        a, b = fl[ix], fr[ix]
        flat, part = draw(a*split_weights(mats, b), rng)
        bits += part
        lc = np.unravel_index(flat, a.shape)
        flat, part = draw(given_left(mats, lc, b), rng)
        bits += part
        rc = np.unravel_index(flat, b.shape)
        for g, terms, l, r in zip(filter(bool, groups), factors, lc, rc):
            mat, weights, lookup, states = terms
            ids = lookup[l*len(mat)+r]
            j, part = draw(weights[ids], rng)
            bits += part
            for cols, chosen in zip(kids, states[ids[j]].reshape(2, -1)):
                mask[np.ix_(g, cols)] = chosen[:, None]
    return mask, bits


def decision(net, ctx, caps, rng=None, action=None):
    if action is not None:
        if action.shape != (22, 32) or not np.isin(action, [0, 1]).all():
            raise ValueError("invalid action shape or entries")
        if not action.any(1).all() or (action.T @ NEED > caps).any():
            raise ValueError("infeasible action")
    elif rng is None:
        raise ValueError("provide an action or generator")
    encoded = net.encode(ctx)
    active = np.ones((22, 32), bool)
    logps, components, errors = [], [], []
    for width, layer in zip(WIDTHS, plans(caps)):
        u, gate = net(encoded, torch.from_numpy(active), width)
        if action is None:
            m, _ = draw(gate.softmax(0).detach().numpy(), rng)
            active, bits = split(active, layer, u[m].detach().numpy(), rng)
            components.append(m)
        else:
            active = action.reshape(22, -1, width//2).any(2).repeat(width//2, 1)
        assert active.any(1).all()
        lp = torch.stack([tree_logp(active, scores, layer) for scores in u])
        if action is None:
            errors.append(abs(lp[m].item()+bits*np.log(2)))
            if errors[-1] >= 1e-8:
                raise ArithmeticError("sample/normalizer mismatch")
        logps.append(torch.logsumexp(gate.log_softmax(0)+lp, 0))
    x = np.ascontiguousarray(active, np.uint8)
    if not x.any(1).all() or (x.T @ NEED > caps).any():
        raise RuntimeError("invalid sampled layout")
    total = torch.stack(logps).sum()
    if not torch.isfinite(total) or total > 1e-9:
        raise ArithmeticError("invalid joint probability")
    return x, total, dict(mix=components, error=max(errors, default=0.),
                          layers=[float(t.detach()) for t in logps])
