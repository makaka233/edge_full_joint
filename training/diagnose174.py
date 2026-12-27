"""Blind, paired physical interventions for REBUILD174 evaluation only.

No costs, model scores, actor probabilities or future demand are used to pick
a matrix. Generate the family before simulation. Run every distinct matrix
from the same physical boundary with identical external random streams.
"""
from itertools import combinations
from math import fsum, isfinite

import numpy as np


def _exchange_groups(x, resources, rng):
    # A 2x2 switch is possible exactly when the two equal-cost stages each
    # have a replica on some node where the other has none.
    groups = []
    for a, b in combinations(range(len(x)), 2):
        if not np.array_equal(resources[a], resources[b]):
            continue
        left = np.flatnonzero((x[a] == 1) & (x[b] == 0)).tolist()
        right = np.flatnonzero((x[b] == 1) & (x[a] == 0)).tolist()
        if left and right:
            options = [(i, j) for i in left for j in right]
            rng.shuffle(options)
            groups.append((a, b, options))
    rng.shuffle(groups)
    return groups


def _cube(groups):
    """Find three switches on pairwise disjoint stages AND nodes, if any."""
    for trio in combinations(groups, 3):
        if len({s for a, b, _ in trio for s in (a, b)}) != 6:
            continue
        if len({j for _, _, options in trio for pair in options for j in pair}) < 6:
            continue
        # Explore all node combinations, since a greedy choice can block a
        # valid triple even when the six stages are distinct.
        (a, b, ab), (c, d, cd), (e, f, ef) = trio
        for i, j in ab:
            for k, l in cd:
                if k in (i, j) or l in (i, j):
                    continue
                for m, n in ef:
                    if m not in (i, j, k, l) and n not in (i, j, k, l):
                        return ((a, b, i, j), (c, d, k, l), (e, f, m, n))
    return ()


def _switch(x, action):
    a, b, i, j = action
    x[a, i], x[a, j] = 0, 1
    x[b, i], x[b, j] = 1, 0


def interventions(obs, x, seed):
    """Return feasible, predetermined evaluation matrices and omit unavailable arms.

    The add/remove arms change a single element. The move arm keeps all
    stage counts fixed. The swap and cube additionally keep every node's
    count by resource class fixed. cube000 equals base and cube100 equals
    swap whenever a cube exists. Callers can reuse identical simulations.
    """
    caps = np.asarray(obs["nodes"], dtype=np.float64)[:, 1:3]
    costs = np.asarray(obs["stages"], dtype=np.float64)[:, 6:8]
    x = np.asarray(x)
    if (caps.shape[1] != 2 or costs.shape[1] != 2 or
            not np.isfinite(caps).all() or not np.isfinite(costs).all() or
            (caps < 0).any() or (costs < 0).any()):
        raise ValueError("invalid physical resources")
    if x.shape != (len(costs), len(caps)) or not np.isin(x, [0, 1]).all():
        raise ValueError("expected a binary stage-by-node placement")
    x = np.array(x, dtype=np.uint8, order="C", copy=True)
    slack = caps - x.T @ costs
    if np.any(slack < 0) or np.any(x.sum(1) == 0):
        raise ValueError("the base placement must be physically feasible")
    rng = np.random.default_rng(seed)
    out = {"base": x}
    add = np.argwhere((x == 0) & np.all(slack >= costs[:, None, :], axis=2))
    remove = np.argwhere((x == 1) & (x.sum(1, keepdims=True) > 1))
    if len(add):
        s, j = add[rng.integers(len(add))]
        out["add"] = x.copy()
        out["add"][s, j] = 1
        # Use the same destination; randomize the old replica to withdraw.
        i = rng.choice(np.flatnonzero(x[s]))
        out["move"] = out["add"].copy()
        out["move"][s, i] = 0
    if len(remove):
        s, j = remove[rng.integers(len(remove))]
        out["remove"] = x.copy()
        out["remove"][s, j] = 0
    groups = _exchange_groups(x, costs, rng)
    switches = _cube(groups)
    if switches:
        for i in range(8):
            code = format(i, "03b")
            y = x.copy()
            for bit, action in zip(code, switches):
                if bit == "1":
                    _switch(y, action)
            out["cube" + code] = y
        out["swap"] = out["cube100"].copy()
    elif groups:
        a, b, options = groups[0]
        out["swap"] = x.copy()
        _switch(out["swap"], (a, b, *options[0]))
    return out


def contrast(costs):
    """Signed third-order finite difference of eight matched scalar costs."""
    terms = []
    for i in range(8):
        code = format(i, "03b")
        c = float(costs["cube" + code])
        if not isfinite(c):
            raise ValueError("nonfinite cube cost")
        terms.append(c if code.count("1") % 2 else -c)
    return fsum(terms)
