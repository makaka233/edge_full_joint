"""Structural screening for two earlier shared-host swaps and one later move.

This module neither samples nor scores deployments. The caller checks the
source STOP, replays the eight ordered paths and compares target-row masks.
"""
from itertools import combinations

import numpy as np


def _resources(ram, disk, size):
    columns = []
    for raw in (ram, disk):
        values = np.asarray(raw)
        if (values.shape != (size,) or values.dtype.kind not in "iu"
                or np.any(values < 0) or np.any(values > np.iinfo(np.int32).max)):
            raise ValueError("expected nonnegative native resource units")
        columns.append(values.astype(np.int64))
    return np.column_stack(columns)


def enumerate_choices(pairs, pins, ram, disk) -> list[tuple[int, int, int, int, int, int]]:
    """Return sorted unique zero-based (au, bp, cu, dq, ru, v) coordinates.

    The first five entries index pairs in original sampling order. The last
    is a node number. pairs has shape (K, 2), rows (stage, node), without
    STOP, e.g. np.column_stack(divmod(tr.ids[:-1], w.s.n)). pins has shape
    (M, n). Each native resource vector contains M needs then n capacities.

    A swaps the hosts of au and bp. B swaps those of cu and dq. Both
    precede ru, which may be a first placement or an additional copy.
    au < cu fixes the A/B symmetry. The five stages and four nodes are
    distinct. Each swap matches RAM only. All eight complete placements
    must fit both RAM and disk in union with live references. No changed
    cell may be pinned, even if already in the actual deployment.
    """
    pins = np.asarray(pins)
    if (pins.ndim != 2 or min(pins.shape) == 0 or pins.dtype.kind not in "bui"
            or np.any((pins != 0) & (pins != 1))):
        raise ValueError("expected binary pins")
    m, n = pins.shape
    resources = _resources(ram, disk, m+n)
    need, cap = resources[:m], resources[m:]
    pairs = np.asarray(pairs)
    if (pairs.ndim != 2 or pairs.shape[1] != 2 or pairs.dtype.kind not in "iu"
            or np.any(pairs < 0) or np.any(pairs[:, 0] >= m) or np.any(pairs[:, 1] >= n)):
        raise ValueError("expected ordered (stage, node) pairs without STOP")
    rows, nodes = pairs.astype(np.intp, copy=False).T
    x = np.zeros((m, n), bool)
    x[rows, nodes] = True
    if x.sum() != len(rows) or not x.any(axis=1).all():
        raise ValueError("duplicate placement or missing stage")
    reserved = x | pins.astype(bool, copy=False)
    free = cap - reserved.T @ need
    if np.any(free < 0):
        raise ValueError("infeasible source deployment with pins")

    # Each pair is oriented away from its possible common host u. Both
    # receiving cells must still be unused in the *full* original suffix.
    by_ram = {}
    by_host = [[] for _ in range(n)]
    for i, (a, u) in enumerate(zip(rows, nodes)):
        if not pins[a, u]:
            by_ram.setdefault(need[a, 0], []).append(i)
            by_host[u].append(i)
    destinations = (~reserved & (need[:, 0, None] <= free[:, 0])
                    & (need[:, 1, None] <= free[:, 1]))
    choices = []
    for u, origin in enumerate(by_host):
        if len(origin) < 3:
            continue
        swaps = []
        for i in origin:
            a = rows[i]
            for j in by_ram[need[a, 0]]:
                b, p = rows[j], nodes[j]
                if reserved[a, p] or reserved[b, u]:
                    continue
                delta = need[b, 1] - need[a, 1]
                if delta <= free[u, 1] and -delta <= free[p, 1]:
                    swaps.append((i, j, delta))

        # Each outside host changes only once. At u, testing both single
        # deltas above and their sum below covers all four contexts with r
        # still present. Moving r away frees resources at u and consumes
        # them only at the untouched v. Other placements and pins persist.
        for (i, j, da), (k, l, db) in combinations(swaps, 2):
            p, q = nodes[j], nodes[l]
            if i == k or p == q or rows[j] == rows[l] or da+db > free[u, 1]:
                continue
            # i < k by the sampling order of origin. The crossed cells
            # exclude both outside stages from all placements at u.
            cut = max(i, j, k, l)
            for t in origin:
                if t <= cut:
                    continue
                for v in np.flatnonzero(destinations[rows[t]]):
                    if v != p and v != q:
                        choices.append((i, j, k, l, t, int(v)))
    return sorted(choices)
