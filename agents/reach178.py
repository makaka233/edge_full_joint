"""Coverage test for a monotone sequence of stage/node additions.

Only distinct empty sites may be selected. A missing stage needs exactly one
copy in a feasibility witness: deleting any further copies cannot increase
resource use. Already represented stages put no extra constraints on that
witness. This makes the residual problem depend only on two multisets:
missing stage sizes and remaining node capacities.
"""

from functools import lru_cache

import numpy as np


def _integral(stages, nodes):
    # Avoid tolerance decisions near a capacity boundary, including tests with
    # fractional capacities. An IEEE binary float has a power-of-two denominator.
    sizes = np.array(stages, dtype=np.float64, copy=True)
    caps = np.array(nodes, dtype=np.float64, copy=True)
    for a in (sizes, caps):
        if a.ndim != 2 or not len(a) or a.shape[1] < 2:
            raise ValueError("expected stage and node tables with two resource columns")
    both = np.vstack((sizes[:, -2:], caps[:, -2:]))
    if not np.isfinite(both).all() or (both < 0).any():
        raise ValueError("invalid RAM or SSD")
    cols = []
    for col in both.T:
        pairs = [float(v).as_integer_ratio() for v in col]
        unit = max(b for _, b in pairs)
        cols.append([a*(unit//b) for a, b in pairs])
    kind = np.int64 if max(map(sum, cols)) <= np.iinfo(np.int64).max else object
    pairs = np.asarray(cols, dtype=kind).T.copy()
    return pairs[:len(sizes)], pairs[len(sizes):]


def _minus(cap, cost):
    return cap[0]-cost[0], cap[1]-cost[1]


@lru_cache(maxsize=16384)
def _pack(missing, bins):
    """Exact two-resource placement. Both arguments are sorted Python tuples."""
    if not missing:
        return True
    if any(sum(row[d] for row in missing) > sum(pair[d] for pair in bins)
           for d in range(2)):
        return False
    # Fewest admissible nodes first. Equal residual bins need only one branch.
    unique = set(missing)
    best = len(bins)+1
    for a,b in sorted(unique, reverse=True):
        ids = [j for j,(r,s) in enumerate(bins) if a <= r and b <= s]
        if not ids:
            return False
        if len(ids) < best:
            best, stage, choices = len(ids), (a,b), ids
    if best >= len(missing):
        return True  # each stage can use its own distinct node
    pos = missing.index(stage)
    rest = missing[:pos] + missing[pos+1:]
    last = None
    for j in choices:
        if bins[j] == last:
            continue
        last = bins[j]
        residual = _minus(last,stage)
        others = bins[:j] + bins[j+1:]
        if _pack(rest, tuple(sorted(others+(residual,)))):
            return True
    return False


class Reach:
    """Exact mask for the next site in a binary partial deployment.

    The separate STOP decision is available once all rows are represented.
    All placement probabilities and the order of additions belong to the actor.
    """

    def __init__(self, stages, nodes):
        self.sizes, self.caps = _integral(stages, nodes)
        self._rows = tuple(map(tuple, self.sizes.tolist()))
        self._rank = np.arange(1, len(self.sizes)+1)
        self.shape = (len(self.sizes), len(self.caps))

    def allowed(self, x):
        x = np.asarray(x)
        if x.shape != self.shape or (x.dtype != bool and ((x != 0) & (x != 1)).any()):
            raise ValueError("expected a binary placement of the declared shape")
        selected = x.astype(bool, copy=False)
        left = self.caps - selected.T @ self.sizes
        if (left < 0).any():
            raise ValueError("partial placement exceeds capacity")
        fit = ((self.sizes[:, 0, None] <= left[:, 0]) &
               (self.sizes[:, 1, None] <= left[:, 1]))
        valid = fit & ~selected
        missing = ~selected.any(1)
        if not missing.any():
            return valid
        # A certificate with distinct nodes is sufficient for feasibility.
        # If the r-th most restricted missing stage has >= r+1 choices, any
        # one node may disappear and a fresh node is still available at r.
        needs = fit[missing]
        count = needs.sum(1)
        order = count.argsort()
        margin = count[order] - self._rank[:len(order)]
        if margin.min() > 0:
            return valid
        if count.min() == 0:
            return np.zeros_like(valid)
        if margin.min() == 0:
            # Removing a node outside every tight row leaves a certificate.
            critical = needs[order[margin==0]].any(0)
        else:
            critical = np.ones(len(left), dtype=bool)
        if len(order) == 1:
            # Any placement of the last missing stage covers the whole table.
            i = int(missing.argmax())
            for j in np.flatnonzero(critical):
                if count[0] == 1:
                    valid[:, j] &= ((self.sizes[:, 0] <= left[j, 0]-self.sizes[i, 0]) &
                                    (self.sizes[:, 1] <= left[j, 1]-self.sizes[i, 1]))
                    valid[i, j] = True
            return valid
        current = tuple(map(tuple,left.tolist()))
        need = tuple(sorted(self._rows[i] for i in np.flatnonzero(missing)))
        memo = {}
        for i,j in zip(*np.nonzero(valid & critical)):
            size = self._rows[i]
            key = size, current[j], missing[i]
            if key not in memo:
                todo = need
                if missing[i]:
                    k = need.index(size)
                    todo = need[:k]+need[k+1:]
                free = current[:j] + current[j+1:] + (_minus(current[j],size),)
                memo[key] = _pack(todo, tuple(sorted(free)))
            valid[i,j] = memo[key]
        return valid
