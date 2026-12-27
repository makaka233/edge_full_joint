"""Exact extendibility of a sequence of whole-node placement decisions.

Each unserved stage needs one copy on some remaining node. A witness with
more copies can always be reduced to one, since both resource costs are
nonnegative. Stages of identical RAM and SSD cost are interchangeable *only*
in this feasibility calculation. Each emitted row still names every stage.
"""
from functools import lru_cache
from itertools import accumulate
from operator import mul

import numpy as np


def _resources(a):
    v = np.asarray(a, dtype=np.float64)
    if v.ndim != 2 or v.shape[1] < 2:
        raise ValueError("expected two final resource columns")
    v = v[:, -2:]
    if not np.isfinite(v).all() or (v < 0).any():
        raise ValueError("invalid physical capacity or cost")
    return tuple(map(tuple, v.tolist()))


def _integer_pairs(rows):
    # IEEE float denominators are powers of two. Keep exact sums even for
    # capacities specified as fractions of a GiB.
    units = [max(x.as_integer_ratio()[1] for x in axis) for axis in zip(*rows)]
    def scaled(x, unit):
        num, den = x.as_integer_ratio()
        return num * (unit // den)
    return tuple(tuple(scaled(x, unit) for x, unit in zip(row, units)) for row in rows)


def _subsets(costs, capacity):
    """Feasible rows, ordered by the binary number with stage zero at bit 0."""
    states = [(0, 0, 0)]
    for i, (ram, ssd) in enumerate(costs):
        states += [(mask | (1 << i), r + ram, s + ssd)
                   for mask, r, s in states
                   if r + ram <= capacity[0] and s + ssd <= capacity[1]]
    ids = np.fromiter((x[0] for x in states), np.uint32, count=len(states))
    rows = ((ids[:, None] >> np.arange(len(costs), dtype=np.uint32)) & 1).astype(np.uint8)
    rows.flags.writeable = ids.flags.writeable = False
    return rows, ids


def _sum_lut(weights):
    table = np.zeros(1 << len(weights), dtype=np.uint32)
    for i, w in enumerate(weights):
        table[1 << i:2 << i] = table[:1 << i] + w
    return table


class _Catalog:
    def __init__(self, pairs, capacities):
        n = len(pairs)
        exact = _integer_pairs(pairs + capacities)
        self.costs, self.caps = exact[:n], exact[n:]
        categories = sorted(set(self.costs))
        radices = [1 + self.costs.count(c) for c in categories]
        stride = list(accumulate(radices, mul, initial=1))
        self.size = stride[-1]
        self.bits = np.left_shift(np.uint32(1), np.arange(n, dtype=np.uint32))
        self.options = [_subsets(self.costs, c) for c in self.caps]
        # A compact bitset for the ordinary catalog. A non-repeating catalog
        # may have exponentially many count vectors. Query those on demand.
        self.compact = self.size <= 65536
        if not self.compact:
            self.pack = lru_cache(32768)(self._pack)
            return
        self.all = (1 << self.size) - 1
        weights = np.array([stride[categories.index(c)] for c in self.costs], np.uint32)
        self.split = n // 2
        self.low, self.high = _sum_lut(weights[:self.split]), _sum_lut(weights[self.split:])
        # A shift adds the class counts of a locally feasible subset. Keep
        # only destination digits >= the added digits to reject radix carries.
        # The first overflowing digit would be strictly smaller after the shift.
        idx = np.arange(self.size)
        gates = [[int.from_bytes(np.packbits(idx // step % base >= k,
                                             bitorder='little').tobytes(), 'little')
                  for k in range(base)] for base, step in zip(radices, stride)]
        self.shifts = []
        for rows, _ in self.options:
            table = []
            for delta in np.unique(rows @ weights).tolist():
                if delta:
                    keep = self.all
                    for base, step, masks in zip(radices, stride, gates):
                        keep &= masks[delta // step % base]
                    table.append((delta, keep))
            self.shifts.append(table)
        self.reach = lru_cache(4096)(self._reach)

    def _reach(self, suffix):
        if not suffix:
            return 1  # Only zero uncovered stages can fit into zero nodes.
        before = self.reach(suffix[1:])
        if before == self.all:
            return before
        result = before
        for delta, keep in self.shifts[suffix[0]]:
            result |= (before << delta) & keep
        return result

    def _pack(self, missing, bins):
        """Exact fallback for many distinct resource classes."""
        if not missing:
            return True
        if not bins:
            return False
        i = missing.bit_length() - 1
        r, s = self.costs[i]
        for j, (u, v) in enumerate(bins):
            if j and bins[j] == bins[j-1]:
                continue
            if u >= r and v >= s:
                rest = bins[:j] + bins[j+1:] + ((u-r, v-s),)
                if self.pack(missing ^ (1 << i), tuple(sorted(rest))):
                    return True
        return False


@lru_cache(8)
def _catalog(pairs, capacities):
    return _Catalog(pairs, capacities)


class Legal:
    """Mask every subset without a physically feasible suffix.

    Supply a permutation of node IDs and the zero-based position of the
    current node. Coverage is a batch of booleans for the preceding nodes.
    """
    def __init__(self, stages, nodes):
        pairs, caps = _resources(stages), _resources(nodes)
        if not 0 < len(pairs) <= 22 or not caps:
            raise ValueError("expected 1..22 stages and at least one node")
        unique = tuple(sorted(set(caps)))
        self._c = _catalog(pairs, unique)
        self._ids = tuple(unique.index(c) for c in caps)

    def options(self, j):
        return self._c.options[self._ids[j]][0]

    def mask(self, order, k, covered):
        c = self._c
        node = self._ids[order[k]]
        suffix = tuple(sorted(self._ids[j] for j in order[k+1:]))
        choices = c.options[node][1]
        cov = np.asarray(covered, dtype=bool)
        if cov.ndim != 2 or cov.shape[1] != len(c.costs):
            raise ValueError("coverage must have shape [batch, stages]")
        if c.compact:
            reachable = c.reach(suffix)
            if reachable == c.all:
                return np.ones((len(cov), len(choices)), dtype=bool)
        missing = ((~cov) @ c.bits)[:, None] & ~choices[None, :]
        if not suffix:
            return missing == 0
        if not c.compact:
            bins = tuple(c.caps[j] for j in suffix)
            ids, inv = np.unique(missing, return_inverse=True)
            possible = np.array([c.pack(i, bins) for i in ids.tolist()], dtype=bool)
            return possible[inv].reshape(missing.shape)
        residual = c.low[missing & ((1 << c.split)-1)] + c.high[missing >> c.split]
        buf = reachable.to_bytes((c.size + 7)//8, 'little')
        table = np.unpackbits(np.frombuffer(buf, np.uint8), bitorder='little')
        return table.view(bool)[residual]
