"""Exact suffix feasibility in half GiB units (research record §33.2)."""
from functools import lru_cache

import numpy as np


def units(rows):
    result = []
    for row in rows:
        pair = tuple(int(2 * x) for x in row)
        if any(i <= 0 or i != 2 * x for i, x in zip(pair, row)):
            raise ValueError("expected positive half-GiB multiples")
        result.append(pair)
    return result


class Feasibility:
    """Only aggregate identical requirements for the yes/no completion test."""

    def __init__(self, capacities, needs):
        self.capacities = units(capacities)
        self.needs = units(needs)
        self.types = sorted(set(self.needs), reverse=True)
        self.kind = [self.types.index(pair) for pair in self.needs]
        self.total = tuple(self.kind.count(i) for i in range(len(self.types)))
        # Cache only whole suffixes, never partial columns, scores or layouts.
        self.suffix = lru_cache(maxsize=None)(self._suffix)
        # Verify the four-balanced-node shortcut for this catalog before use.
        self.four_suffice = False
        self.four_suffice = self.suffix(((32, 256),) * 4, self.total)
        if not self.suffix(tuple(sorted(self.capacities)), self.total):
            raise ValueError("infeasible service catalog")

    def _suffix(self, nodes, missing):
        if not any(missing):
            return True
        if not nodes:
            return False
        if self.four_suffice and sum(r >= 32 and s >= 256 for r, s in nodes) >= 4:
            return True
        if any(r > nodes[-1][0] or s > max(n[1] for n in nodes)
               for (r, s), count in zip(self.types, missing) if count):
            return False
        for axis in (0, 1):
            demand = sum(pair[axis] * n for pair, n in zip(self.types, missing))
            if demand > sum(node[axis] for node in nodes):
                return False
        return self._place(nodes[-1], nodes[:-1], missing, missing)

    def _place(self, capacity, future, missing, available):
        """Enumerate counts c, stopping at the first proof H(future, missing-c)."""
        remaining = list(missing)

        def fits(i, ram, ssd):
            if i == len(self.types):
                return self.suffix(future, tuple(remaining))
            r, s = self.types[i]
            limit = min(available[i], ram // r, ssd // s)
            for take in range(limit, -1, -1):
                remaining[i] = missing[i] - take
                if fits(i + 1, ram - take * r, ssd - take * s):
                    return True
            return False

        return fits(0, *capacity)

    def possible(self, capacity, future, missing, available):
        if min(capacity) < 0:
            return False
        if self.suffix(future, tuple(missing)):
            return True
        return self._place(capacity, future, missing, available)

    def validate(self, layout):
        if layout.shape != (len(self.needs), len(self.capacities)):
            raise ValueError("layout shape")
        if not np.isin(layout, [0, 1]).all() or not layout.any(axis=1).all():
            raise ValueError("binary / coverage violation")
        if (layout.T @ np.asarray(self.needs) > self.capacities).any():
            raise ValueError("capacity violation")
