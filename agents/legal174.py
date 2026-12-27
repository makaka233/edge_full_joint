"""REBUILD174 exact, order-conditional support for node-set actions.

The actor chooses one subset of stage identities per node, including the
empty set. Capacity tables retain *all* identity subsets. Only the existential
question for unseen nodes uses counts of equal (RAM, SSD) requirements.

For a suffix S, R(S) contains the count vectors it can cover exactly once.
R(empty) = {0}. Adding node j shifts R by each resource-count vector feasible
on j, after masking out mixed-radix carries. This is sufficient because any
duplicate in a completion can be deleted without increasing either resource.
It is necessary because equal-resource identities can be assigned bijectively
to the resulting slots. Hence masking choices whose remaining demand is not
in R deletes no feasible full matrix, for any permutation of nodes.
"""
from functools import lru_cache
from operator import index

import numpy as np


def _bits(a):
    return int.from_bytes(np.packbits(a, bitorder="little").tobytes(), "little")


def _subset_sum(strides):
    out = np.zeros(1, dtype=np.int64)
    for w in strides:
        out = np.concatenate((out, out + w))
    return out


class _Catalog:
    def __init__(self, demands):
        self.demands = demands
        self.n = len(demands)
        self.full = (1 << self.n) - 1
        _, group, sizes = np.unique(np.asarray(demands), axis=0,
                                    return_inverse=True, return_counts=True)
        self.sizes = sizes
        self.strides = np.cumprod(np.r_[1, sizes[:-1] + 1], dtype=np.int64)
        self.states = int(np.prod(sizes + 1))
        self.all_states = (1 << self.states) - 1
        # One mask of states per lower bound on the count of each group.
        # Deriving the no-carry masks here keeps transition construction cheap.
        counts = (np.arange(self.states)[:, None] // self.strides) % (sizes + 1)
        self.guards = [[_bits(counts[:, g] <= size - d) for d in range(size + 1)]
                       for g, size in enumerate(sizes)]
        weights = self.strides[group.ravel()]
        self.cut = self.n // 2
        self.lo = _subset_sum(weights[:self.cut])
        self.hi = _subset_sum(weights[self.cut:])
        self.lo_mask = (1 << self.cut) - 1

    def encode(self, stage_bits):
        return self.lo[stage_bits & self.lo_mask] + self.hi[stage_bits >> self.cut]

    @lru_cache(maxsize=64)
    def table(self, capacity):
        # Iterate in stage order, matching the native capacity checks. Each
        # stage doubles only those prefixes to which it can legally be added.
        masks = np.zeros(1, dtype=np.int64)
        used = np.zeros((1, 2), dtype=np.float64)
        for i, demand in enumerate(self.demands):
            nxt = used + demand
            fits = np.all(nxt <= capacity, axis=1)
            masks = np.concatenate((masks, masks[fits] | (1 << i)))
            used = np.concatenate((used, nxt[fits]))
        rows = ((masks[:, None] >> np.arange(self.n)) & 1).astype(np.float32)
        transitions = []
        for delta in np.unique(self.encode(masks)):
            if not delta:
                continue
            digits = (delta // self.strides) % (self.sizes + 1)
            guard = self.all_states
            for g, d in enumerate(digits):
                if d:
                    guard &= self.guards[g][d]
            transitions.append((int(delta), guard))
        return masks, rows, np.ones(masks.size, dtype=bool), transitions

    @lru_cache(maxsize=1024)
    def reachable(self, capacities):
        # The key is an unordered multiset. Remove the smallest node first
        # so that large suffixes can hit the saturation shortcut earlier.
        if not capacities:
            return 1
        src = self.reachable(capacities[1:])
        if src == self.all_states:
            return src
        out = src  # The empty subset is always available.
        for shift, guard in self.table(capacities[0])[3]:
            out |= (src & guard) << shift
        return out

    @lru_cache(maxsize=256)
    def lookup(self, bits):
        raw = bits.to_bytes((self.states + 7) // 8, "little")
        return np.unpackbits(np.frombuffer(raw, np.uint8),
                             count=self.states, bitorder="little").view(bool)


@lru_cache(maxsize=8)
def _catalog(demands):
    return _Catalog(demands)


class Legal:
    """Read-only capacity and continuation tables for one random node order.

    nodes[:, 1:3] and stages[:, 6:8] are the live physical catalog. All
    returned arrays can share storage across environments. Never mutate them.
    """

    def __init__(self, nodes, stages, order):
        nodes = np.asarray(nodes, dtype=np.float64)
        stages = np.asarray(stages, dtype=np.float64)
        if (nodes.ndim != 2 or nodes.shape[1] < 3 or not len(nodes) or
                stages.ndim != 2 or stages.shape[1] < 8 or not 1 <= len(stages) <= 22):
            raise ValueError("expected a physical catalog with 1..22 stages")
        order = tuple(map(index, order))
        if sorted(order) != list(range(len(nodes))):
            raise ValueError("expected a permutation of all nodes")
        limits, costs = nodes[:, 1:3], stages[:, 6:8]
        for arr in (limits, costs):
            if not np.isfinite(arr).all() or np.any(arr < 0):
                raise ValueError("nonnegative finite physical quantities required")
        # The native catalog is integral GiB. Grouping assumes order-independent
        # resource sums, so reject unsupported floating-point catalogs.
        if not np.array_equal(costs, np.floor(costs)) or costs.sum() >= 2**53:
            raise ValueError("stage resource requirements must be exact integral GiB")
        self.order = order
        self.catalog = cat = _catalog(tuple(map(tuple, costs.tolist())))
        capacities = [tuple(limits[j].tolist()) for j in order]
        self.tables = [cat.table(q) for q in capacities]
        self.suffix = [cat.all_states] * len(order)
        for k in reversed(range(len(order))):
            bits = cat.reachable(tuple(sorted(capacities[k + 1:])))
            if bits == cat.all_states:
                break
            self.suffix[k] = bits
        else:
            if cat.reachable(tuple(sorted(capacities))) != cat.all_states:
                raise ValueError("physically infeasible catalog")

    def candidates(self, k, covered):
        """Return int64 bitsets, float32 identity rows, bool continuation mask.

        k indexes the node permutation. Bit i of covered records whether
        stage i has yet appeared at any earlier node. Masks are in numerical
        order so a replayed column can be located with searchsorted.
        """
        k, covered = index(k), index(covered)
        cat = self.catalog
        if not 0 <= k < len(self.order) or not 0 <= covered <= cat.full:
            raise ValueError("invalid node step or coverage")
        masks, rows, all_valid, _ = self.tables[k]
        bits = self.suffix[k]
        need = cat.full ^ covered
        if bits == cat.all_states or not need:
            return masks, rows, all_valid
        if k == len(self.order) - 1:
            return masks, rows, (masks & need) == need
        feasible = cat.lookup(bits)
        if feasible[cat.encode(need)]:
            return masks, rows, all_valid
        return masks, rows, feasible[cat.encode(need & ~masks)]
