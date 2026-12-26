"""Exact two-resource masks for stage placement, independent of the policy.

Only still-uncovered stages need a witness to show a prefix can be extended.
One copy of each suffices in the witness: dropping all optional copies cannot
violate either capacity. No witness is selected or executed. In particular a
redundant copy may precede the first copy of another stage.

Equal resource pairs are exchangeable *only* for this existence test. The
policy sees the original stage and node IDs at every step.
"""
from collections import Counter
from math import prod
from operator import index

import numpy as np


def _resources(values):
    values = np.asarray(values)
    if (values.ndim != 2 or values.shape[1] != 2 or not len(values)
            or values.dtype.kind not in "iuf" or not np.isfinite(values).all()
            or (values < 0).any() or (values != np.floor(values)).any()):
        raise ValueError("Expected nonnegative integral (RAM, SSD) pairs")
    return tuple((int(r), int(s)) for r, s in values)


class Legality:
    """Count-vector dynamic program with one Python integer per suffix table."""

    def __init__(self, needs, caps):
        self.needs = _resources(needs)
        self.caps = _resources(caps)
        groups = Counter(self.needs)
        kinds = tuple(groups)
        self.groups = tuple(kinds.index(pair) for pair in self.needs)
        self.counts = tuple(groups.values())
        self.size = len(self.needs) * len(self.caps)
        self.state_count = prod(n + 1 for n in self.counts)
        self.full = (1 << self.state_count) - 1

        # Bit index encodes a mixed-radix vector of counts. le[g][i] masks
        # vectors whose g-th digit is <= i, preventing borrow across digits.
        self.le = []
        self.strides = []
        stride = 1
        for n in self.counts:
            self.strides.append(stride)
            period = stride * (n + 1)
            repeat = self.full // ((1 << period) - 1)
            self.le.append([repeat * ((1 << (stride * (i + 1))) - 1)
                            for i in range(n + 1)])
            stride = period
        self.nz = [self.full ^ digits[0] for digits in self.le]

        # Enumerate count patterns, never identity placements. The maximum
        # table for the 22-stage catalog contains 16,128 bits.
        max_ram = max(r for r, _ in self.caps)
        max_ssd = max(s for _, s in self.caps)
        self.ram = [0] * (max_ram + 1)
        self.ssd = [0] * (max_ssd + 1)
        self.patterns = {pair: [] for pair in self.caps}

        def patterns(g, ram, ssd, code, shiftable):
            if g == len(kinds):
                self.ram[ram] |= 1 << code
                self.ssd[ssd] |= 1 << code
                for (r, s), dest in self.patterns.items():
                    if ram <= r and ssd <= s:
                        dest.append((code, shiftable))
                return
            r, s = kinds[g]
            for i in range(self.counts[g] + 1):
                if ram + i*r > max_ram or ssd + i*s > max_ssd:
                    break
                keep = shiftable if not i else shiftable & ~self.le[g][i-1]
                patterns(g + 1, ram + i*r, ssd + i*s, code + i*self.strides[g], keep)

        patterns(0, 0, 0, 0, self.full)
        for limit in (self.ram, self.ssd):
            for i in range(1, len(limit)):
                limit[i] |= limit[i-1]

    def sample_order(self, rng):
        """Uniform node permutation, independent stage permutation per node."""
        nodes = rng.permutation(len(self.caps))
        return np.concatenate([rng.permutation(len(self.needs))*len(nodes) + j
                               for j in nodes]).astype(np.int64, copy=False)

    def _checked_order(self, order):
        order = np.asarray(order)
        if (order.shape != (self.size,) or order.dtype.kind not in "iu"
                or not np.array_equal(np.sort(order), np.arange(self.size))):
            raise ValueError("Order must permute all stage-node pairs")
        nodes = (order % len(self.caps)).reshape(-1, len(self.needs))
        if np.any(nodes != nodes[:, :1]):
            raise ValueError("Each node must occupy a contiguous block")
        return order.astype(np.int64, copy=True)

    def _suffix(self, nodes):
        # Bit code(counts - u) is set iff this suffix can host u uncovered
        # stages by type. An empty suffix covers only the zero vector.
        suffix = [self.full] * (len(nodes) + 1)
        suffix[-1] = 1 << (self.state_count - 1)
        for j in reversed(range(len(nodes))):
            bits = 0
            for shift, keep in self.patterns[self.caps[nodes[j]]]:
                bits |= (suffix[j+1] & keep) >> shift
            suffix[j] = bits
            if bits == self.full:
                break  # all earlier nodes may be left empty
        if not (suffix[0] & 1):
            raise ValueError("No physically feasible full stage coverage")
        return suffix

    def generate(self, rng, decide, order=None):
        """Return (stage-major matrix, order, masks in generation order).

        decide(k, e, mask) must return a legal bit, including at forced steps.
        e = stage * node_count + node. Bit 0 of mask allows action 0,
        bit 1 allows action 1. Pass a sampled order to replay a trajectory.
        """
        order = self.sample_order(rng) if order is None else self._checked_order(order)
        n = len(self.caps)
        m = len(self.needs)
        ids = order.tolist()
        nodes = [e % n for e in ids[::m]]
        suffix = self._suffix(nodes)
        left = list(self.counts)
        seen = [False] * m
        actions = np.empty(self.size, dtype=np.uint8)
        masks = np.empty_like(actions)
        for j, node in enumerate(nodes):
            ram, ssd = self.caps[node]
            available = left.copy()
            skip = suffix[j+1] == self.full or not any(left)
            if not skip:
                # Allowed local count vectors q satisfying capacity, q <=
                # left, and feasibility of left - q on all later nodes.
                offset = self.state_count - 1 - sum(u*s for u, s in zip(left, self.strides))
                choices = (suffix[j+1] >> offset) & self.ram[ram] & self.ssd[ssd]
                for bounds, count in zip(self.le, left):
                    choices &= bounds[count]

            for k in range(j*m, (j+1)*m):
                e = ids[k]
                i = e // n
                g = self.groups[i]
                r, s = self.needs[i]
                first = not seen[i]
                fits = ram >= r and ssd >= s
                if skip:
                    mask = 3 if fits else 1
                elif first:
                    # Declining this stage removes one available identity.
                    # Accepting it pays one digit of each surviving pattern.
                    zero = choices & self.le[g][available[g]-1]
                    one = (choices & self.nz[g]) >> self.strides[g]
                    mask = int(bool(zero)) | (int(bool(one)) << 1)
                else:
                    # Optional copies consume capacity, never coverage.
                    zero = choices
                    one = choices & self.ram[ram-r] & self.ssd[ssd-s] if fits else 0
                    mask = 3 if one else 1
                if not mask:
                    raise RuntimeError("Feasible prefix lost all extensions")
                bit = index(decide(k, e, mask))
                if bit not in (0, 1) or not mask & (1 << bit):
                    raise ValueError(f"Illegal action {bit} for element {e} and mask {mask}")
                masks[k] = mask
                actions[e] = bit
                if not skip:
                    choices = one if bit else zero
                    if first:
                        available[g] -= 1
                if bit:
                    ram -= r
                    ssd -= s
                    if first:
                        seen[i] = True
                        left[g] -= 1
        if any(left):
            raise RuntimeError("Uncovered stage at end of feasible generation")
        return actions.reshape(m, n), order, masks
