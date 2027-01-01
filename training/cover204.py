"""Exact support of a grouped binary prefix under the REBUILD203 constraints.

For feasibility only, discard every uncommitted copy beyond the first one
needed to cover each missing row. This cannot increase either resource.
Conversely any packing of those rows is a completion (all other bits zero).
Packing witnesses certify Boolean support only. They never set action bits.
"""
from __future__ import annotations

from operator import index

import numpy as np


def _indices(bits):
    while bits:
        bit = bits & -bits
        yield bit.bit_length() - 1
        bits ^= bit


class Cover:
    """One mutable prefix per deployment. Flat positions are row-major."""

    def __init__(self, obs):
        self._need = np.array([obs["r"], obs["s"]], dtype=np.float64)
        self._cap = np.array([obs["ram"], obs["ssd"]], dtype=np.float64)
        for a in (self._need, self._cap):
            if a.ndim != 2 or not a.shape[1] or not np.isfinite(a).all() or (a < 0).any():
                raise ValueError("invalid deployment resources")
        stages, hosts = self._need.shape[1], self._cap.shape[1]
        self.x = np.full((stages, hosts), -1, dtype=np.int8)
        self.room = self._cap.copy()
        pinned = np.asarray(obs.get("pinned", np.zeros_like(self.x)), dtype=bool)
        if pinned.shape != self.x.shape:
            raise ValueError("invalid pinned matrix")
        self._limits = (self._cap + 1.e-9).T.tolist()  # same tolerance as Sim::install
        self._sizes = self._need.T.tolist()
        self._costs = {0: (0., 0.)}
        self._used = [0] * hosts
        self._pins = [0] * stages
        for i, row in enumerate(pinned):
            for j in np.flatnonzero(row).tolist():
                self._used[j] |= 1 << i
                self._pins[i] |= 1 << j
        for j, bits in enumerate(self._used):
            self.room[:, j] -= self._cost(bits)
        self._valid = all(self._fits(j, bits) for j, bits in enumerate(self._used))
        self._free = [(1 << hosts) - 1] * stages
        self._missing = (1 << stages) - 1
        self._witness = None
        self._key = None
        self._order = np.argsort(
            -(self._need / np.maximum(self._cap.max(1, keepdims=True), 1.e-30)).max(0)
        ).tolist()

    def _cost(self, bits):
        # Reproduce the engine's ascending stage accumulation order even if
        # the actor visits positions in a completely different order.
        pair = self._costs.get(bits)
        if pair is None:
            i = bits.bit_length() - 1
            r, s = self._cost(bits ^ (1 << i))
            a, b = self._sizes[i]
            pair = self._costs[bits] = r + a, s + b
        return pair

    def _fits(self, j, bits):
        r, s = self._cost(bits)
        a, b = self._limits[j]
        return r <= a and s <= b

    def _complete(self, left, free, used):
        """Return a per-host bitset certificate, or None after exact rejection."""
        witness = [0] * len(used)
        for i in _indices(left):
            reusable = free[i] & self._pins[i]
            if reusable:
                # Already charged even if the target ultimately declines it.
                j = (reusable & -reusable).bit_length() - 1
                witness[j] |= 1 << i
                left ^= 1 << i
            elif not free[i]:
                return None

        # A cheap sufficient certificate for roomy systems. A dead end here
        # is never a negative answer. Restart the exact search from scratch.
        quick = witness.copy()
        for i in self._order:
            bit = 1 << i
            if left & bit:
                for j in _indices(free[i]):
                    if self._fits(j, used[j] | quick[j] | bit):
                        quick[j] |= bit
                        break
                else:
                    break
        else:
            return quick

        # Hosts are exchangeable only if limits, occupied items AND
        # remaining allowed positions match. Prior zero decisions matter.
        allowed = [0] * len(used)
        for i in _indices(left):
            for j in _indices(free[i]):
                allowed[j] |= 1 << i
        failed = set()

        def pack(todo):
            if not todo:
                return True
            state = (todo, tuple(witness))
            if state in failed:
                return False
            smallest = len(used) + 1
            for i in _indices(todo):
                bit = 1 << i
                opts = [j for j in _indices(free[i])
                        if self._fits(j, used[j] | witness[j] | bit)]
                if not opts:
                    return False
                if len(opts) < smallest:
                    chosen, candidates, smallest = bit, opts, len(opts)
            tried = set()
            for j in candidates:
                r, s = self._limits[j]
                key = r, s, used[j] | witness[j], allowed[j] & todo
                if key in tried:
                    continue
                tried.add(key)
                witness[j] |= chosen
                if pack(todo ^ chosen):
                    return True
                witness[j] ^= chosen
            failed.add(state)
            return False

        return witness if pack(left) else None

    def _prepare(self, group):
        key = tuple(map(index, group))
        if self._key == key:
            return
        if not 1 <= len(key) <= 4 or len(set(key)) != len(key):
            raise ValueError("group must have 1 to 4 distinct positions")
        free = self._free.copy()
        blocked = {}
        slots = []
        for pos in key:
            if not 0 <= pos < self.x.size or self.x.flat[pos] != -1:
                raise ValueError("group must contain only undecided positions")
            i, j = divmod(pos, self.x.shape[1])
            slots.append((1 << i, j))
            blocked[j] = blocked.get(j, 0) | (1 << i)
            free[i] ^= 1 << j

        valid = np.zeros(16, dtype=bool)
        certs = [None] * 16
        used = self._used.copy()
        original = {j: used[j] for j in blocked}
        # Keep the current certificate if the group has not excluded any
        # still-needed witness position or consumed its reserved capacity.
        hint, covers = self._witness, self._missing
        for code in range(1 << len(key)) if self._valid else ():
            missing = self._missing
            for j, bits in original.items():
                used[j] = bits
            for k in _indices(code):
                bit, j = slots[k]
                used[j] |= bit
                missing &= ~bit
            if any(not self._fits(j, used[j]) for j in blocked):
                continue
            if missing:
                if (hint is None or missing & ~covers or
                        any((hint[j] & missing & block) or
                            not self._fits(j, used[j] | (hint[j] & missing))
                            for j, block in blocked.items())):
                    found = self._complete(missing, free, used)
                    if found is None:
                        continue
                    hint, covers = found, missing
                certs[code] = hint
            valid[code] = True
        self._key, self._mask, self._certs = key, valid, certs

    def mask(self, group):
        """Length-16 support. Bit k of the code controls group[k]."""
        self._prepare(group)
        return self._mask.copy()

    def commit(self, group, code):
        """Apply exactly this legal choice. Invalid actions leave the prefix intact."""
        code = index(code)
        self._prepare(group)
        if not 0 <= code < 16 or not self._mask[code]:
            raise ValueError("pattern has no legal completion")
        self._witness = self._certs[code]
        for k, pos in enumerate(self._key):
            i, j = divmod(pos, self.x.shape[1])
            one = (code >> k) & 1
            self.x[i, j] = one
            self._free[i] ^= 1 << j
            if one:
                self._missing &= ~(1 << i)
                self._used[j] |= 1 << i
                self.room[:, j] = self._cap[:, j] - self._cost(self._used[j])
        self._key = None
