"""Uniform-dispatch CPU response increments for an equally weighted rate mixture."""
from operator import index

import numpy as np

from simulation.catalog192 import B, BUS, M


class Mixture:
    """Track a deployment prefix without generating or filtering actions.

    work[i,j] is CPU work per invocation, cap[j] is the current service rate.
    rates[k,b] is scenario k's total request rate for business b. The response
    table is evaluated separately per resource and scenario before averaging.
    Deployment feasibility and the STOP decision remain with the caller.
    """

    def __init__(self, work, cap, table, rates):
        work = np.asarray(work, dtype=np.float64)
        cap = np.asarray(cap, dtype=np.float64)
        rates = np.asarray(rates, dtype=np.float64)
        table = np.array(table, dtype=np.float64, copy=True)
        if (cap.ndim != 1 or not cap.size or work.shape != (M, cap.size)
                or table.shape != (513,) or rates.ndim != 2
                or not len(rates) or rates.shape[1] != B):
            raise ValueError('expected work[22,n], cap[n], table[513], rates[K,8]')
        if (not all(np.isfinite(a).all() for a in (work, cap, rates, table))
                or (cap <= 0).any() or (rates < 0).any() or (work < 0).any()):
            raise ValueError('invalid service, workload or table')
        self._table = table
        self._used = np.zeros(work.shape, dtype=bool)
        self.load = np.zeros((len(rates), cap.size))
        with np.errstate(over='raise', divide='raise', invalid='raise'):
            self._slope = np.diff(table)
            self._inv = 1. / cap
            self._cpu = np.ascontiguousarray(rates[:, BUS, None] * work)
            self._owned = np.zeros_like(self._cpu)
            # On an uncovered row the first copy receives the whole rate.
            self._change = self._cpu * self._inv

    def add(self, i, j):
        """Commit a single previously unselected stage/node pair."""
        i, j = index(i), index(j)
        if not (0 <= i < M and 0 <= j < self._used.shape[1]) or self._used[i, j]:
            raise ValueError('invalid or repeated deployment element')
        row = self._used[i]
        row[j] = True
        k = np.count_nonzero(row)
        cpu = self._cpu[:, i]
        w = 1. / k
        self._owned[:, i] = cpu * (row * (w * self._inv))
        # Every next candidate redistributes the k old copies by -1/(k(k+1)).
        # Its one new host gets 1/(k+1). Keep those two terms in disjoint slots.
        self._change[:, i] = cpu * np.where(row, -w, 1.) * (1. / (k+1)) * self._inv
        # Restore canonical stage order as in Flow::add, avoiding drift when
        # the same deployment was reached along different sampling paths.
        np.sum(self._owned, axis=1, out=self.load)

    def _estimate(self, x):
        # decision.cpp::estimate, including the upper grid endpoint.
        u = (512. * x) / (1. + x)
        j = u.astype(np.intp)
        np.minimum(j, 511, out=j)
        return self._table[j] + (u-j) * self._slope[j]

    def delta(self):
        """Mean change in summed CPU response for each unused element."""
        changes = self._estimate(self.load[:, None, :] + self._change)
        changes -= self._estimate(self.load)[:, None, :]
        # Previously selected hosts contribute the same sum regardless of
        # which new host is chosen. Evaluate each affected resource once.
        common = np.einsum('kin,in->ki', changes, self._used)
        changes += common[:, :, None]
        out = changes.mean(axis=0)
        out[self._used] = 0.
        return out
