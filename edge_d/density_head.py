"""Optional urban D action law. Joint count margins, no post-action edits."""
import math
import time

import numpy as np
from scipy import optimize, sparse

from .graph_action import DELTA, FeasibleHead, Solution


class DensityHead(FeasibleHead):
    """Same Gaussian law and hard support, with a symmetric count prior.

    The n auxiliary entries for a row carry the decreasing *marginal*
    contributions of a count from 1 to n. None of them is a host assignment.
    """

    def __init__(self, sizes, capacities):
        super().__init__(sizes, capacities)
        m, n = self.shape
        self.rho = float(np.min(self.capacities.sum(0) / (n * self.sizes.sum(0))))
        if not 0 < self.rho < 1:
            raise ValueError('This count prior assumes a scarce aggregate resource')
        u = np.arange(1, n + 1)
        log_ratio = np.log((n + 1 - u) / u) + math.log(self.rho / (1 - self.rho))
        self.margins = np.rint(.5 * log_ratio / DELTA).astype(np.int64)
        self.margins.flags.writeable = False
        self.prefix = np.r_[0, np.cumsum(self.margins)]
        self.prefix.flags.writeable = False
        counts = self.constraints[0].A
        zeros = lambda a: sparse.csc_matrix((a.shape[0], m * n))
        self.extended = [
            optimize.LinearConstraint(sparse.hstack([c.A, zeros(c.A)], format='csc'), c.lb, c.ub)
            for c in self.constraints
        ]
        self.extended.append(optimize.LinearConstraint(
            sparse.hstack([counts, -counts], format='csc'), 0, 0))

    def solve(self, z) -> Solution:
        z = np.asarray(z, dtype=np.float64)
        if z.shape != self.shape or not np.isfinite(z).all():
            raise ValueError('Invalid density scores')
        if np.abs(z).max() > (2**49 * DELTA) / z.size:
            raise ValueError('Integer objective exceeds safe precision')
        k = np.rint(z / DELTA).astype(np.int64)
        size = z.size
        objective = np.r_[k.ravel(), np.tile(self.margins, self.shape[0])]
        start = time.perf_counter()
        result = optimize.milp(
            -objective.astype(float), integrality=np.r_[np.ones(size), np.zeros(size)],
            bounds=optimize.Bounds(0, 1), constraints=self.extended,
            options={'mip_rel_gap': 0., 'time_limit': self.time_limit_s})
        elapsed = time.perf_counter() - start
        if not result.success or result.status != 0 or result.x is None:
            raise RuntimeError(f'No certified density action: {result.message}')
        raw, auxiliary = result.x.reshape(2, *self.shape)
        x = raw > .5
        counts = x.sum(1)
        if (not np.isfinite(result.x).all() or np.max(np.abs(raw - x)) > 1e-6
                or np.min(auxiliary) < -1e-6 or np.max(auxiliary) > 1 + 1e-6
                or np.max(np.abs(counts - auxiliary.sum(1))) > 1e-6
                or np.min(counts) < 1 or (x.T @ self.sizes > self.capacities).any()):
            raise RuntimeError('Invalid joint assignment or count')
        # Recompute the complete objective using only the final binary matrix.
        value = int(k[x].sum() + self.prefix[counts].sum())
        upper = -float(result.mip_dual_bound)
        if (not math.isfinite(upper) or not math.isfinite(result.fun)
                or abs(value + result.fun) > 1e-4 or not -1e-4 <= upper - value < .9999):
            raise RuntimeError('Uncertified count objective')
        x.flags.writeable = False
        return Solution(x, value, upper, elapsed)
