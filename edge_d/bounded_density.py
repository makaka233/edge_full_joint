"""V3 deterministic inference with an explicit bound on the original score."""
import math
import time

import numpy as np
from scipy import optimize

from .density_head import DensityHead
from .graph_action import DELTA, Solution


class BoundedDensityHead(DensityHead):
    """Keep the same feasible set and objective. Sampling still uses DensityHead."""

    time_limit_s = 15.
    gaps = (.0001, .0005, .001)

    def __init__(self, sizes, capacities, gap):
        super().__init__(sizes, capacities)
        if gap not in self.gaps:
            raise ValueError("Unregistered inference gap")
        self.gap = float(gap)
        # Every copy costs at least the minimum of each resource. This is
        # only an error bound, never an additional constraint on an action.
        per_host = np.floor(self.capacities / self.sizes.min(axis=0)).min(axis=1)
        self.max_replicas = int(np.minimum(per_host, self.shape[0]).sum())
        self.certificate = None

    def __call__(self, mean, *, generator=None, sigma=.5):
        self.certificate = None
        if generator is not None:
            raise ValueError("Sampling requires the original exact DensityHead")
        return super().__call__(mean, sigma=sigma)

    def solve(self, z):
        info = self.certificate = dict(
            status="FAILED", solver_status=None, nodes=None, gap=None,
            requested_gap=self.gap, absolute_bound=None, seconds=None,
            time_limit_s=self.time_limit_s, objective=None, upper_bound=None,
            replicas=None, max_replicas=self.max_replicas)
        z = np.asarray(z, dtype=np.float64)
        if z.shape != self.shape or not np.isfinite(z).all():
            raise ValueError("Invalid density scores")
        if np.abs(z).max() > (2**49 * DELTA) / z.size:
            raise ValueError("Integer objective exceeds safe precision")
        k = np.rint(z / DELTA).astype(np.int64)
        objective = np.r_[k.ravel(), np.tile(self.margins, self.shape[0])]
        start = time.perf_counter()
        result = optimize.milp(
            -objective.astype(float), integrality=np.r_[np.ones(z.size), np.zeros(z.size)],
            bounds=optimize.Bounds(0, 1), constraints=self.extended,
            options={'mip_rel_gap': self.gap, 'time_limit': self.time_limit_s})
        info.update(seconds=time.perf_counter()-start, solver_status=int(result.status),
                    message=str(result.message))
        nodes = getattr(result, 'mip_node_count', None)
        if nodes is not None:
            info['nodes'] = int(nodes)
        if not result.success or result.status != 0 or result.x is None:
            raise RuntimeError(f"No certified density action: {result.message}")
        if result.x.shape != objective.shape or not np.isfinite(result.x).all():
            raise RuntimeError("Invalid density variables")
        raw, auxiliary = result.x.reshape(2, *self.shape)
        x = raw > .5
        counts = x.sum(axis=1)
        if (np.max(np.abs(raw-x)) > 1e-6 or np.min(auxiliary) < -1e-6
                or np.max(auxiliary) > 1+1e-6 or np.max(np.abs(counts-auxiliary.sum(1))) > 1e-6
                or np.min(counts) < 1 or (x.T @ self.sizes > self.capacities).any()):
            raise RuntimeError("Invalid joint assignment or count")
        value = int(k[x].sum() + self.prefix[counts].sum())
        tol = 1e-4
        if (result.fun is None or result.mip_dual_bound is None
                or not math.isfinite(result.fun) or not math.isfinite(result.mip_dual_bound)
                or abs(value+result.fun) > tol):
            raise RuntimeError("Invalid density objective or bound")
        upper = -float(result.mip_dual_bound)
        gap_units = max(0., upper-value)
        scale = max(1, abs(value))
        info.update(objective=value, upper_bound=upper, gap=gap_units/scale,
                    replicas=int(counts.sum()))
        if upper < value-tol or gap_units > self.gap*scale+tol:
            raise RuntimeError("Uncertified density gap")
        # At most DELTA/2 rounding error each for a score and a count
        # increment, on both the returned matrix and the unknown optimum.
        info.update(status="CERTIFIED", absolute_bound=DELTA*(
            gap_units+tol+self.max_replicas+info['replicas']))
        x.flags.writeable = False
        return Solution(x, value, upper, info['seconds'])
