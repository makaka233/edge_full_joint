"""Joint binary output and score-function estimator for the urban D experiment.

Only real-valued scores exist before the MILP. No candidate repair, simulator,
per-stage placement order, or execution decision enters this layer.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
import time

import numpy as np
from scipy import optimize, sparse
import torch


DELTA = 2.0 ** -20


def gaussian_log_density(mean: torch.Tensor, latent: torch.Tensor, sigma: float):
    """Log density of the *latent* draw, with a fixed sample in the backward pass."""
    if not math.isfinite(sigma) or sigma <= 0:
        raise ValueError("A sampling density needs finite positive sigma")
    if mean.shape != latent.shape or mean.ndim < 2:
        raise ValueError("Expected matching matrices or batches of matrices")
    residual = (latent.detach() - mean) / sigma
    return (-0.5 * residual.square() - math.log(sigma)
            - 0.5 * math.log(2 * math.pi)).sum(dim=(-2, -1))


@dataclass(frozen=True)
class Solution:
    matrix: np.ndarray
    objective: int
    upper_bound: float
    seconds: float


@dataclass(frozen=True)
class Proposal:
    solution: Solution
    mean: torch.Tensor
    latent: torch.Tensor
    log_density: torch.Tensor | None

    def score_loss(self, realized_return, prior_baseline):
        """One decision, its live on-policy graph, no filter on T's response."""
        if self.log_density is None:
            raise ValueError("Deterministic output has no stochastic score")
        advantage = float(realized_return) - float(prior_baseline)
        if not math.isfinite(advantage):
            raise ValueError("Nonfinite decision advantage")
        return -advantage * self.log_density


class FeasibleHead:
    """Maximize a single joint score over coverage and both memory limits."""

    time_limit_s = 30.

    def __init__(self, sizes, capacities):
        self.sizes = np.array(sizes, dtype=float, copy=True)
        self.capacities = np.array(capacities, dtype=float, copy=True)
        for table in (self.sizes, self.capacities):
            if (table.ndim != 2 or table.shape[1] != 2 or not len(table)
                    or not np.isfinite(table).all() or (table <= 0).any()
                    or (4 * table != np.rint(4 * table)).any()):
                raise ValueError("Urban RAM/SSD must be positive quarter-GiB multiples")
            table.flags.writeable = False
        m, n = self.shape = (len(self.sizes), len(self.capacities))
        # Row-major vectorization. Each memory row touches one host only.
        cover = sparse.kron(sparse.eye(m), np.ones((1, n)))
        memory = sparse.kron(4 * self.sizes.T, sparse.eye(n))
        self.constraints = (
            optimize.LinearConstraint(cover.tocsc(), np.ones(m), np.inf),
            optimize.LinearConstraint(memory.tocsc(), -np.inf, 4 * self.capacities.T.ravel()),
        )

    def solve(self, z) -> Solution:
        z = np.asarray(z, dtype=np.float64)
        if z.shape != self.shape or not np.isfinite(z).all():
            raise ValueError("Invalid score matrix")
        if np.abs(z).max() > (2**49 * DELTA) / z.size:
            raise ValueError("Integer objective exceeds safe precision")
        k = np.rint(z / DELTA).astype(np.int64)
        start = time.perf_counter()
        # SciPy minimizes. The dual lower bound changes sign on conversion.
        result = optimize.milp(
            -k.ravel().astype(float), integrality=1, bounds=optimize.Bounds(0, 1),
            constraints=self.constraints, options={"mip_rel_gap": 0., "time_limit": self.time_limit_s},
        )
        elapsed = time.perf_counter() - start
        if not result.success or result.status != 0 or result.x is None:
            raise RuntimeError(f"No certified deployment: {result.message}")
        raw = result.x.reshape(self.shape)
        # Interpret the solver's binary representation only within tolerance.
        x = raw > .5
        if (not np.isfinite(raw).all() or np.max(np.abs(raw - x)) > 1e-6
                or not x.any(axis=1).all() or (x.T @ self.sizes > self.capacities).any()):
            raise RuntimeError("Solver returned an invalid binary deployment")
        objective = int(k[x].sum())
        bound = -float(result.mip_dual_bound)
        if (not math.isfinite(bound) or not math.isfinite(result.fun)
                or abs(objective + result.fun) > 1e-4
                or not -1e-4 <= bound - objective < 1 - 1e-4):
            raise RuntimeError("Inconsistent objective or unclosed integer bound")
        x.flags.writeable = False
        return Solution(x, objective, bound, elapsed)

    def __call__(self, mean: torch.Tensor, *, generator: torch.Generator | None = None,
                 sigma: float = .5) -> Proposal:
        """A supplied generator requests sampling. Otherwise use the mean."""
        if tuple(mean.shape) != self.shape or not mean.is_floating_point():
            raise ValueError("One complete floating-point score matrix required")
        latent = mean.detach().double().clone()
        log_density = None
        if generator is not None:
            latent.add_(torch.randn(self.shape, generator=generator, device=mean.device,
                                    dtype=torch.float64), alpha=sigma)
            log_density = gaussian_log_density(mean, latent, sigma)
        return Proposal(self.solve(latent.cpu().numpy()), mean, latent, log_density)
