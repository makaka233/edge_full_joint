"""Frozen, optional startup calibration of the urban policy, with no new weights."""
from dataclasses import dataclass
import math

import torch

from .graph_action import DELTA, FeasibleHead, Proposal


@dataclass(frozen=True)
class StartupScale:
    offset: float
    sigma: float

    @classmethod
    def fit(cls, initial: torch.Tensor) -> 'StartupScale':
        """A single cold start. No trajectories, reward, solver, or optimizer."""
        x = initial.detach().double()
        if x.ndim != 2 or x.shape[1] < 2 or not torch.isfinite(x).all():
            raise ValueError('Invalid startup scores')
        offset = 2 * DELTA * round(float(x.mean()) / (2 * DELTA))
        sigma = float(x.var(dim=1, correction=1).mean().sqrt())
        if not math.isfinite(sigma) or sigma <= 0:
            raise ValueError('No positive within-stage scale')
        return cls(offset, sigma)

    def parameters(self, arm):
        if arm not in ('A', 'B', 'C', 'D'):
            raise ValueError('Unknown treatment')
        return (self.offset if arm in ('B', 'D') else 0.,
                self.sigma if arm in ('C', 'D') else .5)

    def propose(self, head: FeasibleHead, scores: torch.Tensor, arm: str, *,
                generator: torch.Generator | None = None) -> Proposal:
        """Preserve the live graph. Only frozen constants enter the transformation."""
        beta, sigma = self.parameters(arm)
        return head(scores.double() - beta, generator=generator, sigma=sigma)
