"""V3 cold-state score parameterization. The caller controls the legal action head."""
import torch
from torch import nn

from .urban_graph import Observation, UrbanGraphPolicy


class RowPolicy(nn.Module):
    """Separate per-stage mean scores from within-stage host preferences."""

    def __init__(self, base: UrbanGraphPolicy, state: Observation):
        super().__init__()
        self.base = base
        with torch.no_grad():
            initial = base.scores(state).double().mean(dim=1)
        self.register_buffer('initial', initial)
        self.b = nn.Parameter(torch.zeros_like(initial))

    def scores(self, state: Observation) -> torch.Tensor:
        f = self.base.scores(state).double()
        # Subtract the two means first for exact identity on the initial draw.
        # The current mean must stay in the graph for the row projection.
        drift = f.mean(dim=1) - self.initial
        return f - drift[:, None] + self.b[:, None]
