"""Candidate-aware timing at the urban decision boundary.

The engine owns the installed layout. T receives its exact bits and those of
the single proposal. No held or rejected candidate is fed back as history.
"""
from __future__ import annotations

import math
import numpy as np
import torch
from torch import nn

from edge_d.urban_graph import observe
from edge_d.urban_temporal import WEEK, HistoryEncoder
from .environment_b_design import fees, legal


def _integer(x, minimum=0):
    return isinstance(x, (int, np.integer)) and not isinstance(x, bool) and x >= minimum


class TimingQ(nn.Module):
    """KEEP, REDEPLOY in that order. T owns its own temporal parameters.

    The urban topology has a fixed canonical ordering. Keep all position bits
    rather than reducing the two layouts to a count or a resource bill.
    """

    def __init__(self):
        super().__init__()
        self.history = HistoryEncoder()
        physical = 28 * 8 + 32 * 10 + 104 * 2 + 28 * 32 * 7
        history = (32 * 10 + 168) * self.history.width
        self.encoder = nn.Sequential(nn.Linear(physical + history, 32), nn.ReLU())
        # Calendar and prefix flag (5), age, remaining, two holds and one switch.
        self.mix = nn.Sequential(nn.Linear(32 + self.history.context_size + 5, 16), nn.ReLU())
        self.value = nn.Linear(16, 1)
        self.advantage = nn.Linear(16, 2)

    def forward(self, hw, counts, utilization, old, candidate, age, step, *, remaining=None):
        """Only completed history, remaining counts the current GS if known."""
        if (old is None or not _integer(age, 1) or not _integer(step, age)
                or (remaining is not None and not _integer(remaining, 1))):
            raise ValueError("T requires an incumbent, valid clock and positive hold age")
        old, candidate = np.asarray(old), np.asarray(candidate)
        if not legal(candidate, hw):
            raise ValueError("T requires the real feasible binary candidate")
        # Work only on completed rows supplied by the engine. No forward tape.
        demand, resources, calendar = self.history(counts, utilization, step)
        obs = observe(hw, counts=counts[-WEEK:], utilization=utilization[-WEEK:], old=old)
        hold, _ = fees(old, old, hw)
        new_hold, switch = fees(candidate, old, hw)
        costs = calendar.new_tensor([math.log1p(age), math.log1p(remaining or 0),
                                     hold, new_hold, switch])
        # obs.pairs[..., -1] contains the installed layout. Take an independent
        # copy of the proposal, disconnected from D and later in-place changes.
        proposal = torch.tensor(candidate, dtype=torch.float32)
        features = (obs.stages.vertices, obs.hosts.vertices, obs.hosts.attributes,
                    obs.pairs, proposal, demand, resources)
        hidden = self.encoder(torch.cat([x.flatten() for x in features]))
        h = self.mix(torch.cat([hidden, calendar, costs]))
        a = self.advantage(h)
        return self.value(h) + a - a.mean()


def _values(q):
    if isinstance(q, torch.Tensor):
        q = q.detach().cpu().numpy()
    q = np.asarray(q, dtype=float)
    if q.shape != (2,) or not np.isfinite(q).all():
        raise ValueError("Expected two finite timing values")
    return q


def redeploy_probability(q, epsilon) -> float:
    """Epsilon-greedy, ties go to KEEP (the first index)."""
    if not 0 <= epsilon <= 1:
        raise ValueError("Invalid timing exploration probability")
    a, b = _values(q)
    return float(epsilon / 2 + (1 - epsilon) * (b > a))


def choose(q, epsilon, rng: np.random.Generator) -> tuple[int, float]:
    """Return the sampled command and P(REDEPLOY), consuming no draws if greedy."""
    p = redeploy_probability(q, epsilon)
    return (int(p) if p in (0., 1.) else int(rng.random() < p)), p


def expected_backup(reward, next_target_q=None, p_redeploy=None, *, terminal=False) -> float:
    """Undiscounted, stopped target. Use the actual next behavior probability."""
    if not math.isfinite(reward):
        raise ValueError("Nonfinite settled reward")
    if terminal:
        if next_target_q is not None or p_redeploy is not None:
            raise ValueError("No successor at true termination")
        return float(reward)
    if p_redeploy is None or not 0 <= p_redeploy <= 1:
        raise ValueError("Missing or invalid successor probability")
    keep, take = _values(next_target_q)
    return float(reward + (1 - p_redeploy) * keep + p_redeploy * take)


def adjacent_backup(reward, step, d_version, *, terminal=False, next_step=None,
                    next_d_version=None, next_target_q=None, p_redeploy=None):
    """One realized adjacent proposal pair or true terminal.

    A pending decision and a version change both return None. Record both in
    the audit, but never bootstrap a self-loop at an update boundary.
    """
    if not _integer(step) or not _integer(d_version) or not math.isfinite(reward):
        raise ValueError("Invalid timing record")
    if terminal or next_step is None:
        if any(x is not None for x in (next_step, next_d_version, next_target_q, p_redeploy)):
            raise ValueError("Unexpected partial successor")
        return expected_backup(reward, terminal=True) if terminal else None
    if not _integer(next_step) or next_step != step + 1 or not _integer(next_d_version):
        raise ValueError("Expected the next physical proposal with D version")
    if next_d_version != d_version:
        return None
    return expected_backup(reward, next_target_q, p_redeploy)
