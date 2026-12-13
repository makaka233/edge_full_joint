"""One city deployment score matrix from completed periods only (CPU)."""
from dataclasses import replace

import numpy as np
import torch
from torch import nn

from .urban_graph import UrbanGraphPolicy, observe


WEEK = 84   # 12 two-hour periods/day


def _calendar(steps):
    phase = np.asarray(steps) * (2 * np.pi / WEEK)
    return torch.tensor(np.stack((np.sin(7 * phase), np.cos(7 * phase),
                                 np.sin(phase), np.cos(phase)), axis=-1),
                        dtype=torch.float32)


class HistoryEncoder(nn.Module):
    """Shared over time series, with separate instances for D and T.

    The caller supplies an unpadded, consecutive prefix ending just before
    absolute period step. Truncate from the left only. A zero-demand period
    is observed data and must remain distinct from an absent history.
    """

    width = 8
    context_size = 5

    def __init__(self):
        super().__init__()
        self.gru = nn.GRU(6, self.width)

    def forward(self, counts, utilization, step):
        c, u = np.asarray(counts), np.asarray(utilization)
        if (c.ndim != 3 or c.shape[1:] != (32, 10) or u.shape != (len(c), 168)
                or c.dtype.kind not in 'iu' or u.dtype.kind not in 'fiu'
                or isinstance(step, bool) or not isinstance(step, (int, np.integer))
                or step < len(c)):
            raise ValueError("Expected aligned completed periods and absolute city clock")
        c, u = c[-WEEK:], u[-WEEK:]
        if (c < 0).any() or not np.all((u >= -1e-9) & (u <= 1+1e-9)):
            raise ValueError("Invalid demand or utilization")
        t = int(step) % WEEK
        n = len(c)
        context = torch.cat((_calendar(t), torch.tensor([float(n > 0)])))
        if not n:
            return torch.zeros(32, 10, self.width), torch.zeros(168, self.width), context
        # Each of 320 AP-service pairs and 168 resources keeps its identity.
        data = torch.tensor(np.column_stack((np.log1p(c.reshape(n, 320) / 7200), u)),
                            dtype=torch.float32)
        lag = torch.arange(n, 0, -1, dtype=torch.float32)[:, None] / WEEK
        clock = torch.cat((_calendar(np.arange(t-n, t) % WEEK), lag), dim=1)
        series = torch.cat((data[..., None], clock[:, None].expand(-1, data.size(1), -1)), dim=2)
        outputs, _ = self.gru(series)
        # All observed steps have a direct path, even at the oldest weekly lag.
        features = outputs.mean(0)
        return features[:320].reshape(32, 10, self.width), features[320:], context


def _widen(layer, extra):
    return nn.Linear(layer.in_features + extra, layer.out_features)


class TemporalD(nn.Module):
    """Extend graph inputs before training. The original feasible head acts once outside."""

    def __init__(self):
        super().__init__()
        self.history = HistoryEncoder()
        self.graph = UrbanGraphPolicy()
        d, k = self.history.width, self.history.context_size
        self.graph.stages.embed = _widen(self.graph.stages.embed, d + k)
        self.graph.hosts.embed = _widen(self.graph.hosts.embed, 5*d + k)
        self.graph.readout[0] = _widen(self.graph.readout[0], d)

    def forward(self, hw, counts, utilization, old, step):
        demand, resource, clock = self.history(counts, utilization, step)
        state = observe(hw, counts=counts[-WEEK:], utilization=utilization[-WEEK:], old=old)
        service = torch.empty(28, dtype=torch.long)
        for i, chain in enumerate(hw['services']):
            service[list(chain)] = i
        by_stage = torch.cat((state.stages.vertices, demand.mean(0)[service],
                              clock.expand(28, -1)), dim=1)

        # Preserve direction of each wired link when aggregating incident histories.
        def incident(nodes):
            total = torch.zeros_like(resource[:32]).index_add_(0, nodes, resource[32:136])
            return total / torch.bincount(nodes, minlength=32).clamp_min(1)[:, None]

        source, target = state.hosts.endpoints
        by_host = torch.cat((state.hosts.vertices, demand.mean(1), resource[:32],
                             resource[136:], incident(source), incident(target),
                             clock.expand(32, -1)), dim=1)
        joint = torch.cat((state.pairs, demand[:, service].transpose(0, 1)), dim=2)
        return self.graph.scores(replace(
            state, stages=replace(state.stages, vertices=by_stage),
            hosts=replace(state.hosts, vertices=by_host), pairs=joint))
