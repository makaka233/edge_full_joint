"""REBUILD48 placement readout and independent pre-decision value model."""
import torch
from torch import nn

from .joint import GraphEncoder
from .model import layer
from .prefix import END, PrefixAgentD, log_distribution


def smooth(x):
    return x * torch.rsqrt(1 + x.square().sum(-1, keepdim=True))


class MatchingActor(PrefixAgentD):
    """Score only the current host. Prefix construction and feasibility stay shared."""

    def __init__(self, catalog, routes):
        super().__init__(catalog, routes, branch=True)
        self.register_buffer("capacity48", torch.tensor([40., 640.]))
        self.register_buffer("stage_ids", torch.eye(END))
        self.quantity = nn.Sequential(layer(156, 64), nn.Linear(64, 1))
        nn.init.zeros_(self.quantity[-1].weight)
        nn.init.constant_(self.quantity[-1].bias, 1.246601247)
        self.bilinear = nn.Parameter(torch.zeros(135, 118))

    def node_scale(self):
        return torch.cat((self.nodes_base[:, 0].amax().view(1), self.capacity48))

    def prepare(self, obs, frame, order):
        ctx = super().prepare(obs, frame, order)
        fits = (frame.nodes[:, None, 1:] >= self.stages_base[:, 6:]).all(2)
        center = (ctx.joint * fits[..., None]).sum(0) / fits.sum(0)[:, None]
        # Compute the parts of the 118-vector that are fixed for this deployment once.
        keys = torch.cat((self.stage_ids.expand(32, -1, -1),
                          smooth(ctx.fixed[:, :, :32]), smooth(ctx.joint - center)), -1)
        return ctx._replace(relative=keys)

    def distribution(self, ctx, j, mask, u, c):
        host = c[:, :64] - ctx.hosts.mean(0)
        query = torch.cat((c.new_ones(len(j), 1), smooth(host), smooth(c[:, 64:])), 1)
        keys = torch.cat((ctx.relative[j], smooth(u)), 2)
        scores = (keys * (query @ self.bilinear)[:, None, :]).sum(-1)
        add = self.quantity(torch.cat((c, mask[:, :END].float()), 1)).squeeze(-1)
        return log_distribution(add, scores, mask)

    def readout(self, ctx, j, selected, mask):
        return self.distribution(ctx, j, mask, *self.prefix_features(ctx, j, selected, mask))


class StateCritic(GraphEncoder):
    """One scalar before the matrix is drawn. No current prefix or sampled action."""

    def __init__(self, catalog, routes):
        super().__init__(catalog, routes)
        self.register_buffer("capacity48", torch.tensor([40., 640.]))
        self.value = nn.Sequential(layer(2 * (64 + 32 + 32) + 3, 64), nn.Linear(64, 1))
        nn.init.zeros_(self.value[-1].weight)
        nn.init.zeros_(self.value[-1].bias)

    def node_scale(self):
        return torch.cat((self.nodes_base[:, 0].amax().view(1), self.capacity48))

    def forward(self, obs, frame, rho, horizon, remaining):
        h, z, joint, fits, *_ = self.graph_features(obs, frame)
        pooled = [v for x in (h, z, joint[fits]) for v in (x.mean(0), x.amax(0))]
        time = h.new_tensor([rho, horizon / 4, remaining])
        return self.value(torch.cat([*pooled, time])).squeeze()
