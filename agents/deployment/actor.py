"""Deployment policies. One decision uses one closed-history graph."""
from __future__ import annotations

import math
from copy import deepcopy
from dataclasses import dataclass

import torch
from torch import nn

from simulation.demand import H
from simulation.topology import (
    CPU, INPUT, LINK_BW, OUT, P, PATHS, RAMSSD_NODE, RAMSSD_STAGE, SERVICES,
    STAGE_SERVICE, WORK, PlacementState,
)
from .parallel import ParallelPlacement, ResidualPlacement, VotePlacement


def attention(layer, query, keys, bias=None):
    return layer(query, keys, keys, attn_mask=bias, need_weights=False)[0]


class GraphStep(nn.Module):
    """Distinct forward and reverse messages on directed physical/chain edges."""
    def __init__(self, d):
        super().__init__()
        self.message = nn.Sequential(nn.Linear(d+2, d), nn.GELU(), nn.Linear(d, d))
        self.combine = nn.Sequential(nn.Linear(3*d, d), nn.GELU())
        self.norm = nn.LayerNorm(d)

    def forward(self, x, edges, features):
        src, dst = edges
        def send(i, j):
            msg = self.message(torch.cat((x[i], features), dim=-1))
            return torch.zeros_like(x).index_add_(0, j, msg)
        update = self.combine(torch.cat((x, send(src, dst), send(dst, src)), -1))
        return self.norm(x + update)


class Interaction(nn.Module):
    """Attend along placement rows, columns and adjacent service stages."""
    def __init__(self, d, heads):
        super().__init__()
        self.row, self.col = (nn.MultiheadAttention(d, heads, batch_first=True) for _ in range(2))
        self.spatial = nn.LayerNorm(d)
        self.q, self.k, self.v = (nn.Linear(d, d) for _ in range(3))
        self.link_bias = nn.Linear(1, 1, bias=False)
        self.merge = nn.Sequential(nn.Linear(2*d, d), nn.GELU(), nn.Linear(d, d))
        self.chain = nn.LayerNorm(d)

    def forward(self, x, edges, path_seconds):
        y = x.transpose(0, 1)
        x = self.spatial(x + attention(self.row, x, x) + attention(self.col, y, y).transpose(0, 1))
        src, dst = edges
        # For every real transition compare every pair of hosting nodes.
        cost = self.link_bias(path_seconds.unsqueeze(-1)).squeeze(-1)
        logits = self.q(x[src]) @ self.k(x[dst]).transpose(-1, -2) / math.sqrt(x.size(-1)) + cost
        value = self.v(x)
        upstream = torch.zeros_like(x).index_add_(
            0, dst, logits.transpose(-1, -2).softmax(-1) @ value[src])
        downstream = torch.zeros_like(x).index_add_(0, src, logits.softmax(-1) @ value[dst])
        return self.chain(x + self.merge(torch.cat((upstream, downstream), -1)))


class Encoder(nn.Module):
    def __init__(self, d=128, heads=4, layers=2):
        super().__init__()
        chain = [(i, j) for stages in SERVICES for i, j in zip(stages, stages[1:])]
        links = [(i, j) for u, v, _ in P["edges"] for i, j in ((u, v), (v, u))]
        for name, val in (("chain", chain), ("links", links)):
            self.register_buffer(name, torch.tensor(val).T.contiguous(), persistent=False)
        self.register_buffer("service", torch.tensor(STAGE_SERVICE), persistent=False)
        for name, val in (("work", WORK), ("input_mb", INPUT), ("output_mb", OUT),
                          ("capacity", CPU), ("stage_storage", RAMSSD_STAGE),
                          ("storage", RAMSSD_NODE), ("bandwidth", LINK_BW), ("path", PATHS)):
            self.register_buffer(name, torch.tensor(val, dtype=torch.float32), persistent=False)

        self.history = nn.Linear(10, d)
        self.lag = nn.Embedding(85, d)
        self.temporal = nn.TransformerEncoder(nn.TransformerEncoderLayer(
            d, heads, 2*d, dropout=0., batch_first=True, activation="gelu"), layers,
            enable_nested_tensor=False)
        self.stage = nn.Linear(7, d)
        self.host = nn.Linear(9, d)
        self.service_graph = nn.ModuleList(GraphStep(d) for _ in range(layers))
        self.network_graph = nn.ModuleList(GraphStep(d) for _ in range(layers))
        self.to_host = nn.MultiheadAttention(d, heads, batch_first=True)
        self.to_stage = nn.MultiheadAttention(d, heads, batch_first=True)
        self.cell = nn.Linear(9, d)
        self.fuse = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, d), nn.GELU())
        self.mix = nn.ModuleList(Interaction(d, heads) for _ in range(layers))

    def forward(self, obs: PlacementState):
        counts, old = obs.counts, obs.old
        n = len(counts)
        # End token sees only completed history. Variable sequence length excludes
        # all padding. Lag 0 remains present on the first, empty-history decision.
        rates = counts / H
        lag = self.lag(torch.arange(n, -1, -1, device=counts.device))
        tokens = self.history(rates.transpose(0, 1).log1p()) + lag[:-1]
        summary = self.temporal(torch.cat((tokens, lag[-1].expand(32, 1, -1)), 1))[:, -1]
        local = rates[-1, :, self.service].T if n else torch.zeros_like(old)
        total = local.sum(-1)
        demand = total*self.work
        pressure = demand / (old @ self.capacity).clamp_min(1.)
        ingress = (local @ self.path) * self.input_mb[:, None] / total[:, None].clamp_min(1e-8)
        stage = torch.cat((torch.stack((self.work, self.input_mb, self.output_mb,
                                        total, demand), -1), self.stage_storage), -1)
        stage = self.stage(stage.log1p())
        node = torch.cat((self.capacity[:, None].log1p(), self.storage.log1p(),
                          old.T @ self.stage_storage / self.storage,
                          (obs.cpu.sum(0) / self.capacity).log1p()[:, None],
                          (obs.inflight.sum(0) / self.capacity).log1p()[:, None],
                          obs.phase.expand(32, 2)), -1)
        node = self.host(node) + summary
        transitions = self.input_mb[self.chain[1]]
        flow = total[self.chain[1]] * transitions
        chain_attr = torch.stack((transitions, flow), -1).log1p()
        link_attr = torch.stack((self.bandwidth, obs.wired / self.bandwidth), -1).log1p()
        for chain_step, graph_step in zip(self.service_graph, self.network_graph):
            stage = chain_step(stage, self.chain, chain_attr)
            node = graph_step(node, self.links, link_attr)
        stage, node = (stage + attention(self.to_stage, stage, node),
                       node + attention(self.to_host, node, stage))
        pair = torch.stack((old, local.log1p(), ingress.log1p(), obs.cpu.log1p(),
                            obs.inflight.log1p(), (self.work[:, None]/self.capacity).log1p(),
                            pressure[:, None].expand_as(old).log1p(),
                            *(self.stage_storage[:, None]/self.storage).unbind(-1)), -1)
        cells = self.fuse(stage[:, None] + node + self.cell(pair))
        costs = transitions[:, None, None] * self.path
        for layer in self.mix:
            cells = layer(cells, self.chain, costs)
        return cells


@dataclass(frozen=True)
class Proposal:
    latent: torch.Tensor
    matrix: torch.Tensor
    sigma: float
    center: torch.Tensor


class DeploymentActor(nn.Module):
    def __init__(self, d=128, heads=4, layers=2):
        super().__init__()
        self.encoder = Encoder(d, heads, layers)
        self.cells = nn.Linear(d, 2)
        self.alpha = nn.Linear(d, 1)
        self.beta = nn.Linear(d, 1)
        self.decode = ParallelPlacement()

    def forward(self, obs):
        x = self.encoder(obs)
        u, v = self.cells(x).unbind(-1)
        alpha = self.alpha(x.mean(1))
        beta = self.beta(x.mean(0))
        return torch.cat([z.flatten() for z in (u, alpha, beta, v)])

    @torch.no_grad()
    def propose(self, obs, *, generator=None, sigma=.5):
        mean = self(obs)
        if generator is None:
            return Proposal(mean, self.decode(mean), 0., mean)
        if not math.isfinite(sigma) or sigma <= 0:
            raise ValueError("Exploration requires positive finite sigma")
        z = mean + sigma*torch.randn(mean.shape, generator=generator, device=mean.device)
        return Proposal(z, self.decode(z), sigma, mean)


class D02Actor(DeploymentActor):
    """Independent switches for the two D02 interventions.

    Only V gets an additional trainable parameter. Shared D01 weights, U,
    alpha, beta, latent width and per-proposal sampling law are unchanged.
    """
    def __init__(self, d=128, heads=4, layers=2, *, residual=True, cell_bias=True,
                 bias_seed=None):
        super().__init__(d, heads, layers)
        if residual:
            self.decode = ResidualPlacement()
        self.extra_bias = None
        if cell_bias:
            # Independent initialization, never an extra draw during execution.
            seed = torch.initial_seed() ^ 0xD020 if bias_seed is None else bias_seed
            rng = torch.Generator().manual_seed(seed)
            bias = torch.empty(self.decode.rows, self.decode.cols)
            self.extra_bias = nn.Parameter(nn.init.normal_(bias, std=.75, generator=rng))

    def forward(self, obs):
        mean = super().forward(obs)
        if self.extra_bias is None:
            return mean
        n = self.extra_bias.numel()
        return torch.cat((mean[:-n], mean[-n:] + self.extra_bias.flatten()))


class _VoteScores(D02Actor):
    def __init__(self, vote, vote_bias):
        super().__init__()
        if vote:
            self.decode = VotePlacement()
        self.vote_bias = None
        if vote_bias:
            if not vote:
                raise ValueError("Vote bias requires direct votes")
            rng = torch.Generator().manual_seed(torch.initial_seed() ^ 0xD050)
            self.vote_bias = nn.Parameter(torch.randn(896, generator=rng)*.75)

    def forward(self, obs):
        z = super().forward(obs)
        if self.vote_bias is None:
            return z
        return torch.cat([z[:896]+self.vote_bias, z[896:]])


class D05Actor(nn.Module):
    """Independent D policy for one decision role. No online search.

    The reference fixes the coordinate system and exploration scales, never
    a deployment. Both the local contrast and a separate scalar are learned.
    """
    def __init__(self, *, vote=True, separate=True, vote_bias=False):
        super().__init__()
        self.policy = _VoteScores(vote, vote_bias)
        self.separate = separate
        self.reference = deepcopy(self.policy).requires_grad_(False)
        self.level = nn.Parameter(torch.zeros(()), requires_grad=separate)

    @property
    def decode(self):
        return self.policy.decode

    @torch.no_grad()
    def anchor(self, obs):
        return self.reference(obs)

    def coordinates(self, obs, base):
        """Learn in units of the frozen per-block standard deviations."""
        delta = self.policy(obs) - base.detach()
        u, a, b, v = delta.split((896, 28, 32, 896))
        # Rank-only block translations cancel. Under the old coverage rule
        # the sign of U still matters.
        if isinstance(self.decode, VotePlacement):
            u = u - u.mean()
        if self.separate:
            v = v - v.mean() + self.level/math.sqrt(v.numel())
        return torch.cat((u, a-a.mean(), b-b.mean(), v))

    def forward(self, obs, anchor=None):
        base = self.anchor(obs) if anchor is None else anchor.detach()
        return base + self.scales(base)*self.coordinates(obs, base)

    @torch.no_grad()
    def scales(self, base):
        """State-conditional diagonal Gaussian fixed before observing outcomes."""
        u, a, b, v = base.split((896, 28, 32, 896))
        fit = self.decode.groups[self.decode.group_id]
        first = u.view(28, 32).masked_fill(~fit, -torch.inf).topk(2).values
        gaps = ((first[:, 0]-first[:, 1]).median(), a.sort().values.diff().median(),
                b.sort().values.diff().median(), v.view(28,32).sort(0).values.diff(dim=0).median())
        return torch.cat([(.5*gap).clamp_min(1e-5).expand_as(part)
                          for gap, part in zip(gaps, (u,a,b,v))])

    @torch.no_grad()
    def propose(self, obs, *, generator=None):
        base = self.anchor(obs)
        center = self(obs, base)
        if generator is not None:
            center = center + self.scales(base)*torch.randn(center.shape,
                            generator=generator, device=center.device)
        return self.decode(center)


class DeploymentCritic(nn.Module):
    """V_joint before proposal, or an independent fixed-horizon Q_D after proposal."""
    def __init__(self, *, independent=False, d=128, heads=4, layers=2):
        super().__init__()
        self.independent = independent
        self.encoder = Encoder(d, heads, layers)
        self.head = nn.Sequential(nn.Linear(d+int(independent), d), nn.GELU(),
                                  nn.Linear(d, d), nn.GELU())
        self.readout = nn.Linear(d, 1)

    def forward(self, obs, candidate=None):
        if self.independent != (candidate is not None):
            raise ValueError("Only an independent critic takes a candidate")
        x = self.encoder(obs)
        if self.independent:
            x = torch.cat((x, candidate.to(x).unsqueeze(-1)), -1)
        return self.readout(self.head(x).mean((0, 1))).squeeze()
