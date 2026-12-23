"""State encoder for a policy over sets of hosts, with a state-value baseline."""
from dataclasses import dataclass

import numpy as np
import torch
from torch import nn

from .flow import Traffic
from torch.nn import functional as F


@dataclass(frozen=True)
class State:
    history: np.ndarray
    valid: int
    previous: np.ndarray
    nodes: np.ndarray
    links: np.ndarray
    work: np.ndarray
    caps: np.ndarray

    @classmethod
    def read(cls, obs, valid, frame):
        if obs.shape != (13160,) or frame.shape != (157,) or not 0 <= valid <= 24:
            raise ValueError("invalid observation")
        # History::write and observe_extended pad unavailable bins with NaN.
        # At t=0 the previous layout is absent too. Never sanitize live data.
        if not np.isfinite(frame).all():
            raise ValueError("nonfinite resource frame")
        if not np.isfinite(obs[6848:7016]).all():
            raise ValueError("nonfinite CPU or link workload")
        if valid and not np.isfinite(obs[6144:6848]).all():
            raise ValueError("nonfinite previous layout")
        if np.isinf(obs).any():
            raise ValueError("infinite observation")
        caps = frame[32:96].reshape(2, 32).T
        if (caps <= 0).any() or not np.array_equal(caps, caps.astype(int)):
            raise ValueError("invalid quota")
        # The simulator stores newest first. Ignore padding even when nonzero.
        series = np.zeros((24, 32, 8, 2), np.float32)
        for channel, offset in enumerate((0, 7016)):
            raw = obs[offset:offset+6144].reshape(24, 32, 8)[:valid]
            if not np.isfinite(raw).all():
                raise ValueError(f"nonfinite active history at offset {offset}, valid={valid}")
            if (raw < 0).any():
                raise ValueError("negative history")
            series[:valid, :, :, channel] = np.log1p(raw[::-1])
        old = obs[6144:6848].reshape(22, 32) if valid else np.zeros((22, 32))
        nodes = np.column_stack((frame[:32]/25, caps/[32, 400],
                                 np.log1p(obs[6848:6912].reshape(2, 32).T)))
        links = np.log1p(obs[6912:7016])
        work = frame[112:156].reshape(2, 22).T/[1, 100]
        return cls(series, valid, old.astype(np.float32), nodes.astype(np.float32),
                   links.astype(np.float32), work.astype(np.float32), caps.astype(int))


class Attention(nn.Module):
    """GATv2 with edge messages. Indices are (receiver, sender)."""
    def __init__(self, dim, edge):
        super().__init__()
        self.dst = nn.Linear(dim, dim)
        self.src = nn.Linear(dim, dim, bias=False)
        self.edge = nn.Linear(edge, dim, bias=False)
        self.weight = nn.Linear(dim, 1, bias=False)
        self.value = nn.Linear(dim, dim)
        self.norm = nn.LayerNorm(dim)

    def forward(self, x, features, allowed=None):
        edge = self.edge(features)
        pair = self.dst(x).unsqueeze(2) + self.src(x).unsqueeze(1) + edge
        logits = self.weight(F.leaky_relu(pair, .2))
        if allowed is not None:
            logits = logits.masked_fill(~allowed[None, :, :, None], -torch.inf)
        messages = self.value(x).unsqueeze(1) + edge
        return self.norm(x + (logits.softmax(2)*messages).sum(2))


class AgentD(nn.Module):
    """Shared GAT encoder, parallel set policy and conditional values."""
    def __init__(self, catalog, routes, seed, dim=24):
        super().__init__()
        torch.manual_seed(seed)
        stage = catalog.stages
        service = stage[:, 0].astype(int)
        self.need = stage[:, 6:8].astype(np.int64)
        offset = stage[None, :, 1] - stage[:, None, 1]
        adjacent = (service[:, None] == service[None, :]) & (abs(offset) <= 1)
        self.register_buffer("service", torch.tensor(service, dtype=torch.long))
        self.register_buffer("spec", torch.tensor(stage[:, [1, 2, 6, 7]]/[2, 3, 24, 328],
                                                  dtype=torch.float32))
        self.register_buffer("paths", torch.tensor(routes.transpose(1, 0, 2), dtype=torch.float32))
        self.register_buffer("bandwidth", torch.tensor(catalog.links[:, 2]/1000, dtype=torch.float32))
        self.register_buffer("adjacent", torch.tensor(adjacent))
        self.register_buffer("direction", torch.tensor(offset[..., None], dtype=torch.float32))
        self.temporal = nn.GRU(2, 8, batch_first=True)
        self.node = nn.Linear(5+8, dim)
        self.stage = nn.Linear(6+8, dim)
        self.identity = nn.Embedding(8, dim)
        # The directed topology uses fixed host IDs across episodes. Distinct
        # trainable roles allow similar hosts to learn complementary placements.
        self.role = nn.Embedding(32, dim)
        self.edge = nn.Sequential(nn.Linear(2, 8), nn.SiLU(), nn.Linear(8, 8))
        self.network = Attention(dim, 8)
        self.chain = Attention(dim, 1)
        self.pair = nn.Sequential(nn.Linear(2*dim+10, dim), nn.SiLU(), nn.LayerNorm(dim))
        if max(stage[:, 2]) > 3:
            raise ValueError("unsupported service length")
        self.traffic = Traffic(catalog, routes, dim)
        # All 704 entries are updated together. Both set draws share weights.
        self.context = nn.Sequential(nn.Linear(3*dim+20, dim), nn.SiLU(), nn.LayerNorm(dim))
        self.quantity = nn.Linear(dim, 23)
        self.location = nn.Linear(dim, 1)
        self.cover = nn.Linear(dim, 1)
        self.interactions = nn.Linear(dim, 8)
        self.members = nn.Parameter(torch.randn(22, 8)*.1)
        for head in (self.quantity, self.location, self.cover, self.interactions):
            nn.init.orthogonal_(head.weight, gain=.1)
            nn.init.zeros_(head.bias)
        def value_net(width):
            net = nn.Sequential(nn.Linear(width, 48), nn.SiLU(), nn.Linear(48, 3))
            nn.init.zeros_(net[-1].bias)
            nn.init.zeros_(net[-1].weight)
            return net
        self.critic = value_net(dim)
        self.prefix = value_net(dim+9+32)

    def forward(self, states):
        def batch(name):
            return torch.from_numpy(np.stack([getattr(s, name) for s in states]))

        n = len(states)
        valid = torch.tensor([s.valid for s in states])
        history = batch("history").permute(0, 2, 3, 1, 4).reshape(-1, 24, 2)
        seq, _ = self.temporal(history)
        last = (valid-1).clamp_min(0).repeat_interleave(32*8)
        temporal = seq[torch.arange(len(seq)), last].reshape(n, 32, 8, 8)
        temporal = temporal * (valid > 0)[:, None, None, None]
        link = torch.stack([self.bandwidth.expand(n, -1), batch("links")], -1)
        edges = torch.einsum("ijl,bld->bijd", self.paths, self.edge(link))
        hosts = self.node(torch.cat([batch("nodes"), temporal.mean(2)], -1))
        hosts = self.network(hosts + self.role.weight, edges)
        stages = self.stage(torch.cat([self.spec.expand(n, -1, -1), batch("work"),
                                       temporal.mean(1)[:, self.service]], -1))
        stages = self.chain(stages + self.identity(self.service), self.direction, self.adjacent)
        x = self.pair(torch.cat([hosts[:, None].expand(-1, 22, -1, -1),
                                 stages[:, :, None].expand(-1, -1, 32, -1),
                                 temporal.transpose(1, 2)[:, self.service],
                                 batch("previous")[..., None],
                                 (valid.float()/24)[:, None, None, None].expand(-1, 22, 32, 1)], -1))
        return x, self.critic(x.mean((1, 2)).detach())

    def decode(self, x, layout, protected, caps, traffic, phase):
        # No candidate sees an execution result. Layout and protected are
        # snapshots from completed parallel draws, never the current draw.
        placed = layout.float()
        column = (x*placed[..., None]).sum(1, keepdim=True)
        row = (x*placed[..., None]).sum(2, keepdim=True)
        occupancy = (protected.float().transpose(1, 2) @ self.traffic.need.float()) / caps.float()
        extra = torch.cat([placed[..., None], protected.float()[..., None],
                           occupancy[:, None].expand(-1, 22, -1, -1),
                           torch.full_like(placed[..., None], phase/2)], -1)
        features = self.traffic.features(traffic, layout)
        return self.context(torch.cat([x, column.expand_as(x), row.expand_as(x), extra, features], -1))

    def baseline(self, h, kind, count, available, outcomes):
        indicator = h.new_zeros(*h.shape[:2], 7)
        indicator[..., kind] = 1
        # Conditional independence within a draw permits using all other
        # simultaneous choices, but never this choice or a downstream repair.
        others = (1-torch.eye(h.shape[1])) @ outcomes.detach()
        inputs = torch.cat([h.detach(), indicator, count[..., None].float()/22,
                            available[..., None].float().log1p()/4, others/8], -1)
        return self.prefix(inputs)

    @torch.no_grad()
    def act(self, obs, valid, frame):
        from .distribution import sample
        return sample(self, [State.read(obs, valid, frame)], None)[0][0]
