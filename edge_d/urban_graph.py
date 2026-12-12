"""Urban D. Two graph encoders, self/cross attention and one binary action.

CPU research policy, independent of the formal P8 networks and checkpoints.
The caller provides only completed-window resource and demand histories.
"""
from __future__ import annotations

from dataclasses import dataclass
import numpy as np
import torch
from torch import nn

from .graph_action import FeasibleHead, Proposal


@dataclass(frozen=True)
class Graph:
    vertices: torch.Tensor
    endpoints: torch.Tensor  # [2, directed edges], sender then receiver
    attributes: torch.Tensor


@dataclass(frozen=True)
class Observation:
    stages: Graph
    hosts: Graph
    pairs: torch.Tensor
    constraints: FeasibleHead


def _graph(features, endpoints, attributes):
    return Graph(torch.as_tensor(features, dtype=torch.float32),
                 torch.as_tensor(endpoints, dtype=torch.long).T.contiguous(),
                 torch.as_tensor(attributes, dtype=torch.float32))


def observe(hw, *, counts, utilization, old) -> Observation:
    """[time, AP, service] counts and [time, CPU + links + AP] served fractions."""
    counts, utilization = np.asarray(counts), np.asarray(utilization)
    p = len(counts)
    if (counts.shape != (p, 32, 10) or utilization.shape != (p, 168)
            or counts.dtype.kind not in 'iu' or (counts < 0).any()
            or not np.all((utilization >= -1e-9) & (utilization <= 1 + 1e-9))):
        raise ValueError('Invalid completed-window history')
    sizes = np.column_stack((hw['stage_ram_GiB'], hw['stage_ssd_GiB']))
    caps = np.column_stack((hw['ram_GiB'], hw['ssd_GiB']))
    constraints = FeasibleHead(sizes, caps)
    if constraints.shape != (28, 32) or (old is None) != (p == 0):
        raise ValueError('Inconsistent city state or missing installed layout')
    x = np.zeros((28, 32), bool) if old is None else np.asarray(old)
    if x.dtype != bool or x.shape != (28, 32) or (p and not x.any(1).all()) or (x.T @ sizes > caps).any():
        raise ValueError('Invalid installed layout')
    # Temporal statistics, no labels, user-plan forecasts or future windows.
    rate = counts[-1] / 7200 if p else np.zeros((32, 10))
    change = rate - counts[:-1].mean(0) / 7200 if p > 1 else np.zeros_like(rate)
    u = utilization[-1] if p else np.zeros(168)
    lengths = np.full(32, np.log1p(p))
    cpu = np.asarray(hw['cpu_CU_s'], float)
    hosts = np.column_stack((np.log1p(cpu), np.log1p(caps), x.T @ sizes / caps,
                             rate.sum(1), change.sum(1), u[:32], u[136:], lengths))
    edges = np.asarray(hw['edges'], int)
    if edges.shape != (52, 2) or edges.min() < 0 or edges.max() >= 32:
        raise ValueError('Urban network topology')
    links = np.stack((edges, edges[:, ::-1]), axis=1).reshape(104, 2)
    bandwidth = np.repeat(hw['link_Mbps_each_direction'], 2)
    link_features = np.column_stack((np.log1p(bandwidth), u[32:136]))

    chains = hw['services']
    if len(chains) != 10 or sorted(i for chain in chains for i in chain) != list(range(28)):
        raise ValueError('Expected a partition of the 28 stages')
    service = np.empty(28, int)
    dependencies, messages = [], []
    for sid, chain in enumerate(chains):
        service[chain] = sid
        for a, b in zip(chain, chain[1:]):
            payload = hw['output_Mbit'][a]
            if payload != hw['input_Mbit'][b]:
                raise ValueError('Inconsistent inter-stage payload')
            dependencies.extend(((a, b), (b, a)))
            messages.extend(((np.log1p(payload), 1.), (np.log1p(payload), -1.)))
    stages = np.column_stack((np.log1p(hw['work_CU']), np.log1p(sizes),
                              np.log1p(hw['input_Mbit']), np.log1p(hw['output_Mbit']),
                              rate.sum(0)[service], change.sum(0)[service], x.mean(1)))
    seconds = np.asarray(hw['work_by_host_CU']) / cpu
    pair = np.stack((seconds, sizes[:, 0, None] / caps[:, 0],
                     sizes[:, 1, None] / caps[:, 1], rate[:, service].T,
                     change[:, service].T, x), axis=-1)
    return Observation(_graph(stages, dependencies, messages),
                       _graph(hosts, links, link_features),
                       torch.as_tensor(pair, dtype=torch.float32), constraints)


class MessageLayer(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.message = nn.Sequential(nn.Linear(2 * d + 2, d), nn.SiLU(), nn.Linear(d, d))
        self.update = nn.Linear(2 * d, d)
        self.norm = nn.LayerNorm(d)

    def forward(self, h, graph):
        src, dst = graph.endpoints
        messages = self.message(torch.cat((h[src], h[dst], graph.attributes), dim=-1))
        total = torch.zeros_like(h).index_add_(0, dst, messages)
        degree = torch.bincount(dst, minlength=len(h)).clamp_min(1)
        return self.norm(h + self.update(torch.cat((h, total / degree[:, None]), dim=-1)))


class Attention(nn.Module):
    def __init__(self, d, heads):
        super().__init__()
        self.attend = nn.MultiheadAttention(d, heads, dropout=0.)
        self.norm = nn.LayerNorm(d)

    def forward(self, query, context):
        x, _ = self.attend(query, context, context, need_weights=False)
        return self.norm(query + x)


class Encoder(nn.Module):
    def __init__(self, features, d, heads):
        super().__init__()
        self.embed = nn.Linear(features, d)
        self.layers = nn.ModuleList([MessageLayer(d) for _ in range(2)])
        self.global_attention = Attention(d, heads)

    def forward(self, graph):
        h = self.embed(graph.vertices)
        for layer in self.layers:
            h = layer(h, graph)
        return self.global_attention(h, h)


class UrbanGraphPolicy(nn.Module):
    """Each call emits one whole feasible proposal. Only T may decide adoption."""

    def __init__(self, width=64, heads=4):
        super().__init__()
        self.stages = Encoder(8, width, heads)
        self.hosts = Encoder(10, width, heads)
        self.stage_to_host = Attention(width, heads)
        self.host_to_stage = Attention(width, heads)
        self.readout = nn.Sequential(nn.Linear(2 * width + 6, width), nn.SiLU(),
                                     nn.Linear(width, 1))

    def scores(self, state: Observation):
        a, b = self.stages(state.stages), self.hosts(state.hosts)
        u, v = self.stage_to_host(a, b), self.host_to_stage(b, a)
        pair = torch.cat((u[:, None].expand(-1, len(v), -1),
                          v[None].expand(len(u), -1, -1), state.pairs), dim=-1)
        return self.readout(pair).squeeze(-1)

    def forward(self, state: Observation, *, generator=None, sigma=.5) -> Proposal:
        return state.constraints(self.scores(state), generator=generator, sigma=sigma)
