"""Independent REBUILD174 physical predictor and state value function.

All tensors use original stage and resource IDs. A prefix contains decisions
only; the real suffix and its outcomes are labels, never model inputs.
"""
from functools import lru_cache

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


WIDTH = 160
S, N, E, R, D = 22, 32, 104, 136, 16
# Arrival counts, Mbit, busy seconds, pending seconds, visit-seconds.
_UNITS = ((704, 1e4), (2288, 1e4), (136, 7200.), (168, 1.), (3024, 1e3))


def scales():
    return torch.cat([torch.full((n,), u, dtype=torch.float32) for n, u in _UNITS])


@lru_cache(maxsize=4)
def _routes(data):
    # One immutable incidence table for every replay slot using this topology.
    return torch.from_numpy(np.frombuffer(data, dtype=np.uint8).reshape(1024, E).T.copy())


def pack(obs, previous_feedback, variant='F'):
    """Pack an unbatched boundary. Input feedback is strictly pre-decision."""
    if variant not in ('F', 'S', 'L', 'J'):
        raise ValueError(variant)
    low = variant == 'L'
    h = np.array(obs['history'], np.float32, copy=True).reshape(24, N, 8)
    valid = np.array(obs['valid'], dtype=bool)
    h[~valid] = 0.
    if variant == 'S':
        older = np.flatnonzero(valid & (np.arange(24) > 0))
        if older.size:
            h[older] = h[older].mean(axis=0)
    if low:
        h[:] = h[valid].mean() if valid.any() else 0.
        h[~valid] = 0.
    def field(key):
        x = torch.tensor(obs[key], dtype=torch.float32)
        return torch.zeros_like(x) if low else x

    nodes = torch.tensor(obs['nodes'], dtype=torch.float32)
    if low:
        nodes[:, 1:] = 0.
    route = np.asarray(obs['routes'], dtype=np.uint8)
    feedback = torch.tensor(previous_feedback, dtype=torch.float32).reshape(3296)
    if low:
        route = np.zeros_like(route)
        feedback.zero_()
    return dict(
        h=torch.from_numpy(h.transpose(1, 2, 0).copy()),
        valid=torch.tensor(valid, dtype=torch.float32),
        previous=field('previous'), residual=field('residual'), nodes=nodes,
        stages=field('stages'), links=field('links'), routes=_routes(route.tobytes()),
        alpha=field('alpha'), beta=field('beta'), feedback=feedback,
        t=torch.tensor(0. if low else float(obs['t']), dtype=torch.float32),
        detail=torch.tensor(float(not low), dtype=torch.float32),
        joint=torch.tensor(float(variant != 'J'), dtype=torch.float32),
    )


def _mlp(n, mid, out):
    return nn.Sequential(nn.Linear(n, mid), nn.SiLU(), nn.Linear(mid, out), nn.LayerNorm(out))


def _rows(x, idx):
    return x.gather(1, idx[..., None].expand(-1, -1, x.shape[-1]))


class _Mix(nn.Module):
    """Two unmasked, directed message matrices, shared across all prefixes."""

    def __init__(self, n):
        super().__init__()
        self.qk = nn.Linear(64, 4 * 32)
        self.bias = nn.Parameter(torch.zeros(2, n, n))

    def forward(self, x):
        q1, k1, q2, k2 = self.qk(x).chunk(4, dim=-1)
        return tuple(torch.softmax(q @ k.transpose(1, 2) * (32 ** -.5) + b, dim=2)
                     for q, k, b in ((q1, k1, self.bias[0]), (q2, k2, self.bias[1])))


class _Context(nn.Module):
    """A static 22 by 136 grid. No site is removed from the competition graph."""

    def __init__(self):
        super().__init__()
        # History contains every service and lag plus a separate missing-bin mask.
        self.history = _mlp(24 * 9, 384, 128)
        self.stage = _mlp(22 + 8 + 7 + 2, 128, 64)
        self.chain = _mlp(3 * 64, 192, 64)
        self.node = _mlp(128 + 32 + 3 + 2 + 3 + 1, 192, 64)
        self.route = nn.Linear(1024, 96, bias=False)
        self.edge = _mlp(128 + 104 + 96 + 4, 192, 64)
        self.sm = _Mix(S)
        self.rm = _Mix(R)
        self.ss = nn.Linear(64, 48)
        self.rs = nn.Linear(64, 48)
        self.local = nn.Linear(24 + 2, 48)
        self.traffic = nn.Linear(1, 48)
        self.token = nn.Sequential(nn.SiLU(), nn.Linear(48, D), nn.LayerNorm(D))
        self.register_buffer('units', scales(), persistent=False)
        for n in (S, N, E, 8):
            self.register_buffer(f'ids{n}', torch.eye(n), persistent=False)

    def forward(self, o):
        h = o['h']
        B = len(h)
        detail = o['detail'].view(B, 1, 1)
        history = self.history(torch.cat((torch.log1p(h).flatten(2),
                                          o['valid'][:, None].expand(-1, N, -1)), -1))
        s = o['stages']
        service = s[..., 0].long()
        alpha = o['alpha'].gather(1, service)
        beta = o['beta'].gather(1, service)
        stage = self.stage(torch.cat((self.ids22 * detail, self.ids8[service] * detail,
                                      torch.log1p(s[..., 1:]), alpha[..., None],
                                      beta[..., None]), -1))
        up = stage.roll(1, 1) * (s[..., 1:2] > 0)
        down = stage.roll(-1, 1) * (s[..., 1:2] + 1 < s[..., 2:3])
        stage = stage + self.chain(torch.cat((up, stage, down), -1))
        prev = torch.log1p(o['feedback'] / self.units[:3296])
        fleet = torch.log1p(o['residual'])
        def cpu_res(y):
            return y[:, :64].view(B, 2, N).transpose(1, 2)

        node = self.node(torch.cat((history, self.ids32 * detail,
                                    torch.log1p(o['nodes']), cpu_res(fleet),
                                    cpu_res(prev[:, 3128:]), prev[:, 2992:3024, None],
                                    torch.log1p(o['t'])[:, None, None].expand(-1, N, 1)), -1))
        link = o['links']
        edge = self.edge(torch.cat((_rows(node, link[..., 0].long()) * detail,
                                    _rows(node, link[..., 1].long()) * detail,
                                    self.ids104 * detail, self.route(o['routes'].to(h.dtype)),
                                    torch.log1p(link[..., 2:]), fleet[:, 64:, None],
                                    prev[:, 3024:3128, None], prev[:, 3192:, None]), -1))
        resource = torch.cat((node, edge), 1)
        # Ordered per-stage lags also bypass the mixed history embedding.
        lags = h.transpose(1, 2).gather(1, service[:, :, None, None].expand(-1, -1, N, 24))
        cpu = self.local(torch.cat((torch.log1p(lags), o['previous'][..., None],
                                    prev[:, :704].reshape(B, S, N, 1)), -1))
        wire = self.traffic(prev[:, 704:2992].reshape(B, S, E, 1))
        base = self.token(self.ss(stage)[:, :, None] + self.rs(resource)[:, None]
                          + torch.cat((cpu, wire), 2))
        s0, s1 = self.sm(stage)
        r0, r1 = self.rm(resource)
        return dict(base=base, s0=s0, s1=s1, r0=r0, r1=r1, joint=o['joint'])


class _Round(nn.Module):
    def __init__(self):
        super().__init__()
        self.update = nn.Sequential(nn.Linear(3 * D, 2 * D), nn.SiLU(), nn.Linear(2 * D, D))

    def forward(self, z, stages, resources):
        B = len(z)
        along_chain = torch.bmm(stages, z.flatten(2)).view_as(z)
        columns = z.transpose(1, 2).reshape(B, R, S * D)
        along_grid = torch.bmm(resources, columns).view(B, R, S, D).transpose(1, 2)
        return z + self.update(torch.cat((z, along_chain, along_grid), dim=-1))


class Physical(nn.Module):
    """Predict physical units for either a complete or an incomplete placement."""

    def __init__(self):
        super().__init__()
        self.context = _Context()
        self.prefix = nn.Embedding(4, D)  # unresolved, rejected, accepted, next site
        self.layers = nn.ModuleList([_Round(), _Round()])
        self.cpu_head = nn.Linear(D, 2)
        self.wire = nn.Linear(D, 2)
        self.queues = nn.Sequential(nn.Linear(S * D, 48), nn.SiLU(), nn.Linear(48, 4))

    def encode(self, batch):
        return self.context(batch)

    def decode(self, enc, x, known, node):
        B = len(x)
        # Never expose undecided bits, even if callers pass the complete label.
        # J ablation removes inter-site prefix knowledge, never the complete labels.
        site_flag = self.context.ids32[node]
        joint = torch.maximum(enc['joint'], known.amin(1))
        known = known * torch.maximum(joint[:, None], site_flag)
        k = known[:, None, :]
        decided = x * k
        current = site_flag * (1 - known)
        tags = (decided + k + 3 * current[:, None]).long()
        base = enc['base']
        z = torch.cat((base[:, :, :N] + self.prefix(tags), base[:, :, N:]), 2)
        for i, layer in enumerate(self.layers):
            z = layer(z, enc[f's{i}'], enc[f'r{i}'])
        nodes, links = z[:, :, :N], z[:, :, N:]
        dispatch, compute = F.softplus(self.cpu_head(nodes)).unbind(-1)
        mbit, transmission = F.softplus(self.wire(links)).unbind(-1)
        # New dispatch is impossible at a known absent replica. Old requests
        # already pinned to it can still consume real CPU and link time.
        dispatch = dispatch * (1 - k + decided)
        resource = self.queues(z.transpose(1, 2).reshape(B, R, S * D))
        busy = torch.sigmoid(resource[..., 0])
        pending, inflight, radio = F.softplus(resource[..., 1:]).unbind(-1)
        units = torch.cat((dispatch.flatten(1), mbit.flatten(1), busy, pending[:, :N],
                           inflight[:, :N], pending[:, N:], compute.flatten(1),
                           transmission.flatten(1), radio[:, :N]), dim=-1)
        # Keep all stage-specific dwell coordinates, followed by the supervised
        # target-site token, its predicted load, and exact prefix statistics.
        ids = node.view(B, 1, 1).expand(B, S, 1)
        site = nodes.gather(2, ids[..., None].expand(B, S, 1, D)).squeeze(2)
        values = torch.stack((busy, pending, inflight, radio), -1)
        resource_at_site = _rows(values, node[:, None]).expand(-1, S, -1)
        feat = torch.cat((compute, transmission, site, resource_at_site,
                          dispatch.gather(2, ids), decided.sum(2, keepdim=True) / N,
                          k.mean(2, keepdim=True).expand(-1, S, -1),
                          k.expand(-1, S, -1).gather(2, ids)), -1)
        return units * self.context.units, feat


class Critic(nn.Module):
    """Independent, pre-action value network in the trainer's cost units."""

    def __init__(self):
        super().__init__()
        self.context = _Context()
        self.layers = nn.ModuleList([_Round(), _Round()])
        self.select = nn.Linear(D, 1)
        self.readout = nn.Sequential(nn.Linear(S * R + 168, 16), nn.SiLU(),
                                     nn.Linear(16, 1), nn.Softplus())

    def forward(self, batch):
        enc = self.context(batch)
        z = enc['base']
        for i, layer in enumerate(self.layers):
            z = layer(z, enc[f's{i}'], enc[f'r{i}'])
        costs = self.select(z).flatten(1)
        return self.readout(torch.cat((costs, torch.log1p(batch['residual'])), dim=1)).squeeze(-1)
