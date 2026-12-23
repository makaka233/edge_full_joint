"""State-conditioned graph policy. Input: the public observation and resource frame."""
from dataclasses import dataclass
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


@dataclass
class State:
    demand: np.ndarray
    previous: np.ndarray
    nodes: np.ndarray
    links: np.ndarray
    work: np.ndarray
    caps: np.ndarray
    valid: int

    @classmethod
    def read(cls, obs, valid, frame):
        if obs.shape != (13160,) or frame.shape != (157,) or not 0 <= valid <= 24:
            raise ValueError("invalid observation")
        # Newest first. Missing bins are distinguished from a measured zero.
        history = []
        for start in (0, 7016):
            x = obs[start:start+6144].reshape(24, 32, 8)[:valid]
            for width in (4, 8, 24):
                history.append(np.log1p(x[:width].mean(0).T) if valid else np.zeros((8, 32)))
        history.append(np.full((8, 32), valid/24))
        old = obs[6144:6848].reshape(22, 32) if valid else np.zeros((22, 32))
        caps = frame[32:96].reshape(2, 32).T
        if not np.array_equal(caps, caps.astype(int)) or (caps <= 0).any():
            raise ValueError("invalid capacity")
        nodes = np.column_stack((frame[:32]/25, caps/[32, 400],
                                 np.log1p(obs[6848:6912].reshape(2, 32).T)))
        arrays = (np.stack(history, -1), old, nodes, np.log1p(obs[6912:7016]),
                  frame[112:156].reshape(2, 22).T/[1, 100])
        if not all(np.isfinite(v).all() for v in arrays):
            raise ValueError("invalid visible feature")
        return cls(*(v.astype(np.float32) for v in arrays), caps.astype(int), valid)


class Attention(nn.Module):
    """GATv2 attention on directed edges, including edge features in the messages."""
    def __init__(self, dim, edge):
        super().__init__()
        self.dst = nn.Linear(dim, dim)
        self.src = nn.Linear(dim, dim, bias=False)
        self.edge = nn.Linear(edge, dim, bias=False)
        self.weight = nn.Linear(dim, 1, bias=False)
        self.value = nn.Linear(dim, dim)
        self.norm = nn.LayerNorm(dim)

    def forward(self, x, features, allowed=None):
        e = self.edge(features)
        h = self.dst(x).unsqueeze(2) + self.src(x).unsqueeze(1) + e
        score = self.weight(F.leaky_relu(h, .2))
        if allowed is not None:
            score = score.masked_fill(~allowed[None, :, :, None], -torch.inf)
        v = self.value(x).unsqueeze(1) + e
        return self.norm(x + (score.softmax(2)*v).sum(2))


class AgentD(nn.Module):
    """Emit the parameters of a joint distribution, without evaluating candidate layouts."""
    def __init__(self, catalog, routes, seed, dim=24, temperature=0.30):
        super().__init__()
        if temperature <= 0:
            raise ValueError("temperature must be positive")
        self.temperature = temperature
        torch.manual_seed(seed)
        stage = catalog.stages
        self.need = stage[:, 6:].astype(np.int64)
        service = stage[:, 0].astype(int)
        self.register_buffer("service", torch.from_numpy(service).long())
        self.register_buffer("spec", torch.tensor(stage[:, [1, 2, 6, 7]]/[2, 3, 24, 328],
                                                 dtype=torch.float32))
        # Receiver first, then source.
        incidence = routes.transpose(1, 0, 2).copy()
        self.register_buffer("paths", torch.tensor(incidence, dtype=torch.float32))
        self.register_buffer("duration", torch.tensor(incidence @ (100/catalog.links[:, 2]),
                                                     dtype=torch.float32))
        # For two routes from the same source, the sum of shared reciprocal
        # capacities measures how much of their transmission time is coupled.
        scaled = routes * np.sqrt(1000/catalog.links[:, 2])
        outgoing = scaled @ scaled.transpose(0, 2, 1)
        incoming = scaled.transpose(1, 0, 2) @ scaled.transpose(1, 2, 0)
        self.register_buffer("common", torch.tensor(np.stack((outgoing, incoming)),
                                                    dtype=torch.float32))
        diff = stage[None, :, 1] - stage[:, None, 1]
        linked = (service[:, None] == service[None, :]) & (abs(diff) <= 1)
        self.register_buffer("linked", torch.from_numpy(linked))
        self.register_buffer("direction", torch.tensor(diff[..., None], dtype=torch.float32))
        self.node_embed = nn.Linear(5, dim)
        self.stage_embed = nn.Linear(6, dim)
        self.service_embed = nn.Embedding(8, dim)
        self.physical = Attention(dim, 3)
        self.chain = Attention(dim, 1)
        self.access = nn.Sequential(nn.Linear(7, dim), nn.SiLU(), nn.Linear(dim, dim))
        self.pair = nn.Sequential(nn.Linear(4*dim+2, 32), nn.SiLU(), nn.Linear(32, 16),
                                  nn.LayerNorm(16))
        self.place = nn.Linear(16, 20)
        self.finish = nn.Linear(16, 4)
        self.coexist = nn.Linear(16, 8, bias=False)
        self.peer = nn.Linear(16, 8, bias=False)
        for layer in (self.place, self.finish, self.peer):
            nn.init.normal_(layer.weight, std=.025)
            if layer.bias is not None:
                nn.init.zeros_(layer.bias)
        # A neutral order in the absence of history. Coefficients learn how
        # observed load affects competition for limited placement capacity.
        self.priority = nn.Linear(5, 1, bias=False)
        nn.init.zeros_(self.priority.weight)
        self.adjacent = nn.Linear(16, 2)
        nn.init.zeros_(self.adjacent.weight)
        nn.init.zeros_(self.adjacent.bias)

    def urgency(self, states):
        signals = torch.from_numpy(np.stack([s.demand for s in states]))
        rates = signals[..., :3].expm1().sum(2)[:, self.service]/16
        rates = rates-rates.mean(1, keepdim=True)
        work = torch.from_numpy(np.stack([s.work for s in states]))
        h = torch.cat((rates, rates[:, :, :1]*work), 2)
        return 5*torch.tanh(self.priority(h).squeeze(-1))

    def forward(self, states):
        def batch(field):
            return torch.from_numpy(np.stack([getattr(s, field) for s in states]))
        n = len(states)
        queue = batch("links") @ self.paths.flatten(0, 1).T
        path = torch.stack((self.duration.expand(n, -1, -1)*10, self.paths.sum(-1).expand(n, -1, -1)/4,
                            queue.view(n, 32, 32)), -1)
        node = self.physical(self.node_embed(batch("nodes")), path)
        work = batch("work")
        spec = torch.cat((self.spec.expand(n, -1, -1), work), -1)
        stages = self.stage_embed(spec) + self.service_embed(self.service)
        stages = self.chain(stages, self.direction, self.linked)
        history = self.access(batch("demand"))[:, self.service]
        incoming = torch.einsum("ij,bsjd->bsid", self.duration, history)/32
        f = torch.cat((node[:, None].expand(-1, 22, -1, -1),
                       stages[:, :, None].expand(-1, -1, 32, -1), history, incoming,
                       batch("previous")[..., None], work[:, :, None, :1]/batch("nodes")[:, None, :, :1]), -1)
        z = self.pair(f)
        pool = z.mean(2)
        together = torch.tanh(self.coexist(pool) @ self.peer(pool).transpose(1, 2))
        return torch.cat((self.place(z), self.adjacent(z)), -1), self.finish(pool), together

    def act(self, obs, valid, frame, key):
        from .distribution import sample
        return sample(self, [State.read(obs, valid, frame)], [key])[0][0]
