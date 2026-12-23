"""Directed resource and service attention for the graph policy."""
import torch
from torch import nn
from torch.nn import functional as F


class GraphAttention(nn.Module):
    """GATv2. Each ordered pair is [receiver, sender]."""
    def __init__(self, width, edge_dim):
        super().__init__()
        self.sender = nn.Linear(width, width, bias=False)
        self.receiver = nn.Linear(width, width)
        self.relation = nn.Linear(edge_dim, width, bias=False)
        self.message = nn.Linear(width, width)
        self.score = nn.Linear(width, 1, bias=False)
        self.norm = nn.LayerNorm(width)

    def forward(self, x, edge, allowed=None):
        rel = self.relation(edge)
        joint = self.receiver(x)[:, :, None] + self.sender(x)[:, None] + rel
        scores = self.score(F.leaky_relu(joint, .2))
        if allowed is not None:
            scores = scores.masked_fill(~allowed[None, :, :, None], -torch.inf)
        update = (scores.softmax(2)*(self.message(x)[:, None]+rel)).sum(2)
        return self.norm(x+update)


class Routing(nn.Module):
    """Learn which ingress and inter-stage traffic influences each destination."""
    def __init__(self, routes, bandwidth, width):
        super().__init__()
        p = torch.tensor(routes, dtype=torch.float32)
        self.register_buffer("routes", p)
        self.register_buffer("seconds", p @ torch.as_tensor(bandwidth, dtype=torch.float32).reciprocal())
        self.physical = GraphAttention(width, 3)
        self.encoder = nn.Sequential(nn.Linear(6, width), nn.SiLU(), nn.Linear(width, width))

    def forward(self, hosts, links, ingress):
        # [batch, source, destination]. Preserve direction and previous load.
        work = torch.einsum("ijl,bl->bij", self.routes, links)
        times = self.seconds.expand_as(work)
        paths = torch.stack([times*100, work, work.transpose(1,2)], -1)
        h = self.physical(hosts, paths.transpose(1, 2))
        demand = ingress / (1 + ingress.sum(-1, keepdim=True))
        distances = torch.cat([paths, paths.transpose(1, 2)], -1)
        spatial = torch.einsum("bsi,bijd->bsjd", demand, self.encoder(distances))
        return h, spatial, paths
