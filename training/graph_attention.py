"""Agent-D graph encoder and hierarchical policy heads. No engine or reward calls."""
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


def state(obs, valid, frame, period):
    """Only visible information, oldest valid window first."""
    h = np.stack([obs[i:i+6144].reshape(24, 32, 8)[:valid][::-1]
                  for i in (0, 7016)], -1)
    hist = np.log1p(np.maximum(h, 0))
    hist[..., 1] /= 10
    old = obs[6144:6848].reshape(22, 32) if period else np.zeros((22, 32))
    cpu = np.log1p(np.maximum(obs[6848:6912], 0)).reshape(2, 32).T/10
    node = np.column_stack((frame[:96].reshape(3, 32).T/[30, 40, 640], cpu))
    work = frame[112:156].reshape(2, 22).T/[1, 100]
    link = np.log1p(np.maximum(0, obs[6912:7016]))
    clock = np.array([float(period > 0), valid/24, period/168])
    arrays = hist, old, node, work, link, clock
    assert all(np.isfinite(a).all() for a in arrays)
    return tuple(torch.as_tensor(a) for a in arrays)


class Attention(nn.Module):
    """Two heads. Query axis i and sender axis j. Optional edge features."""
    def __init__(self, dot, edges=0):
        super().__init__()
        self.dot = dot
        self.qkv = nn.Linear(16, 24)
        self.edge = nn.Linear(edges, 8, bias=False) if edges else None
        self.a = nn.Parameter(torch.randn(2, 4)*.5)
        self.out = nn.Linear(8, 16)

    def forward(self, x, legal, edges=None):
        q, k, v = self.qkv(x).view(*x.shape[:2], 3, 2, 4).unbind(2)
        e = self.edge(edges).unflatten(-1, (2, 4)) if edges is not None else 0.
        q, k = q[:, :, None], k[:, None]
        if self.dot:
            scores = (q*k).sum(-1)/2
            if self.edge is not None:
                scores = scores+(e*self.a).sum(-1)
        else:
            scores = (F.leaky_relu(q+k+e, .2)*self.a).sum(-1)
        # Some physical nodes have no active candidates. No dummy sender.
        m = legal[:, None, :, None]
        weights = scores.masked_fill(~m, -1e10).softmax(2)*m
        z = weights.unsqueeze(-1)*(v[:, None]+e)
        return self.out(z.sum(2).flatten(-2))*legal.any(1)[:, None, None]


class Actor(nn.Module):
    def __init__(self, cat, routes, kind):
        super().__init__()
        self.kind = kind
        s = cat.stages
        self.tag = torch.tensor(s[:, 0], dtype=torch.long)
        self.first = torch.tensor(s[:, 1] == 0)
        self.last = torch.tensor(s[:, 1] == s[:, 2]-1)
        self.stage = torch.tensor(s[:, [1, 2, 6, 7]]/[2, 3, 24, 384])
        self.route = torch.tensor(routes.reshape(1024, 104))
        self.inverse = torch.tensor(1000/cat.links[:, 2])
        self.history = nn.GRU(2, 8)
        self.business = nn.Embedding(8, 4)
        self.local = nn.Linear(8+4+4+2+5+1+3, 16)
        self.access = nn.Linear(8, 1)
        self.proposal = nn.Linear(16, 2)
        self.relation = nn.Linear(6+2+3, 16)
        self.chain = nn.Linear(32, 16)
        self.host = Attention(kind == "dot", 3)
        self.compete = Attention(kind == "dot")
        self.norm = nn.LayerNorm(16)
        self.ff = nn.Sequential(nn.Linear(16, 32), nn.GELU(), nn.Linear(32, 16))
        self.final = nn.LayerNorm(16)
        self.read = nn.Linear(16, 2)
        self.gate = nn.Linear(16, 2)

    def encode(self, inputs):
        hist, old, node, work, link, clock = inputs
        h = (self.history(hist.reshape(len(hist), 256, 2))[1].view(32, 8, 8)
             if len(hist) else hist.new_zeros(32, 8, 8))
        h = h[:, self.tag].transpose(0, 1)
        rows = torch.cat((self.stage, self.business(self.tag), work), -1)
        x = torch.cat((h, rows[:, None].expand(-1, 32, -1), node.expand(22, -1, -1),
                       old[:, :, None], clock.expand(22, 32, -1)), -1)
        path = (self.route @ torch.stack((torch.ones_like(link)/6, self.inverse, link), 1))
        return self.local(x).tanh(), self.access(h).squeeze(-1).softmax(1), path.view(32, 32, 3), work

    def shared(self, flow, incidence):
        # Exclude the transition's own alternatives. This is candidate
        # overlap, never a prediction of the scheduler's selected routes.
        load = flow.flatten(1) @ incidence
        return ((load.sum(0)-load) @ incidence.T).view(22, 32, 32)

    def forward(self, encoded, active, width, incidence=None):
        x, access, path, work = encoded
        side = torch.arange(32).remainder(width).ge(width//2).double()*2-1
        flags = torch.stack((active.double(), side.expand_as(active),
                             torch.full_like(x[..., 0], width/32)), -1)
        # Two provisional destination distributions, before drawing this layer.
        p = self.proposal(x).permute(2, 0, 1)
        p = (p+torch.stack((-side, side))[:, None]*.5).masked_fill(~active, -torch.inf).softmax(2)
        source = torch.where(self.first[None, :, None], access, p.roll(1, 1))
        overlap = []
        for a, b in zip(source, p):
            flow = a[:, :, None]*b[:, None, :]*work[:, 1, None, None]
            z = self.shared(flow, self.route if incidence is None else incidence)
            overlap.append((a[:, :, None]*z).sum(1).log1p())
        if self.kind == "cut":
            overlap = [t*0 for t in overlap]
        src, dest = source.mean(0), p.mean(0)
        incoming = (src @ path.flatten(1)).view(22, 32, 3)
        outgoing = (dest.roll(-1, 0) @ path.transpose(0, 1).flatten(1)).view(22, 32, 3)
        outgoing = outgoing*(~self.last)[:, None, None]
        relations = torch.cat((flags, incoming, outgoing, torch.stack(overlap, -1)), -1)
        y = x+self.relation(relations)
        pool = (y*dest[..., None]).sum(1)
        adjacent = torch.cat((pool.roll(1, 0)*(~self.first[:, None]),
                              pool.roll(-1, 0)*(~self.last[:, None])), -1)
        y = y+self.chain(adjacent)[:, None]
        h = self.host(y, active, path.transpose(0, 1))
        c = self.compete(y.transpose(0, 1), active.T).transpose(0, 1)
        z = self.norm(y+h+c)
        z = self.final(z+self.ff(z))
        # Bounded logits keep exact capacity sums representable in float64.
        return (2*(self.read(z)/2).tanh()).permute(2, 0, 1), self.gate(z[active].mean(0))
