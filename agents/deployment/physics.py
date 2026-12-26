"""Physical tokens, unrestricted dense relations and causal conditional readout.

Only use measurements available immediately before the action. Resource order
matches agentd173_feedback. Prefix tensors use generation order on their first
axis and original stage-major identity on the final axis.
"""
import math
from typing import NamedTuple

import torch
from torch import nn
from torch.nn.functional import silu

N, R, H, D = 704, 3296, 4, 64
SPLITS = (704, 2288, 136, 168)


def tensor(x):
    return torch.as_tensor(x, dtype=torch.float32)


def feedback_units():
    # Fixed linear units, never computed from a sampled action or trajectory.
    return torch.repeat_interleave(tensor([1e4, 1e6, 7200., 7200.]), torch.tensor(SPLITS))


class Encoded(NamedTuple):
    elements: torch.Tensor
    resources: torch.Tensor
    relations: torch.Tensor
    needs: torch.Tensor
    caps: torch.Tensor


class PhysicalEncoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.node = nn.Embedding(32, 12)
        self.business = nn.Embedding(8, 12)
        self.stage = nn.Embedding(22, D)
        self.link = nn.Embedding(104, D)
        self.role = nn.Embedding(7, D)
        self.temporal = nn.Sequential(nn.Linear(48, 32), nn.SiLU(), nn.Linear(32, 16))
        self.node_attr = nn.Linear(5 + 12 + 32, D)
        self.route = nn.Linear(104, 16, bias=False)
        self.origins = nn.Parameter(torch.randn(32, 16) / math.sqrt(32))
        self.edge_attr = nn.Linear(26, D)
        self.stage_attr = nn.Linear(10 + 12, D)
        self.chain = nn.Linear(2 * D, D, bias=False)
        self.previous = nn.Linear(1, D, bias=False)
        self.physical = nn.Linear(1, D, bias=False)
        self.period = nn.Linear(1, D)
        self.norm = nn.LayerNorm(D)
        self.history_query = nn.Linear(D, D)
        self.history_key = nn.Linear(D, D)
        self.history_value = nn.Linear(D, D)
        self.fuse = nn.Sequential(nn.Linear(D, D), nn.SiLU(), nn.Linear(D, D))
        self.register_buffer("units", feedback_units())
        for embedding in [self.node, self.business, self.stage, self.link, self.role]:
            nn.init.normal_(embedding.weight, std=.15)

    def forward(self, obs):
        # No loss of a time bin. Zeros in missing bins have their own validity flag.
        raw = tensor(obs["history"]).reshape(24, 256).T
        valid = tensor(obs["valid"]).expand(256, 24)
        history = torch.cat((raw, self.temporal(torch.cat((raw, valid), 1)),
                             self.node.weight.repeat_interleave(8, 0),
                             self.business.weight.repeat(32, 1)), 1)
        catalog = tensor(obs["stages"])
        svc = catalog[:, 0].long()
        attrs = torch.cat((catalog / tensor([8, 3, 3, 1, 100, 100, 24, 384]),
                           tensor(obs["alpha"])[svc, None], tensor(obs["beta"])[svc, None],
                           self.business(svc)), 1)
        st = self.stage_attr(attrs) + self.stage.weight
        upstream = st.roll(1, 0) * (catalog[:, 1:2] > 0)
        downstream = st.roll(-1, 0) * (catalog[:, 1:2] + 1 < catalog[:, 2:3])
        st = st + self.chain(torch.cat((upstream, downstream), 1))

        nodes, links = tensor(obs["nodes"]), tensor(obs["links"])
        cpu, flight, link_work = (tensor(obs["residual"]).log1p() / 10).split([32, 32, 104])
        paths = self.route(tensor(obs["routes"]))
        incoming = torch.einsum("ijc,ic->jc", paths, self.origins)
        outgoing = torch.einsum("ijc,jc->ic", paths, self.origins)
        nd = self.node_attr(torch.cat((nodes / tensor([100, 32, 512]), cpu[:, None],
                                      flight[:, None], self.node.weight, incoming, outgoing), 1))
        edge = self.edge_attr(torch.cat((self.node(links[:, 0].long()), self.node(links[:, 1].long()),
                                        links[:, 2:].log1p() / 10, link_work[:, None]), 1))
        edge = edge + self.link.weight
        elem = (st[:, None] + nd[None, :] +
                self.previous(tensor(obs["previous"]).unsqueeze(-1))).reshape(N, D)
        stage_link = (st[:, None] + edge[None, :]).reshape(2288, D)
        parts = (elem, stage_link, nd, edge, nd, nd, edge)
        mem = torch.cat([v + self.role.weight[i] for i, v in enumerate(parts)])
        mem = mem + self.physical((tensor(obs["prior_feedback"]) / self.units).asinh()[:, None])
        tok = self.norm(torch.cat((elem, mem)) + self.period(tensor([obs["t"] / 168.])))
        # Every entity sees all 256 histories, including unpooled raw values.
        attn = (self.history_query(tok) @ self.history_key(history).T / 8.).softmax(-1)
        tok = tok + self.fuse(attn @ (history + self.history_value(history)))
        return tok[:N], tok[N:], catalog[:, -2:], nodes[:, 1:]


class Physics(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = PhysicalEncoder()
        self.q, self.k = nn.Linear(D, D), nn.Linear(D, D)
        self.bias = nn.Parameter(.1 * torch.randn(H, R))
        self.read_bias = nn.Parameter(.1 * torch.randn(H, R))
        self.zero = nn.Parameter(.2 * torch.randn(H, R) - .3)
        self.one = nn.Parameter(.2 * torch.randn(H, R) + .3)
        self.raw = nn.Parameter(.2 * torch.randn(H, N))
        self.wm = nn.Parameter(.15 * torch.randn(H, R))
        self.wd = nn.Parameter(.15 * torch.randn(H, R))

    def encode(self, obs, order):
        e, r, needs, caps = self.encoder(obs)
        e = e[order]
        q = self.q(e).view(N, H, 16).transpose(0, 1)
        k = self.k(r).view(R, H, 16).permute(1, 2, 0)
        # Deliberately no locality mask, top-k or normalization over resources.
        G = torch.tanh(torch.bmm(q, k) / 4. + self.bias[:, None, :])
        return Encoded(e, r, G.transpose(0, 1).contiguous(), needs, caps)

    def read(self, relation, c0, c1, prefix):
        v = relation + self.zero * c0 + self.one * c1 + self.read_bias
        # Raw three-state direct path in addition to all-to-all interactions.
        v[..., :N] = v[..., :N] + self.raw * prefix.unsqueeze(-2)
        v = silu(v)
        return (v * self.wm).sum(-2), (v * self.wd).sum(-2)

    def replay(self, enc, order, bits, selected):
        mask = (torch.arange(N)[None] < selected[:, None]).float()
        prefix = torch.zeros(len(selected), N)
        prefix[:, order] = mask * (bits * 2 - 1)
        weight = mask * selected.clamp_min(1).float().rsqrt()[:, None]
        flat = enc.relations.flatten(1)
        # The selected positions backpropagate into ALL earlier rows.
        c0 = ((weight * (1 - bits)) @ flat).view(-1, H, R)
        c1 = ((weight * bits) @ flat).view(-1, H, R)
        return (*self.read(enc.relations[selected], c0, c1, prefix), prefix)
