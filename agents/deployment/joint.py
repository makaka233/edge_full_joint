"""REBUILD32 joint graph encoder. All dynamic data belong to one observation."""
import torch
from torch import nn
from torch.nn import functional as F

from .model import layer
from .observation import Inputs, Resources


class PhysicalLayer(nn.Module):
    """Four GATv2 heads and a separate unweighted sum, per direction."""

    def __init__(self):
        super().__init__()
        self.query = nn.Linear(64, 32)
        self.key = nn.Linear(66, 32, bias=False)
        self.vector = nn.Parameter(torch.empty(4, 8))
        nn.init.xavier_uniform_(self.vector)
        self.message = layer(66, 32)
        self.fuse = layer(64 + 4 * 32, 64)

    def forward(self, h, src, dst, edges):
        query = self.query(h)

        def aggregate(sender, receiver):
            x = torch.cat((h[sender], edges), -1)
            z = F.leaky_relu(query[receiver] + self.key(x), .2).view(-1, 4, 8)
            score = (z * self.vector).sum(-1)
            index = receiver[:, None].expand_as(score)
            maximum = score.new_full((len(h), 4), -torch.inf)
            maximum.scatter_reduce_(0, index, score.detach(), "amax")
            numerator = (score - maximum[receiver]).exp()
            denominator = h.new_zeros(len(h), 4).index_add_(0, receiver, numerator)
            alpha = numerator / denominator[receiver]
            msg = self.message(x)
            weighted = (msg.view(-1, 4, 8) * alpha[..., None]).flatten(1)
            return h.new_zeros(len(h), 64).index_add_(0, receiver, torch.cat((weighted, msg), -1))

        incoming = aggregate(src, dst)
        outgoing = aggregate(dst, src)
        return self.fuse(torch.cat((h, incoming, outgoing), -1))


class ChainLayer(nn.Module):
    def __init__(self):
        super().__init__()
        self.upstream = layer(33, 32)
        self.downstream = layer(33, 32)
        self.fuse = layer(96, 32)

    def forward(self, z, pred, succ, data):
        up = self.upstream(torch.cat((z[pred], data), -1))
        down = self.downstream(torch.cat((z[succ], data), -1))
        return self.fuse(torch.cat((z, torch.zeros_like(z).index_add_(0, succ, up),
                                    torch.zeros_like(z).index_add_(0, pred, down)), -1))


class PathAttention(nn.Module):
    """Query and neighbor [dependency, host, feature], paths [query host, other host]."""

    def __init__(self):
        super().__init__()
        self.query = nn.Linear(32, 8)
        self.key = nn.Linear(32, 8, bias=False)
        self.path = nn.Linear(3, 8, bias=False)
        self.score = nn.Linear(8, 1, bias=False)
        self.value = nn.Linear(32, 32)
        self.edge_value = nn.Linear(3, 32, bias=False)

    def forward(self, query, neighbor, paths, allowed):
        z = (self.query(query)[:, :, None, :] + self.key(neighbor)[:, None, :, :]
             + self.path(paths))
        scores = self.score(F.leaky_relu(z, .2)).squeeze(-1)
        alpha = scores.masked_fill(~allowed[:, None, :], -torch.inf).softmax(-1)
        # Linear path values can be projected after the weighted sum.
        return torch.bmm(alpha, self.value(neighbor)) + self.edge_value(
            (alpha[..., None] * paths).sum(2))


class GraphEncoder(nn.Module):
    """One directed graph pass per boundary, independent of the policy readout."""

    def __init__(self, catalog, routes):
        super().__init__()
        links = torch.as_tensor(catalog.links, dtype=torch.float32)
        stages = torch.as_tensor(catalog.stages, dtype=torch.float32)
        nodes = torch.as_tensor(catalog.nodes, dtype=torch.float32)
        self.register_buffer("nodes_base", nodes)
        self.register_buffer("stages_base", stages)
        self.register_buffer("src", links[:, 0].long())
        self.register_buffer("dst", links[:, 1].long())
        self.register_buffer("mbps", links[:, 2])
        self.register_buffer("routes", torch.as_tensor(routes, dtype=torch.float32))
        self.register_buffer("path_time", self.routes @ self.mbps.reciprocal())
        self.register_buffer("service", stages[:, 0].long())
        succ = torch.where(stages[:, 1] > 0)[0]
        if not torch.equal(self.service[succ], self.service[succ - 1]):
            raise ValueError("noncontiguous chain")
        self.register_buffer("succ", succ)
        self.register_buffer("pred", succ - 1)
        self.register_buffer("identity", F.one_hot(self.service, 8).float())
        self.history = layer(72, 16)
        self.node = layer(156, 64)
        self.graph = nn.ModuleList(PhysicalLayer() for _ in range(2))
        self.stage = layer(15 + 16, 32)
        self.chain = nn.ModuleList(ChainLayer() for _ in range(2))
        self.pair = layer(64 + 32 + 16 + 1, 32)
        self.competition = layer(32, 32)
        self.replicas = layer(32, 32)
        self.up = PathAttention()
        self.down = PathAttention()
        self.merge = layer(5 * 32, 32)

    def node_scale(self):
        return self.nodes_base.amax(0)

    def graph_features(self, obs, frame):
        nodes = frame.nodes.float()
        catalog = self.stages_base
        stage = catalog.clone()
        stage[:, 3] = frame.work
        stage[:, 4] = frame.payload
        stage[self.pred, 5] = stage[self.succ, 4]
        fits = (stage[:, None, 6:] <= nodes[None, :, 1:]).all(-1)
        if not fits.any(1).all():
            raise ValueError("stage has no eligible host")
        hist = self.history(obs.history)
        h = self.node(torch.cat((hist.flatten(1), nodes / self.node_scale(),
                                 obs.old, obs.work), -1))
        edges = torch.cat((self.mbps[:, None] / self.mbps.max(), obs.link), 1)
        for graph in self.graph:
            h = graph(h, self.src, self.dst, edges)
        features = stage[:, 1:] / catalog[:, 1:].amax(0)
        z = self.stage(torch.cat((self.identity, features, hist.mean(0)[self.service]), -1))
        data = features[self.succ, 3:4]
        for chain in self.chain:
            z = chain(z, self.pred, self.succ, data)

        # Stage-major, exactly the order expected by the decoder and native DLL.
        pair = self.pair(torch.cat((h.expand(22, -1, -1), z[:, None].expand(-1, 32, -1),
                                    hist[:, self.service].transpose(0, 1), obs.old.T[..., None]), -1))
        mask = fits[..., None]
        # Constant divisors retain differences in the number of compatible positions.
        host = (self.competition(pair) * mask).sum(0) / len(stage)
        replica = (self.replicas(pair) * mask).sum(1, keepdim=True) / len(nodes)
        backlog = (self.routes @ obs.link[:, 0].expm1()).log1p()
        paths = torch.stack((self.path_time * stage[self.succ, 4, None, None],
                             backlog.expand(len(data), -1, -1),
                             data[..., None].expand(-1, 32, 32)), -1)
        pred, succ = self.pred, self.succ
        down = self.down(pair[pred], pair[succ], paths, fits[succ])
        # Query is now downstream, but the physical path still goes upstream -> downstream.
        up = self.up(pair[succ], pair[pred], paths.transpose(1, 2), fits[pred])
        joint = self.merge(torch.cat((pair, host.expand_as(pair), replica.expand_as(pair),
                                      torch.zeros_like(pair).index_add_(0, pred, down),
                                      torch.zeros_like(pair).index_add_(0, succ, up)), -1))
        global_h = torch.cat((h.mean(0), z.mean(0), joint[fits].mean(0)))
        return h, z, joint, fits, global_h, hist, backlog, stage


class JointAgentD(GraphEncoder):
    """REBUILD32 readout, retained for its original checkpoints."""

    def __init__(self, catalog, routes):
        super().__init__(catalog, routes)
        self.actor = nn.Sequential(layer(32, 64), nn.Linear(64, 1))
        self.critic = nn.Sequential(layer(64 + 32 + 32 + 2, 64), nn.Linear(64, 1))
        self.stage_bias = nn.Parameter(torch.zeros(22))
        empty = Inputs(torch.zeros(32, 8, 72), torch.zeros(32, 22), torch.zeros(32, 3),
                       torch.zeros(len(self.src), 1))
        base = Resources(self.nodes_base.double(), self.stages_base[:, 3].double(),
                         self.stages_base[:, 4].double())
        with torch.no_grad():
            logits, fits, _ = self.encode_graph(empty, base)
            self.mean_logit = nn.Parameter(logits[fits].mean())

    def encode_graph(self, obs, frame):
        _, _, joint, fits, global_h, *_ = self.graph_features(obs, frame)
        logits = self.actor(joint).squeeze(-1) + self.stage_bias[:, None]
        return logits, fits, global_h

    def forward(self, obs, frame, remaining=1., reference=None):
        logits, fits, h = self.encode_graph(obs, frame)
        logits = logits + (self.mean_logit - logits[fits].mean())
        if reference is None:
            return logits, None
        if not 0 <= remaining <= 1 or not 0 <= reference < float("inf"):
            raise ValueError("invalid critic inputs")
        value = self.critic(torch.cat((h, h.new_tensor([remaining, reference]))))
        return logits, value.squeeze(-1)
