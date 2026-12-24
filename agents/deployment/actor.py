"""State encoder for a policy over sets of hosts, with a state-value baseline."""
from dataclasses import dataclass

import numpy as np
import torch
from torch import nn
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
    """The critic observes the pre-decision state only."""
    def __init__(self, catalog, routes, seed, dim=24, *, flow=False):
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
        self.edge = nn.Sequential(nn.Linear(2, 8), nn.SiLU(), nn.Linear(8, 8))
        self.network = Attention(dim, 8)
        self.chain = Attention(dim, 1)
        self.pair = nn.Sequential(nn.Linear(2*dim+10, dim), nn.SiLU(), nn.LayerNorm(dim))
        self.critic = nn.Sequential(nn.Linear(dim+4, dim), nn.SiLU(), nn.Linear(dim, 1))
        self.context = nn.Sequential(nn.Linear(3*dim+3, dim), nn.SiLU(), nn.LayerNorm(dim))
        self.anchor = nn.Linear(dim, 3)
        self.attend = nn.Linear(dim, 1)
        self.components = 4
        self.query = nn.Linear(dim, 8*self.components)
        self.mix = nn.Linear(dim+8,self.components)
        self.count_key = nn.Embedding(32,8)
        nn.init.normal_(self.count_key.weight,std=.05)
        self.global_attention = nn.MultiheadAttention(dim,4,batch_first=True)
        self.norm = nn.LayerNorm(dim)
        self.number_value = nn.Sequential(nn.Linear(dim+36,48),nn.SiLU(),nn.Linear(48,1))
        self.location_value = nn.Sequential(nn.Linear(dim+37,48),nn.SiLU(),nn.Linear(48,1))
        self.location = nn.Linear(dim, self.components)
        self.quantity = nn.Linear(dim, 32)
        for head in (self.quantity, self.anchor, self.location, self.query, self.mix):
            nn.init.orthogonal_(head.weight, gain=.1)
            nn.init.zeros_(head.bias)
        self.flow_enabled = flow
        self.location_flow = True
        if flow:
            from .flow import FlowControl, Traffic
            if max(stage[:, 2]) > 3:
                raise ValueError("traffic propagation requires chains of length <= 3")
            self.traffic = Traffic(catalog, routes, dim)
            self.control = FlowControl(dim)
            # Direct learned logit paths, with no initial flow preference.
            self.flow_count = nn.Linear(21, 32, bias=False)
            self.flow_location = nn.Linear(21, self.components, bias=False)
            nn.init.zeros_(self.flow_count.weight)
            nn.init.zeros_(self.flow_location.weight)

    def forward(self, states, clock=None):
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
        hosts = self.network(hosts, edges)
        stages = self.stage(torch.cat([self.spec.expand(n, -1, -1), batch("work"),
                                       temporal.mean(1)[:, self.service]], -1))
        stages = self.chain(stages + self.identity(self.service), self.direction, self.adjacent)
        x = self.pair(torch.cat([hosts[:, None].expand(-1, 22, -1, -1),
                                 stages[:, :, None].expand(-1, -1, 32, -1),
                                 temporal.transpose(1, 2)[:, self.service],
                                 batch("previous")[..., None],
                                 (valid.float()/24)[:, None, None, None].expand(-1, 22, 32, 1)], -1))
        stage_summary = x.mean(2)
        msg,_ = self.global_attention(stage_summary,stage_summary,stage_summary,need_weights=False)
        x = self.norm(x+msg[:,:,None])
        # Separate critic gradients from the actor gradient budget.
        if clock is None:
            clock = x.new_zeros((n,4))
        critic_input = torch.cat([x.detach().mean((1,2)),clock],-1)
        # The return lies in [0, 2] for r in [0, 1] and gamma=.5.
        # All three baselines have the same support, including at cold start.
        return x, 2 * self.critic(critic_input).flatten().sigmoid()

    def decode(self,x,domain,caps):
        m = domain.to(x.dtype)
        edges = x*m[...,None]
        host = edges.sum(1)/m.sum(1).clamp_min(1)[...,None]
        stage = edges.sum(2)/m.sum(2)[...,None]
        use = domain.long().transpose(1,2) @ torch.from_numpy(self.need)
        fraction = (use/caps).to(x.dtype)
        return self.context(torch.cat((x,host[:,None].expand_as(x),stage[:,:,None].expand_as(x),
                                       fraction[:,None].expand(-1,22,-1,-1),m[...,None]),-1))

    def baselines(self,pooled,matrix,clock=None):
        # Conditional on the shared domain the rows are independent. The
        # number baseline excludes this row; the location baseline knows k.
        m = matrix.float()
        others = (m.sum(1,keepdim=True)-m)/21
        if clock is None:
            clock = pooled.new_zeros((len(m),4))
        inputs = torch.cat([pooled.detach(),others,clock[:,None].expand(-1,22,-1)],-1)
        quantity = self.number_value(inputs)
        location = self.location_value(torch.cat([inputs,m.mean(2,keepdim=True)],-1))
        return 2 * torch.cat([quantity,location],-1).sigmoid()

    @torch.no_grad()
    def act(self, obs, valid, frame, key):
        from .distribution import sample
        return sample(self, [State.read(obs, valid, frame)], [key])[0][0]


class BlockAgentD(nn.Module):
    """Fresh graph policy with learned binary endpoints and sixteen shared gates."""
    def __init__(self, catalog, routes, caps, seed, dim=24, *, coverage=False):
        super().__init__()
        torch.manual_seed(seed)
        caps = np.asarray(caps, dtype=np.int64)
        order = np.lexsort((caps[:, 1], caps[:, 0]))
        self.register_buffer("caps", torch.tensor(caps[order], dtype=torch.long))
        self.register_buffer("need", torch.tensor(catalog.stages[:, 6:8], dtype=torch.long))
        self.register_buffer("service", torch.tensor(catalog.stages[:, 0], dtype=torch.long))
        self.register_buffer("spec156", torch.tensor(catalog.stages[:, [1, 2, 6, 7]] /
                                                     [2, 3, 24, 328], dtype=torch.float32))
        self.register_buffer("routes156", torch.tensor(routes, dtype=torch.float32))
        self.register_buffer("path_time156", torch.tensor(
            (routes / catalog.links[None, None, :, 2]).sum(-1), dtype=torch.float32))
        # No preferred count, service or host; all decoder entries start random.
        self.endpoint_logits = nn.Parameter(torch.randn(2, 22, 32) * .25)
        if coverage:
            # One shared categorical base per stage; every slot is available.
            self.coverage_logits = nn.Parameter(torch.randn(22, 32) * .25)
        self.input156 = nn.Sequential(nn.Linear(16, dim), nn.SiLU(), nn.LayerNorm(dim))
        self.node_id156 = nn.Embedding(32, dim)
        self.stage_id156 = nn.Embedding(22, dim)
        self.node_q156 = nn.Linear(dim, dim)
        self.node_k156 = nn.Linear(dim, dim)
        self.node_v156 = nn.Linear(dim, dim)
        self.path156 = nn.Sequential(nn.Linear(2, 16), nn.SiLU(), nn.Linear(16, 1))
        self.stage_attention156 = nn.MultiheadAttention(dim, 4, batch_first=True)
        self.norm156 = nn.LayerNorm(dim)
        self.rank156 = nn.Sequential(nn.Linear(22*dim, 64), nn.SiLU(), nn.Linear(64, 1))
        self.gates156 = nn.Sequential(nn.Linear(22*32*dim, 64), nn.SiLU(), nn.Linear(64, 16))
        self.value156 = nn.Sequential(nn.Linear(54*dim, 64), nn.SiLU(), nn.Linear(64, 1))

    def forward(self, states):
        def batch(name):
            return torch.from_numpy(np.stack([getattr(s, name) for s in states]))
        b = len(states)
        stats = []
        for state in states:
            if state.valid:
                h = state.history[:state.valid]
                stats.append(np.concatenate((h[-1], h.mean(0)), -1))
            else:
                stats.append(np.zeros((32, 8, 4), dtype=np.float32))
        hist = torch.from_numpy(np.stack(stats)).transpose(1, 2)[:, self.service]
        features = torch.cat((batch("nodes")[:, None].expand(-1, 22, -1, -1),
                              batch("work")[:, :, None].expand(-1, -1, 32, -1),
                              self.spec156[None, :, None].expand(b, -1, 32, -1),
                              hist, batch("previous")[..., None]), -1)
        pair = self.input156(features)
        pair = pair + self.node_id156.weight[None, None] + self.stage_id156.weight[None, :, None]
        nodes, stages = pair.mean(1), pair.mean(2)
        edge_load = torch.einsum("ijl,bl->bij", self.routes156, batch("links"))
        edge = torch.stack((self.path_time156.expand(b, -1, -1)*1000, edge_load), -1)
        scores = self.node_q156(nodes) @ self.node_k156(nodes).transpose(1, 2) / nodes.shape[-1]**.5
        nodes = nodes + (scores+self.path156(edge).squeeze(-1)).softmax(-1) @ self.node_v156(nodes)
        stages = stages + self.stage_attention156(stages, stages, stages, need_weights=False)[0]
        pair = self.norm156(pair + nodes[:, None] + stages[:, :, None])
        rank = self.rank156(pair.transpose(1, 2).reshape(b, 32, -1)).squeeze(-1)
        gates = self.gates156(pair.flatten(1))
        value = self.value156(torch.cat((nodes, stages), 1).detach().flatten(1)).flatten()
        finite = (gates, rank, value, self.endpoint_logits)
        if hasattr(self, "coverage_logits"):
            finite += (self.coverage_logits,)
        if not all(torch.isfinite(v).all() for v in finite):
            raise ArithmeticError("nonfinite block policy")
        return gates, rank, value


class SolverAgentD(nn.Module):
    """State-conditioned scores for the fixed REBUILD159 constraint optimizer.

    The policy action is one 726-dimensional Gaussian sample: 22 stage scores
    followed by 704 stage/host scores. The optimizer, not this class, constructs
    the binary matrix. Training and inference use the same score distribution.
    """

    def __init__(self, catalog, routes, seed, dim=32, *, quantity_std=.3, location_std=.5):
        super().__init__()
        if (not np.isfinite([quantity_std, location_std]).all()
                or min(quantity_std, location_std) <= 0):
            raise ValueError("score standard deviations must be finite and positive")
        stages = np.asarray(catalog.stages)
        routes = np.asarray(routes)
        if stages.shape != (22, 8) or routes.shape != (32, 32, 104):
            raise ValueError("expected the current 22-stage, 32-node, 104-link catalog")
        if (not np.isfinite(routes).all() or (routes < 0).any()
                or not np.isfinite(catalog.links[:, 2]).all() or (catalog.links[:, 2] <= 0).any()):
            raise ValueError("invalid physical routes or link capacities")
        service = stages[:, 0].astype(int)
        if not np.array_equal(service, stages[:, 0]) or ((service < 0) | (service >= 8)).any():
            raise ValueError("invalid stage service identity")
        torch.manual_seed(seed)
        self.register_buffer("need", torch.tensor(stages[:, 6:8], dtype=torch.long))
        self.register_buffer("service", torch.tensor(service, dtype=torch.long))
        self.register_buffer("spec159", torch.tensor(stages[:, [1, 2, 6, 7]] /
                                                     [2, 3, 24, 328], dtype=torch.float32))
        self.register_buffer("service_code159", F.one_hot(self.service, 8).float())
        self.register_buffer("routes159", torch.tensor(routes, dtype=torch.float32))
        self.register_buffer("path_time159", torch.tensor(
            (routes / catalog.links[None, None, :, 2]).sum(-1) * 1000, dtype=torch.float32))
        same_service = service[:, None] == service[None, :]
        offset = stages[None, :, 1] - stages[:, None, 1]
        self.register_buffer("stage_edges159", torch.tensor(
            np.stack((same_service, offset * same_service), -1), dtype=torch.float32))
        self.register_buffer("std", torch.cat((torch.full((22,), float(quantity_std)),
                                                torch.full((704,), float(location_std)))))
        # Public cold-start prior from demand.hpp population/preferences/device
        # rates. This physical prior is not learned deployment competence.
        self.register_buffer("nominal_rates159", torch.tensor(
            [15.792857142857143, 15.128571428571428, 14.7, 13.885714285714286,
             15.492857142857144, 17., 16., 14.25], dtype=torch.float32))
        self.node159 = nn.Sequential(nn.Linear(5 + 8*4 + 1, dim), nn.SiLU())
        self.stage159 = nn.Sequential(nn.Linear(4 + 2 + 8 + 4 + 1, dim), nn.SiLU())
        self.network159 = Attention(dim, 2)
        self.chain159 = Attention(dim, 2)
        self.pair159 = nn.Sequential(nn.Linear(2*dim + 4 + 1 + 1 + 2, dim),
                                     nn.SiLU(), nn.LayerNorm(dim))
        self.quantity159 = nn.Linear(dim, 1)
        self.location159 = nn.Linear(dim, 1)
        self.value159 = nn.Sequential(nn.Linear(dim + 1, dim), nn.SiLU(), nn.Linear(dim, 1))
        for head in (self.quantity159, self.location159):
            nn.init.normal_(head.weight, std=.01)
            nn.init.zeros_(head.bias)

    def _tensor159(self, values):
        return torch.as_tensor(np.asarray(values), dtype=self.std.dtype, device=self.std.device)

    def _history159(self, states):
        """Use only available past bins; rates in history are already per second."""
        features, rates = [], []
        for state in states:
            if not 0 <= state.valid <= 24 or state.history.shape != (24, 32, 8, 2):
                raise ValueError("invalid available history")
            if state.valid:
                recent = state.history[max(0, state.valid-8):state.valid]
                if not np.isfinite(recent).all() or (recent < 0).any():
                    raise ValueError("invalid active history")
                features.append(np.concatenate((recent[-1], recent.mean(0)), -1))
                rates.append(np.expm1(recent[..., 0]).mean(0))
            else:
                features.append(np.zeros((32, 8, 4), dtype=np.float32))
                rates.append(np.zeros((32, 8), dtype=np.float32))
        return self._tensor159(np.stack(features)), self._tensor159(np.stack(rates))

    @torch.no_grad()
    def demand(self, states):
        """Observed recent request rate times current stage work; never forecasts."""
        if not states:
            raise ValueError("empty state batch")
        _, spatial = self._history159(states)
        rates = spatial.sum(1)
        valid = torch.tensor([s.valid > 0 for s in states], device=self.std.device)
        rates = torch.where(valid[:, None], rates, self.nominal_rates159[None])
        work = self._tensor159(np.stack([s.work[:, 0] for s in states]))
        result = rates[:, self.service] * work
        if not torch.isfinite(result).all() or (result < 0).any():
            raise ValueError("invalid demand or current stage work")
        return result

    def forward(self, states):
        if not states:
            raise ValueError("empty state batch")
        batch = lambda name: self._tensor159(np.stack([getattr(s, name) for s in states]))
        n = len(states)
        hist, spatial = self._history159(states)
        valid = self._tensor159([s.valid / 24 for s in states])
        nodes, work, previous, links = (batch(name) for name in ("nodes", "work", "previous", "links"))
        if not all(torch.isfinite(x).all() for x in (nodes, work, previous, links)):
            raise ValueError("nonfinite decision-time state")
        hosts = self.node159(torch.cat((nodes, hist.flatten(2), valid[:, None, None].expand(-1, 32, 1)), -1))
        # routes are source -> destination; Attention expects receiver, sender.
        path_load = torch.einsum("ijl,bl->bij", self.routes159, links)
        path = torch.stack((self.path_time159.expand(n, -1, -1), path_load), -1)
        hosts = self.network159(hosts, path.transpose(1, 2))
        stages = self.stage159(torch.cat((self.spec159.expand(n, -1, -1), work,
                                          self.service_code159.expand(n, -1, -1),
                                          hist.mean(1)[:, self.service],
                                          valid[:, None, None].expand(-1, 22, 1)), -1))
        # All stages communicate; the edge features identify chain adjacency.
        stages = self.chain159(stages, self.stage_edges159)
        ingress = spatial.transpose(1, 2)[:, self.service]
        ingress = ingress / ingress.sum(-1, keepdim=True).clamp_min(1e-8)
        access = torch.einsum("bsi,bijc->bsjc", ingress, path)
        pair = self.pair159(torch.cat((hosts[:, None].expand(-1, 22, -1, -1),
                                       stages[:, :, None].expand(-1, -1, 32, -1),
                                       hist.transpose(1, 2)[:, self.service], previous[..., None],
                                       valid[:, None, None, None].expand(-1, 22, 32, 1), access), -1))
        means = torch.cat((self.quantity159(pair.mean(2)).squeeze(-1),
                           self.location159(pair).squeeze(-1).flatten(1)), -1)
        # Critic fitting does not change the actor encoder or its clipping budget.
        value = self.value159(torch.cat((pair.detach().mean((1, 2)), valid[:, None]), -1)).squeeze(-1)
        if not torch.isfinite(means).all() or not torch.isfinite(value).all():
            raise ArithmeticError("nonfinite solver policy")
        return means, value

    def log_prob(self, raw, means):
        """Joint density of fixed raw scores, not probability of the binary matrix."""
        if raw.shape != means.shape or means.shape[-1] != 726:
            raise ValueError("expected matching 726-dimensional score batches")
        return torch.distributions.Normal(means.double(), self.std.double()).log_prob(raw.detach().double()).sum(-1)
