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


class ResourceCounts(nn.Module):
    """Predict multiplicities on anonymous budgets with no physical host labels."""
    def __init__(self, catalog, dim):
        super().__init__()
        specs = catalog.stages
        self.register_buffer("service", torch.tensor(specs[:, 0], dtype=torch.long))
        self.register_buffer("spec", torch.tensor(specs[:, [1, 2, 6, 7]] /
                             [2, 3, 24, 328], dtype=torch.float32))
        self.stage = nn.Sequential(nn.Linear(10, dim), nn.SiLU(), nn.Linear(dim, dim), nn.SiLU())
        self.cover = nn.Sequential(nn.Linear(dim+2, dim), nn.SiLU(), nn.Linear(dim, 1))
        self.copy = nn.Sequential(nn.Linear(dim+7, dim), nn.SiLU(), nn.Linear(dim, 1))
        self.end = nn.Sequential(nn.Linear(dim+2, dim), nn.SiLU(), nn.Linear(dim, 1))

    def forward(self, states):
        summaries = []
        for s in states:
            recent = s.history[max(0, s.valid-8):s.valid]
            stats = np.log1p(np.expm1(recent).mean(0).sum(0)) if s.valid else np.zeros((8, 2))
            summaries.append(stats)
        w = torch.tensor(np.stack([s.work for s in states]))
        h = torch.tensor(np.stack(summaries), dtype=w.dtype)[:, self.service]
        valid = w.new_tensor([s.valid/24 for s in states])[:, None, None].expand(-1, 22, 1)
        cpu = w.new_tensor([s.nodes[:, 0].mean() for s in states])[:, None, None].expand_as(valid)
        return self.stage(torch.cat([self.spec.expand(len(states), -1, -1), w, h, valid, cpu], -1))

    def allocate(self, features, remaining, counts):
        quantity = torch.stack([counts.log1p(), counts.reciprocal(), counts.eq(1).float()], -1)
        static = torch.cat((features, quantity), -1)[:, :, None].expand(-1, -1, 32, -1)
        left = remaining[:, None].expand(-1, 22, -1, -1)
        slack = left - self.spec[None, :, None, 2:]
        add = self.copy(torch.cat([static, left, slack], -1)).squeeze(-1).transpose(1, 2)
        end = self.end(torch.cat([features.mean(1)[:, None].expand(-1, 32, -1), remaining], -1))
        return torch.cat([add, end], -1)


class DirectAgentD(nn.Module):
    """Disjoint networks. Only the second one sees physical identities."""
    def __init__(self, catalog, routes, seed, dim=24):
        super().__init__()
        torch.manual_seed(seed)
        self.register_buffer("need", torch.tensor(catalog.stages[:, 6:8], dtype=torch.long))
        self.quantity = ResourceCounts(catalog, dim)
        self.placement = PhysicalPlacement(catalog, routes, dim=dim)

    @torch.no_grad()
    def act(self, obs, valid, frame, key):
        from .distribution import direct_sample
        return direct_sample(self, [State.read(obs, valid, frame)], [key])[0][0]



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


class PhysicalPlacement(nn.Module):
    """Graph scores for physical hosts conditional on a complete replica plan.

    State encoding runs once per matrix. Each logits call reads the actual
    partial matrix and scores all hosts; the caller owns feasibility/sampling.
    CPU-proportional sharing is an approximate feature, not the native dispatch
    rule. No fixed preference, optimizer, host selection or repair lives here.
    """

    def __init__(self, catalog, routes, dim=32):
        super().__init__()
        stages, paths = np.asarray(catalog.stages), np.asarray(routes)
        band = np.asarray(catalog.links)[:, 2]
        if stages.shape != (22, 8) or paths.shape != (32, 32, 104):
            raise ValueError("expected the current deployment catalog")
        if (not np.isfinite(paths).all() or (paths < 0).any()
                or not np.isfinite(band).all() or (band <= 0).any()):
            raise ValueError("invalid directed physical routes")
        service = stages[:, 0].astype(int)
        if not np.array_equal(service, stages[:, 0]) or ((service < 0) | (service > 7)).any():
            raise ValueError("invalid service identifiers")
        self.register_buffer("need", torch.tensor(stages[:, 6:8], dtype=torch.float32))
        self.register_buffer("service", torch.tensor(service, dtype=torch.long))
        self.register_buffer("spec", torch.tensor(stages[:, [1, 2, 6, 7]]/[2, 3, 24, 328], dtype=torch.float32))
        self.register_buffer("service_code", F.one_hot(self.service, 8).float())
        self.register_buffer("paths", torch.tensor(paths, dtype=torch.float32))
        self.register_buffer("path_seconds", torch.tensor((paths/band).sum(-1), dtype=torch.float32))
        same = service[:, None] == service[None, :]
        offset = stages[None, :, 1]-stages[:, None, 1]
        self.register_buffer("chain_edges", torch.tensor(np.stack((same, offset*same), -1), dtype=torch.float32))
        self.register_buffer("predecessor", torch.arange(22).sub(1).clamp_min(0))
        self.register_buffer("successor", torch.arange(22).add(1).clamp_max(21))
        self.register_buffer("has_predecessor", torch.tensor(stages[:, 1] > 0))
        self.register_buffer("has_successor", torch.tensor(stages[:, 1]+1 < stages[:, 2]))
        self.node_input = nn.Sequential(nn.Linear(5+32+1, dim), nn.SiLU())
        self.stage_input = nn.Sequential(nn.Linear(4+2+8+4+1+1, dim), nn.SiLU())
        self.network = Attention(dim, 2)
        self.chain = Attention(dim, 2)
        self.pair = nn.Sequential(nn.Linear(2*dim+8, dim), nn.SiLU(), nn.LayerNorm(dim))
        self.score = nn.Sequential(nn.Linear(2*dim+20, dim), nn.SiLU(), nn.Linear(dim, 1))
        nn.init.normal_(self.score[-1].weight, std=.01)
        nn.init.zeros_(self.score[-1].bias)

    def forward(self, states, counts):
        if not states:
            raise ValueError("empty placement state batch")
        device, dtype = self.need.device, self.need.dtype
        batch = lambda name: torch.as_tensor(np.stack([getattr(s, name) for s in states]), device=device, dtype=dtype)
        counts = torch.as_tensor(counts, device=device, dtype=dtype)
        if (counts.shape != (len(states), 22) or not torch.isfinite(counts).all()
                or (counts < 1).any() or (counts > 32).any() or not torch.equal(counts, counts.round())):
            raise ValueError("expected complete integer replica counts in [1,32]")
        features, spatial = [], []
        for state in states:
            if not 0 <= state.valid <= 24 or state.history.shape != (24, 32, 8, 2):
                raise ValueError("invalid available demand history")
            if state.valid:
                recent = state.history[max(0, state.valid-8):state.valid]
                if not np.isfinite(recent).all() or (recent < 0).any():
                    raise ValueError("invalid observed history")
                features.append(np.concatenate((recent[-1], recent.mean(0)), -1))
                spatial.append(np.expm1(recent[..., 0]).mean(0))
            else:
                features.append(np.zeros((32, 8, 4), np.float32))
                spatial.append(np.zeros((32, 8), np.float32))
        hist = torch.as_tensor(np.stack(features), device=device, dtype=dtype)
        rates = torch.as_tensor(np.stack(spatial), device=device, dtype=dtype)
        nodes, work, links, previous, caps = (batch(name) for name in ("nodes", "work", "links", "previous", "caps"))
        if (not all(torch.isfinite(v).all() for v in (nodes, work, links, previous, caps, rates))
                or (nodes[:, :, 0] <= 0).any() or (caps <= 0).any() or (work < 0).any() or (links < 0).any()):
            raise ValueError("invalid decision-time physical state")
        valid = torch.tensor([s.valid/24 for s in states], device=device, dtype=dtype)
        n = len(states)
        path_load = torch.einsum("ijl,bl->bij", self.paths, links)
        path = torch.stack((self.path_seconds.expand(n, -1, -1)*1000, path_load), -1)
        hosts = self.node_input(torch.cat((nodes, hist.flatten(2), valid[:, None, None].expand(-1, 32, 1)), -1))
        hosts = self.network(hosts, path.transpose(1, 2))
        stages = self.stage_input(torch.cat((self.spec.expand(n, -1, -1), work,
                                             self.service_code.expand(n, -1, -1), hist.mean(1)[:, self.service],
                                             counts[..., None]/32, valid[:, None, None].expand(-1, 22, 1)), -1))
        stages = self.chain(stages, self.chain_edges)
        ingress = rates.transpose(1, 2)[:, self.service]
        demand = ingress.sum(-1)*work[:, :, 0]
        ingress = ingress/ingress.sum(-1, keepdim=True).clamp_min(1e-8)
        access = torch.einsum("bsi,bijc->bsjc", ingress, path)
        pair = self.pair(torch.cat((hosts[:, None].expand(-1, 22, -1, -1),
                                    stages[:, :, None].expand(-1, -1, 32, -1),
                                    hist.transpose(1, 2)[:, self.service], previous[..., None],
                                    valid[:, None, None, None].expand(-1, 22, 32, 1), access), -1))
        return dict(pair=pair, stages=stages, nodes=nodes, cpu=nodes[:, :, 0]*25,
                    caps=caps, work=work, demand=demand, counts=counts, path_load=path_load)

    def logits(self, context, stage, matrix):
        """Finite raw scores for all hosts, including hosts masked by the caller."""
        device, dtype = self.need.device, self.need.dtype
        n = context["pair"].shape[0]
        stage = torch.as_tensor(stage, device=device)
        matrix = torch.as_tensor(matrix, device=device, dtype=dtype)
        if stage.shape != (n,) or stage.dtype != torch.long or ((stage < 0) | (stage >= 22)).any():
            raise ValueError("expected one integer stage index per state")
        if matrix.shape != (n, 22, 32) or not ((matrix == 0) | (matrix == 1)).all():
            raise ValueError("expected actual binary deployment prefixes")
        batch = torch.arange(n, device=device)
        rows = matrix[batch, stage]
        cpu = context["cpu"]
        row_count, node_count = matrix.sum(-1), matrix.sum(1)
        planned = context["counts"][batch, stage, None]
        remaining = context["caps"]-matrix.transpose(1, 2) @ self.need
        available_cpu = (matrix*cpu[:, None]).sum(-1)
        # Approximate proportional sharing, never a fixed action preference.
        duty = torch.where(row_count > 0, context["demand"]/available_cpu.clamp_min(1e-8), 0.)
        pressure = (matrix*duty[..., None]).sum(1)
        own_capacity = available_cpu[batch, stage, None]
        added_capacity = own_capacity+cpu*(1-rows)
        added_duty = context["demand"][batch, stage, None]/added_capacity.clamp_min(1e-8)
        other_pressure = (pressure-rows*duty[batch, stage, None]).clamp_min(0)
        colocated = matrix.transpose(1, 2) @ context["stages"]
        colocated = colocated/node_count.clamp_min(1)[..., None]

        predecessor, successor = self.predecessor[stage], self.successor[stage]
        prev = matrix[batch, predecessor]*self.has_predecessor[stage, None]
        following = matrix[batch, successor]*self.has_successor[stage, None]
        prev_n, next_n = prev.sum(-1, keepdim=True), following.sum(-1, keepdim=True)
        prev, following = prev/prev_n.clamp_min(1), following/next_n.clamp_min(1)
        prev_seconds = prev @ self.path_seconds
        next_seconds = torch.einsum("ij,bj->bi", self.path_seconds, following)
        prev_load = torch.einsum("bi,bij->bj", prev, context["path_load"])
        next_load = torch.einsum("bij,bj->bi", context["path_load"], following)
        work = context["work"][batch, stage]
        next_payload = context["work"][batch, successor, 1, None]*100
        expand = lambda value: value.expand(-1, 32)
        scalar = torch.stack((rows,
                              expand(row_count[batch, stage, None]/planned), expand(planned/32), node_count/22,
                              remaining[..., 0]/32, remaining[..., 1]/400,
                              expand(own_capacity/cpu.sum(-1, keepdim=True)), added_capacity/cpu.sum(-1, keepdim=True),
                              pressure.log1p(), added_duty.log1p(),
                              expand((prev_n > 0).to(dtype)), expand((next_n > 0).to(dtype)),
                              prev_seconds*work[:, 1, None]*1000, next_seconds*next_payload*10,
                              prev_load.log1p(), next_load.log1p(), context["nodes"][..., 3], context["nodes"][..., 4],
                              other_pressure.log1p(), work[:, 0, None]/cpu*10), -1)
        score = self.score(torch.cat((context["pair"][batch, stage], colocated, scalar), -1)).squeeze(-1)
        if not torch.isfinite(score).all():
            raise ArithmeticError("nonfinite physical placement scores")
        return score


class Continuation(nn.Module):
    """Each stage learns its own conditional stopping distribution."""
    def __init__(self, catalog, dim):
        super().__init__()
        stages = catalog.stages
        self.register_buffer("service", torch.tensor(stages[:, 0], dtype=torch.long))
        self.register_buffer("spec", torch.tensor(stages[:, [1, 2, 6, 7]] /
                             [2, 3, 24, 328], dtype=torch.float32))
        self.stage = nn.Sequential(nn.Linear(16, dim), nn.SiLU(), nn.Linear(dim, dim), nn.SiLU())
        self.hazard = nn.Sequential(nn.Linear(dim+7, dim), nn.SiLU(), nn.Linear(dim, 1))

    def forward(self, states):
        recent = []
        for s in states:
            bins = s.history[max(0, s.valid-8):s.valid]
            recent.append(np.log1p(np.expm1(bins).mean(0).sum(0)) if s.valid else np.zeros((8, 2)))
        work = torch.tensor(np.stack([s.work for s in states]))
        usage = torch.tensor(np.stack(recent), dtype=work.dtype)[:, self.service]
        service = F.one_hot(self.service, 8).float()
        static = torch.cat((service, self.spec), -1).expand(len(states), -1, -1)
        return self.stage(torch.cat([static, work, usage], -1))


class JointContinuation(Continuation):
    """A shared sampled intercept plus a stage-specific conditional residual."""
    def __init__(self, catalog, dim):
        super().__init__(catalog, dim)
        self.attend = nn.MultiheadAttention(dim, 4, batch_first=True)
        self.norm = nn.LayerNorm(dim)
        self.population = nn.Sequential(nn.Linear(dim+3, dim), nn.SiLU(), nn.Linear(dim, 2))
        self.hazard = nn.Sequential(nn.Linear(dim+7+22+5, dim), nn.SiLU(), nn.Linear(dim, 1))

    def forward(self, states):
        x = super().forward(states)
        return self.norm(x+self.attend(x, x, x, need_weights=False)[0])

    def sample_intercept(self, features, caps, cpu, noise):
        summary = torch.cat((features.mean(1), caps.float().mean(1)/features.new_tensor([32., 400.]),
                             cpu.mean(1, keepdim=True)/25), -1)
        mu, scale = self.population(summary).double().unbind(-1)
        std = F.softplus(scale)+1e-6
        z = (mu+std*noise).detach()
        density = torch.distributions.Normal(mu, std).log_prob(z)
        if not torch.isfinite(density).all():
            raise ArithmeticError("invalid shared continuation density")
        return z, density

    def conditional(self, z, counts, remaining, need, alive):
        ratio = remaining.float()/z.new_tensor([32., 400.])
        # Cross-stage pressure is represented by the entire count vector plus
        # the mean feasible-host fraction over rows that are still active.
        fit = (remaining[:, None] >= need[None, :, None]).all(-1).float().mean(2)
        opportunity = (fit*alive).sum(1, keepdim=True)/alive.sum(1, keepdim=True).clamp_min(1)
        all_rows = torch.cat((counts.log1p(), ratio.mean(1), ratio.amax(1), opportunity), -1)
        return self.hazard(torch.cat((z, all_rows), -1)).squeeze(-1).double()


class SpatialContrast(PhysicalPlacement):
    """Learn host contrasts with no hardwired sign, routing or score preference."""
    def __init__(self, catalog, routes, dim):
        super().__init__(catalog, routes, dim)
        self.register_buffer("band", torch.tensor(catalog.links[:, 2], dtype=torch.float32))
        self.score_difference = nn.Sequential(nn.Linear(dim+9, dim), nn.SiLU(), nn.Linear(dim, 1))

    def logits(self, context, stage, matrix):
        raw = super().logits(context, stage, matrix)
        ids = torch.arange(len(stage))
        cpu, work = context["cpu"], context["work"]
        # Uniform fractions describe the current partial layout only. Use unit
        # service exposure at cold start, then measured ingress rates.
        shares = matrix/matrix.sum(2, keepdim=True).clamp_min(1)
        rate = context["demand"]/work[..., 0].clamp_min(1e-6)
        rate = torch.where(rate.sum(1, keepdim=True) > 0, rate, torch.ones_like(rate))
        process = ((rate*work[..., 0])[:, :, None]*shares).sum(1)/cpu
        starts = shares[:, self.predecessor]*self.has_predecessor[None, :, None]
        traffic = starts.transpose(1, 2) @ ((100*work[..., 1]*rate)[:, :, None]*shares)
        load = (traffic.flatten(1) @ self.paths.flatten(0, 1))/self.band
        pressure = (load @ self.paths.flatten(0, 1).T).view(-1, 32, 32)
        prior = starts[ids, stage]
        after = shares[ids, self.successor[stage]]*self.has_successor[stage, None]
        incoming = (prior[:, :, None]*pressure).sum(1)
        outgoing = (after[:, None, :]*pressure).sum(2)
        scalar = torch.stack((cpu, process, prior, after, prior @ self.path_seconds,
                              after @ self.path_seconds.T, incoming, outgoing, raw), -1)
        features = torch.cat((context["pair"][ids, stage], scalar), -1)
        centered = features-features.mean(1, keepdim=True)
        difference = centered/torch.sqrt(centered.square().mean(1, keepdim=True)+1e-6)
        return raw+self.score_difference(difference).squeeze(-1)


class RoundAgentD(nn.Module):
    """Decisions on physical hosts without anonymous packing."""
    def __init__(self, catalog, routes, seed, dim=24, *, joint=False):
        super().__init__()
        torch.manual_seed(seed)
        self.register_buffer("need", torch.tensor(catalog.stages[:, 6:8], dtype=torch.long))
        self.joint = joint
        self.quantity = (JointContinuation if joint else Continuation)(catalog, dim)
        self.placement = SpatialContrast(catalog, routes, dim)
        self.baseline = None if joint else nn.Sequential(nn.Linear(dim+7+22+2, 48), nn.SiLU(), nn.Linear(48, 2))

    @torch.no_grad()
    def act(self, obs, valid, frame, key):
        from .distribution import round_sample
        return round_sample(self, [State.read(obs, valid, frame)], [key])[0][0]
