"""Action-conditioned traffic estimates. No simulator or post-action data in the actor."""
from dataclasses import dataclass

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


@dataclass
class Inputs:
    access: torch.Tensor       # [batch, stage, ingress]
    affinity: torch.Tensor     # [batch, stage, source, destination]
    feasible: torch.Tensor
    work: torch.Tensor
    payload: torch.Tensor
    capacity: torch.Tensor
    backlog: torch.Tensor


@dataclass
class Forecast:
    dispatch: torch.Tensor     # requests/s
    entries: torch.Tensor      # stage hops/s on each directed link
    shared: torch.Tensor       # fraction of observed time with at least two jobs


class Traffic(nn.Module):
    """Predict source-to-host flow, then sum work on the actual directed routes."""
    def __init__(self, catalog, routes, dim):
        super().__init__()
        stages = catalog.stages
        self.register_buffer("service", torch.tensor(stages[:, 0], dtype=torch.long))
        self.register_buffer("first", torch.tensor(stages[:, 1] == 0))
        self.register_buffer("last", torch.tensor(stages[:, 1] == stages[:, 2]-1))
        self.register_buffer("need", torch.tensor(stages[:, 6:8]))
        self.register_buffer("paths", torch.tensor(routes.reshape(1024, 104), dtype=torch.float32))
        depth = int(self.paths.sum(1).max())
        ids = torch.arange(104).expand_as(self.paths).masked_fill(self.paths==0,104)
        self.register_buffer("edges", ids.sort(dim=1).values[:,:depth])
        self.register_buffer("band", torch.tensor(catalog.links[:, 2], dtype=torch.float32))
        self.register_buffer("seconds", (self.paths @ self.band.reciprocal()).view(32, 32))
        self.demand = nn.Sequential(nn.Linear(dim+2, 16), nn.SiLU(), nn.Linear(16, 1))
        self.destination = nn.Linear(dim, 1)
        self.routing = nn.Sequential(nn.Linear(5, 8), nn.SiLU(), nn.Linear(8, 1))
        self.contention = nn.Sequential(nn.Linear(3, 12), nn.SiLU(), nn.Linear(12, 1))
        self.register_buffer("wired", (torch.arange(136) >= 32).float())

    def prepare(self, states, x):
        def tensor(name):
            return torch.from_numpy(np.stack([getattr(s, name) for s in states]))

        # Only the decision-time frame and valid, past, 15-minute bins are available.
        history = tensor("history").expm1().sum(1)
        bins = torch.tensor([max(1, s.valid) for s in states])[:, None, None, None]
        history = torch.log1p(history/bins).transpose(1, 2)[:, self.service]
        access = F.softplus(self.demand(torch.cat([x, history], -1)).squeeze(-1))
        nodes = tensor("nodes")
        capacity = nodes[..., 0]*25
        work, payload = tensor("work").unbind(-1)
        payload = payload*100
        feasible = (tensor("caps")[:, None] >= self.need[:, None]).all(-1)
        links = tensor("links")
        backlog = torch.cat([nodes[..., 3:].sum(-1), links], 1)
        path_load = (links @ self.paths.T).reshape(-1, 1, 32, 32)
        transmit = self.seconds * payload[:, :, None, None]
        compute = work[:, :, None, None]/capacity[:, None, None, :]
        features = torch.stack(torch.broadcast_tensors(
            transmit*10, compute*10, path_load, backlog[:, None, None, :32],
            self.destination(x).transpose(2, 3)), -1)
        # Bounded positive weights keep masked normalization finite even with extreme loads.
        affinity = (6*torch.tanh(self.routing(features).squeeze(-1)/6)).exp()
        return Inputs(access, affinity, feasible, work, payload, capacity, backlog)

    def project(self, inp, matrix, detailed):
        # Unknown rows get a distribution over individually feasible hosts only.
        # On the terminal matrix every row is present, so no fallback is used.
        mask = torch.where(matrix.any(2, keepdim=True), matrix, inp.feasible)
        weights = inp.affinity * mask[:, :, None]
        routing = weights/weights.sum(-1, keepdim=True)
        first = self.first[None, :, None]
        sources = inp.access
        # Chains in this catalog have at most three stages. Each pass propagates
        # a dispatch to the next stage. Service boundaries restart at ingress.
        for _ in range(2):
            hosts = (routing*sources[..., None]).sum(2)
            sources = torch.where(first, inp.access, hosts.roll(1, 1))
        flows = routing*sources[..., None]
        hosts = flows.sum(2)
        cpu = (hosts*inp.work[..., None]).sum(1)/inp.capacity
        bits = (flows.flatten(2)*inp.payload[..., None]).sum(1)
        wire = (bits @ self.paths)/self.band
        loads = torch.cat([cpu, wire], 1)
        inputs = torch.stack([loads.log1p(), inp.backlog, self.wired.expand_as(loads)], -1)
        shared = self.contention(inputs).squeeze(-1).sigmoid()
        if detailed:
            return Forecast(hosts, flows.flatten(2) @ self.paths, shared)
        return sources, hosts, routing, loads, shared

    @torch.no_grad()
    def features(self, inp, matrix):
        """Simultaneous messages for all possible stage/host edges."""
        sources, hosts, routing, loads, shared = self.project(inp,matrix,False)
        n = len(matrix)
        total = sources.sum(-1,keepdim=True).clamp_min(1e-8)
        origin = sources/total
        onward = routing.roll(-1,1)*(~self.last)[None,:,None,None]
        cpu = loads[:,:32]
        links = torch.stack((loads[:,32:].log1p(),shared[:,32:]),-1)
        # Aggregate the worst segment as well as the route sum. Padding denotes
        # no hop, with zero utilization even when edge 0 is very busy.
        peak = F.pad(links,(0,0,0,1))[:,self.edges].amax(2)
        path = torch.cat([self.paths@links,peak],-1).reshape(n,32,32,4)
        inbound = torch.einsum('bsi,bijc->bsjc',origin,path)
        outbound = torch.einsum('bsji,bjic->bsjc',onward,path)
        current = hosts/total
        scalar = torch.stack([
            cpu[:,None].log1p().expand_as(hosts),shared[:,None,:32].expand_as(hosts),
            current,(current*cpu[:,None]).amax(2,keepdim=True).log1p().expand_as(hosts),
            (total*inp.work[...,None]/inp.capacity[:,None]).log1p(),
            (origin@self.seconds)*inp.payload[...,None]*10,
            (onward*self.seconds).sum(3)*inp.payload.roll(-1,1)[...,None]*10,
            matrix.float().mean(2,keepdim=True).expand_as(hosts),
            matrix.float().mean(1,keepdim=True).expand_as(hosts)],-1)
        typical = (inbound*current[...,None]).sum(2,keepdim=True).expand_as(inbound)
        return torch.cat([scalar,inbound,outbound,typical],-1)


class FlowControl(nn.Module):
    """Policy gradient controls how forecasts affect the three action heads."""
    def __init__(self, dim):
        super().__init__()
        self.joint = nn.Sequential(nn.Linear(21+dim, 32), nn.SiLU(), nn.Linear(32, dim, bias=False))
        nn.init.zeros_(self.joint[-1].weight)

    def forward(self, h, features):
        # Subtract the zero-input response. Disabling predictions removes the
        # entire residual, including the influence of the hidden layer's bias.
        empty = torch.zeros_like(features)
        return self.joint(torch.cat([h, features], -1))-self.joint(torch.cat([h, empty], -1))
