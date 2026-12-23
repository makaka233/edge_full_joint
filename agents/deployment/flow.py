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
        """All stage-host pairs in one pass, with directed incoming and outgoing paths."""
        sources, hosts, routing, loads, shared = self.project(inp, matrix, False)
        demand = sources.sum(-1, keepdim=True).clamp_min(1e-8)
        origin = sources/demand
        onward = routing.roll(-1, 1)*(~self.last)[None, :, None, None]
        cpu = loads[:, None, :32]
        pressure = torch.stack([loads[:, 32:].log1p(), shared[:, 32:]], -1)
        paths = (self.paths @ pressure).view(len(matrix), 32, 32, 2)
        in_path = torch.einsum("bsi,bijd->bsjd", origin, paths)
        out_path = torch.einsum("bsij,bijd->bsid", onward, paths)
        transferred = (origin @ self.seconds)*inp.payload[..., None]
        following = (onward*self.seconds).sum(-1)*inp.payload.roll(-1, 1)[..., None]
        current = hosts/demand
        peak = (current*cpu).amax(-1, keepdim=True)
        work = demand*inp.work[..., None]/inp.capacity[:, None]
        aggregate = (current[..., None]*(in_path+out_path)).sum(2, keepdim=True)
        present = matrix.any(-1)
        prev = ~self.first & present.roll(1, 1)
        nxt = ~self.last & present.roll(-1, 1)
        scalar = torch.stack(torch.broadcast_tensors(
            cpu.log1p(), shared[:, None, :32], current, peak.log1p(), work.log1p(),
            transferred*10, following*10, prev[..., None], nxt[..., None]), -1)
        return torch.cat([scalar, in_path, out_path, aggregate.expand_as(in_path)], -1)
