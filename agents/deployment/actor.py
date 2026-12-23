"""Bipartite graph actor and centralized baselines. Inputs end strictly at the decision boundary."""
from dataclasses import dataclass

import numpy as np
import torch
from torch import nn

from .flow import GraphAttention, Routing
from .distribution import GraphAction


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



class Encoder(nn.Module):
    """Visible system state only. No partial deployment is input."""
    def __init__(self, catalog, routes, seed, dim=32):
        super().__init__()
        torch.manual_seed(seed)
        table = catalog.stages
        self.need = table[:, 6:8].astype(np.int64)
        service = torch.tensor(table[:, 0], dtype=torch.long)
        self.register_buffer("service", service)
        self.register_buffer("spec", torch.tensor(table[:, [1,2,6,7]]/[2,3,24,328], dtype=torch.float32))
        order = torch.tensor(table[:,1], dtype=torch.float32)
        offset = order[None]-order[:,None]
        same = service[None] == service[:,None]
        self.register_buffer("edge", torch.stack([offset, same.float()], -1))
        self.register_buffer("adjacent", same & (offset.abs() <= 1))
        self.temporal = nn.GRU(2, 8, batch_first=True)
        self.host = nn.Linear(13, dim)
        self.stage = nn.Linear(14, dim)
        self.service_id = nn.Embedding(8, dim)
        self.routing = Routing(routes, catalog.links[:,2], dim)
        self.chain = GraphAttention(dim, 2)
        self.grid = nn.Sequential(nn.Linear(3*dim+9, dim), nn.SiLU(), nn.LayerNorm(dim))
    def forward(self, states):
        def batch(name):
            return torch.from_numpy(np.stack([getattr(s, name) for s in states]))
        b = len(states)
        valid = torch.tensor([s.valid for s in states])
        history = batch("history")
        raw = history.permute(0,2,3,1,4).reshape(-1,24,2)
        seq, _ = self.temporal(raw)
        end = (valid-1).clamp_min(0).repeat_interleave(256)
        z = seq[torch.arange(len(seq)),end].reshape(b,32,8,8)
        z = z * (valid > 0)[:,None,None,None]
        nodes = self.host(torch.cat([batch("nodes"), z.mean(2)], -1))
        demand = history[...,0].expm1().sum(1).transpose(1,2)[:,self.service]
        nodes, spatial, paths = self.routing(nodes, batch("links"), demand)
        stages = self.stage(torch.cat([self.spec.expand(b,-1,-1),batch("work"),
                                      z.mean(1)[:, self.service]], -1))
        stages = self.chain(stages+self.service_id(self.service), self.edge, self.adjacent)
        x = self.grid(torch.cat([nodes[:,None].expand(-1,22,-1,-1),
                                 stages[:,:,None].expand(-1,-1,32,-1), spatial,
                                 z.transpose(1,2)[:,self.service], batch("previous")[...,None]], -1))
        return x, paths



class AgentD(Encoder):
    """One forward call emits the final binary graph, not a proposal."""
    def __init__(self,catalog,routes,seed,dim=32):
        super().__init__(catalog,routes,seed,dim)
        self.cross = nn.MultiheadAttention(dim,4,batch_first=True)
        self.global_norm = nn.LayerNorm(dim)
        self.policy = GraphAction(dim,self.need)
        self.value = nn.Sequential(nn.Linear(dim+4,48),nn.SiLU(),nn.Linear(48,2))
        self.baseline = nn.Sequential(nn.Linear(2*dim+36,48),nn.SiLU(),nn.Linear(48,2))
        self.given_count = nn.Sequential(nn.Linear(2*dim+37,48),nn.SiLU(),nn.Linear(48,2))
        self.sharing = ResourceAttention(dim,catalog)
        for head in (self.value,self.baseline,self.given_count):
            nn.init.zeros_(head[-1].bias)
            nn.init.zeros_(head[-1].weight)

    def encode(self,states):
        x,paths = super().forward(states)
        pooled = x.mean(2)
        context,_ = self.cross(pooled,pooled,pooled,need_weights=False)
        return self.global_norm(x+context[:,:,None]),paths

    def state_value(self,x,clock):
        # The clock is pre-action training information only. No actor path.
        return self.value(torch.cat([x.detach().mean((1,2)),clock],-1))

    def baselines(self,x,matrix,domain,clock=None):
        if clock is None:
            clock = x.new_zeros((len(x),4))
        # No current row can influence its own unconditional baseline.
        # Row i's location baseline can additionally see its chosen count.
        x = x.detach()
        one = matrix.float()
        peers = 1-torch.eye(22)
        others = peers @ one
        context = peers @ (x*one[...,None]).sum(2)
        local = (x*domain[...,None]).sum(2)/domain.sum(2,keepdim=True)
        z = torch.cat([local,context/22,others/22,clock[:,None].expand(-1,22,-1)],-1)
        v = self.state_value(x,clock)[:,None]
        by_stage = self.baseline(z)
        given = self.given_count(torch.cat([z,one.sum(2,keepdim=True)/32],-1))
        return torch.cat([v,by_stage,given],1)

    def forward(self,states,keys=None,clock=None):
        x,paths = self.encode(states)
        caps = torch.tensor(np.stack([s.caps for s in states]))
        result = self.policy(x,caps,keys)
        if self.training:
            result.values = self.baselines(x,result.matrix,result.available,clock)
            result.shared = self.sharing(x,paths,self.routing.routes,result.matrix.float())
        return result

    @torch.no_grad()
    def act(self,obs,valid,frame):
        from .distribution import generate
        return generate(self,[State.read(obs,valid,frame)])[0][0]


class ResourceAttention(nn.Module):
    """Training-only sharing prediction from all edges of the executed graph."""
    def __init__(self,dim,catalog):
        super().__init__()
        self.unit = nn.Sequential(nn.Linear(dim+1,dim),nn.SiLU(),nn.LayerNorm(dim))
        self.send = nn.Linear(dim,8)
        self.receive = nn.Linear(dim,8)
        self.load = nn.Linear(dim,1)
        self.wire = nn.Sequential(nn.Linear(2,12),nn.SiLU(),nn.Linear(12,1))
        self.register_buffer("band",torch.as_tensor(catalog.links[:,2]/1000,dtype=torch.float32))

    def forward(self,x,paths,routes,matrix):
        columns = (x*matrix[...,None]).sum(1)
        cols = self.unit(torch.cat([columns,matrix.sum(1)[...,None]],-1))
        cpu = self.load(cols).squeeze(-1).sigmoid()
        flow = self.send(cols) @ self.receive(cols).transpose(1,2)
        intensity = torch.nn.functional.softplus(flow/8-paths[...,1])
        hops = intensity.flatten(1) @ routes.reshape(1024,104)
        wire = self.wire(torch.stack([hops.log1p(),self.band.expand_as(hops)],-1)).squeeze(-1).sigmoid()
        return torch.cat([cpu,wire],1)
