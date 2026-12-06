"""Physical and service-chain encodings for Gaussian placement."""
from dataclasses import dataclass
from math import sqrt

import numpy as np
import torch
from torch import nn

from edge_d.world import pair_features


@dataclass(frozen=True)
class Observation:
    nodes: torch.Tensor
    edges: torch.Tensor
    edge_index: torch.Tensor
    stages: torch.Tensor
    chain: torch.Tensor
    chain_edge: torch.Tensor
    pairs: torch.Tensor
    plan: torch.Tensor


def observe(env, sim, previous):
    w = env.w
    demand = w.node_demand()
    n, k = env.N, env.K
    edge = np.asarray(w.directed)
    cap = w.nodes[:, 0]
    active = env.old
    util = active.T @ env.spec / env.capacity
    cpu_work = np.array([r.outstanding() for r in sim.cpu]) if sim is not None else np.zeros(n)
    wire_work = np.array([r.outstanding() for r in sim.wired]) if sim is not None else np.zeros(len(edge))
    cpu_last = np.array([r["utilization"] for r in previous["cpu"]]) if previous is not None else np.zeros(n)
    wire_last = np.array([r["utilization"] for r in previous["wired"]]) if previous is not None else np.zeros(len(edge))
    dispatch = np.asarray(previous["dispatch_counts_by_stage_node"]) if previous is not None else np.zeros((k,n))
    seen = float(previous is not None)
    nodes = np.column_stack((np.log1p(w.nodes[:, :3]), util, np.log1p(cpu_work / cap), cpu_last,
                             np.log1p(w.user_counts) / 8., active.mean(0), np.log1p(demand), np.full(n, seen)))
    edges = np.column_stack((np.log1p(edge[:, 2]), np.log1p(wire_work / edge[:, 2]), wire_last,
                             1. / edge[:, 2], np.full(len(edge), seen)))
    pairs = [(a,b) for service in w.c.services for a,b in zip(service, service[1:])]
    par, nxt = np.asarray(pairs, dtype=int).T
    chain_pos, chain_size, out = np.zeros(k), np.zeros(k), np.zeros(k)
    out[par] = w.stages[nxt, 1]
    for service in w.c.services:
        chain_pos[service] = np.arange(len(service)) / max(1, len(service)-1)
        chain_size[service] = len(service) / 3.
    stages = np.column_stack((np.log1p(w.stages[:, :5]), np.log1p(out), np.log1p(demand.sum(0)[w.stage_service]),
                              active.mean(1), np.log1p(dispatch.sum(1) / 24.), chain_pos, chain_size, np.full(k, seen)))
    stage_demand = demand[:, w.stage_service].T
    entry = stage_demand @ w.path_seconds_per_mbit / np.maximum(stage_demand.sum(1)[:, None], 1e-9)
    layout = active / np.maximum(active.sum(1)[:, None], 1)
    prev_route, next_route = np.zeros((k,n)), np.zeros((k,n))
    prev_route[nxt] = (layout[par] @ w.path_seconds_per_mbit) * w.stages[nxt, 1, None]
    next_route[par] = (layout[nxt] @ w.path_seconds_per_mbit.T) * w.stages[nxt, 1, None]
    fee = env.cost["holding_weight"] * env.cost["resource_normalizer"] / n * (
        env.spec[:, None] / env.capacity[None]).sum(2)
    interactions = torch.cat((pair_features(env), torch.as_tensor(np.stack((
        entry * w.stages[:, 1, None], prev_route, next_route, fee * 1000.,
        np.log1p(dispatch / 24.), np.broadcast_to(np.log1p(cpu_work / cap), (k, n)),
        np.full((k,n), seen)), axis=-1), dtype=torch.float32)), dim=-1)
    f = lambda a: torch.as_tensor(a, dtype=torch.float32)
    return Observation(f(nodes), f(edges), torch.as_tensor(edge[:, :2].T.astype(np.int64)),
                       f(stages), torch.as_tensor(np.stack((par, nxt))), f(np.log1p(w.stages[nxt, 1, None])),
                       interactions, f(w.user_plan.summary(w.plan_period)))


class PhysicalAttention(nn.Module):
    """Edge-conditioned GATv2 with four independent heads."""
    def __init__(self,width=64):
        super().__init__()
        self.channels=width//4
        self.source = nn.Linear(width,width)
        self.target = nn.Linear(width,width)
        self.edge = nn.Linear(5,width)
        self.attention = nn.Parameter(torch.empty(4,self.channels))
        nn.init.xavier_uniform_(self.attention)
        self.norm = nn.LayerNorm(width)

    def forward(self, h, index, edge):
        source, target = index
        v = (self.source(h)[source] + self.edge(edge)).reshape(-1,4,self.channels)
        logits = (nn.functional.leaky_relu(v+self.target(h)[target].reshape(-1,4,self.channels), .2)*self.attention).sum(-1)
        dst = target[:,None].expand(-1,4)
        maximum = h.new_full((len(h),4), -torch.inf).scatter_reduce(0,dst,logits.detach(),reduce="amax")
        weights = (logits-maximum[target]).exp()
        weights = weights / h.new_zeros((len(h),4)).index_add(0,target,weights)[target]
        summed = h.new_zeros((len(h),4,self.channels)).index_add(0,target,v*weights[:,:,None])
        return self.norm(h + nn.functional.elu(summed.flatten(1)))


class ChainMessage(nn.Module):
    def __init__(self,width=64):
        super().__init__()
        self.predecessor = nn.Linear(width+1,width)
        self.successor = nn.Linear(width+1,width)
        self.norm = nn.LayerNorm(width)

    def forward(self, h, chain, edge):
        src, dst = chain
        a = self.predecessor(torch.cat((h[src],edge), dim=1))
        b = self.successor(torch.cat((h[dst],edge), dim=1))
        msg = torch.zeros_like(h).index_add(0,dst,a).index_add(0,src,b)
        return self.norm(h + nn.functional.silu(msg))


class GraphPlacement(nn.Module):
    def __init__(self, rank=0, *, cost_sensitive=False):
        super().__init__()
        self.rank = rank
        self.plan = nn.Sequential(nn.Linear(20,32), nn.SiLU())
        self.node = nn.Linear(20+32,64)
        self.stage = nn.Linear(12+32,64)
        self.physical = nn.ModuleList(PhysicalAttention() for _ in range(2))
        self.service = nn.ModuleList(ChainMessage() for _ in range(2))
        self.interaction = nn.Sequential(nn.Linear(128+26,64),nn.SiLU(),nn.Linear(64,64),nn.LayerNorm(64))
        self.global_controls = nn.Linear(64+32,8)
        self.stage_controls = nn.Linear(64+64,3)
        for head in (self.global_controls, self.stage_controls):
            nn.init.xavier_uniform_(head.weight,gain=.15)
            nn.init.zeros_(head.bias)
        if rank:
            self.factor_a = nn.Linear(128,rank)
            self.factor_b = nn.Linear(128,rank)
            for head in (self.factor_a,self.factor_b):
                nn.init.xavier_uniform_(head.weight,gain=.18)
                nn.init.zeros_(head.bias)
        if cost_sensitive:
            if rank!=2:
                raise ValueError("Cost head requires the original 212-dimensional policy")
            self.cost_head=nn.Linear(96,1)
            nn.init.xavier_uniform_(self.cost_head.weight,gain=.03)
            nn.init.zeros_(self.cost_head.bias)

    def forward(self, obs, *, plan_adjustment=None):
        plan = self.plan(obs.plan)
        if plan_adjustment is not None:
            plan=plan+plan_adjustment
        p = self.node(torch.cat((obs.nodes, plan.expand(len(obs.nodes),-1)),1))
        s = self.stage(torch.cat((obs.stages, plan.expand(len(obs.stages),-1)),1))
        for layer in self.physical:
            p = layer(p,obs.edge_index,obs.edges)
        for layer in self.service:
            s = layer(s,obs.chain,obs.chain_edge)
        pair = self.interaction(torch.cat((s[:,None].expand(-1,len(p),-1),
                                          p[None].expand(len(s),-1,-1),obs.pairs),2))
        stage = torch.cat((s,pair.mean(1)),1)
        joint=torch.cat((pair.mean((0,1)),plan))
        mean = torch.cat((self.global_controls(joint),
                          self.stage_controls(stage).flatten()))
        if self.rank:
            node = torch.cat((p,pair.mean(0)),1)
            mean = torch.cat((mean,.5*self.factor_a(stage).tanh().flatten(),.5*self.factor_b(node).tanh().flatten()))
        if hasattr(self,"cost_head"):
            mean=torch.cat((mean,self.cost_head(joint)))
        return mean


def preference(latent, stages=28, nodes=32, rank=2):
    a, b = np.split(latent[92:], [stages * rank])
    return a.reshape(stages,rank) @ b.reshape(nodes,rank).T / sqrt(rank)
