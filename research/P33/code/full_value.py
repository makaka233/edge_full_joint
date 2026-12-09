"""P33: differentiable, resource-interaction-aware value of a COMPLETE 28x32 layout.

Inputs are observables at decision time and the actual binary matrix, never the
post-simulation reward. Trained on paired *native physical* Reward deltas, with
identical exogenous requests. This module makes NO placement decisions at test
or inference time and changes neither the physical simulation nor the decoder.
"""
from __future__ import annotations
from dataclasses import dataclass
import numpy as np
import torch
from torch import nn

DTYPE = torch.float32


def t(x):
    return torch.as_tensor(np.asarray(x), dtype=DTYPE)


@dataclass
class Observation:
    cpu_seconds: torch.Tensor          # K,N required computation time
    stage_rate: torch.Tensor           # K requests/s estimate
    stage_origin: torch.Tensor         # K,N demand rate by access node
    footprint: torch.Tensor           # K,2
    capacity: torch.Tensor            # N,2
    node_cpu: torch.Tensor            # N
    path: torch.Tensor                # N,N wired path seconds per Mbit
    output_mbit: torch.Tensor         # K
    chain_edges: tuple                # consecutive stage indexes
    start_node_fraction: torch.Tensor # K,N weighted incoming ingress


def observe(env):
    w=env.w
    demand=np.asarray(w.node_demand(),dtype=float)
    sources=demand[:,np.asarray(w.stage_service,dtype=int)].T
    rate=sources.sum(axis=1)
    ingress=(sources @ np.asarray(w.path_seconds_per_mbit))/(np.maximum(rate[:,None],1e-8))
    edges=[]
    for chain in w.c.services:
        edges.extend((int(a),int(b)) for a,b in zip(chain[:-1],chain[1:]))
    node_cpu=np.asarray(w.nodes[:,0],dtype=float)
    seconds=np.asarray(w.stage_node_work,dtype=float)/node_cpu[None,:]
    return Observation(
        cpu_seconds=t(seconds),stage_rate=t(rate),stage_origin=t(sources),
        footprint=t(env.spec),capacity=t(env.capacity),
        node_cpu=t(node_cpu),path=t(w.path_seconds_per_mbit),
        output_mbit=t(np.asarray(w.stages)[:,1]),chain_edges=tuple(edges),
        start_node_fraction=t(ingress))


def matrix_features(o:Observation, x:torch.Tensor):
    """Soft extension on [0,1] for actor gradients; exact binary for evaluation.

    Expected loads are not outcomes or teacher decisions: they are differentiable
    non-learned physical descriptions of co-location and network competition.
    The trainable critic decides what they imply for actual net Reward.
    """
    x=x.reshape(28,32).to(dtype=DTYPE)
    replicas=x.sum(1).clamp(min=1e-3)
    fraction=x/replicas[:,None]
    rate=o.stage_rate
    # CPU service pressure from traffic shared over deployed sites (in seconds / second).
    load=(fraction*o.cpu_seconds*rate[:,None]).sum(0)
    mem=x.T@o.footprint
    used=mem/o.capacity.clamp(min=1e-4)
    stage_cpu=(fraction*o.cpu_seconds).sum(1)
    stage_ingress=(fraction*o.start_node_fraction).sum(1)*o.output_mbit
    chain_flow=[]
    for a,b in o.chain_edges:
        # Same-k latency interacting with next-k locations; includes link competition geometry.
        flow=(fraction[a]@o.path@fraction[b])*o.output_mbit[a]
        chain_flow.append(flow*rate[a])
    network= torch.stack(chain_flow).sum() if chain_flow else x.sum()*0.0
    u_cpu=load
    node_feat=torch.stack((
        load,load.square(),load.clamp(min=0.0).pow(3),used[:,0],used[:,1],
        x.sum(0)/28.0,o.node_cpu/o.node_cpu.mean(),
        (fraction*rate[:,None]).sum(0)/rate.sum().clamp(min=1e-4)
        ),dim=-1)
    stage_feat=torch.stack((
        (rate/rate.mean().clamp(min=1e-6)),
        replicas/32.0,
        stage_cpu*10.0,
        stage_ingress*10.0,
        ((fraction*o.cpu_seconds.square()).sum(1)-stage_cpu.square()).clamp(min=0).sqrt()*10.0,
        o.footprint[:,0]/o.capacity[:,0].mean(),
        o.footprint[:,1]/o.capacity[:,1].mean(),
        ),dim=-1)
    # Per-cell stage/node performance after *shared* node congestion is included.
    cell_feat=torch.stack((
        x, fraction,o.cpu_seconds*10.0,
        o.cpu_seconds*rate[:,None],
        u_cpu[None,:].expand_as(x),
        used[:,0][None,:].expand_as(x),
        used[:,1][None,:].expand_as(x),
        o.start_node_fraction*o.output_mbit[:,None]*10.0,
        rate[:,None].expand_as(x)/rate.mean().clamp(min=1e-5)
        ),dim=-1)
    globals=torch.stack((
        x.sum()/896.0,
        load.mean(),load.square().mean(),
        used[:,0].mean(),used[:,1].mean(),
        (stage_cpu*rate).sum()/rate.sum().clamp(min=1e-4)*10.0,
        (stage_ingress*rate).sum()/rate.sum().clamp(min=1e-4)*10.0,
        network/rate.sum().clamp(min=1e-4)*10.0,
    ))
    return node_feat,stage_feat,cell_feat,globals


def mlp(inp,hidden,out):
    return nn.Sequential(nn.Linear(inp,hidden),nn.SiLU(),nn.Linear(hidden,hidden),nn.SiLU(),nn.Linear(hidden,out))


class CompleteMatrixValue(nn.Module):
    """Permutation-aware shared node/stage/cell interactions plus global head.

    Q is trained only on paired differences of *system net Reward*, NOT expert
    placements or held-out test cases. One output describes a full matrix.
    """
    def __init__(self,width=48):
        super().__init__()
        self.node=mlp(8,width,12)
        self.stage=mlp(7,width,12)
        self.cell=mlp(9,width,12)
        self.head=mlp(12*3+8,width,1)

    def forward_features(self, node,stage,cell,global_feat,layout):
        # Batch dimension is optional; same computation supports actor gradients.
        single=node.ndim==2
        if single:
            node=node[None];stage=stage[None];cell=cell[None];global_feat=global_feat[None]
            layout=layout.reshape(1,28,32)
        else:layout=layout.reshape(-1,28,32)
        a=self.node(node).mean(dim=1)
        b=self.stage(stage).mean(dim=1)
        c=(self.cell(cell)*layout[:,:,:,None]).sum(dim=(1,2))/layout.sum(dim=(1,2),keepdim=False).clamp(min=1.0)[:,None]
        y=self.head(torch.cat([a,b,c,global_feat],dim=-1))[:,0]
        return y[0] if single else y

    def forward(self, obs:Observation, layout:torch.Tensor):
        n,s,c,g=matrix_features(obs,layout)
        return self.forward_features(n,s,c,g,layout)


def pair_loss(value,obs,base,other,reward_delta,weight=1.0):
    """Reward delta scaled by 100 for numerically useful regression.

    Identical initial state and request keys remove exogenous Reward variation.
    """
    target=torch.as_tensor(float(reward_delta)*100.0,dtype=DTYPE)
    estimate=value(obs,other)-value(obs,base)
    return torch.nn.functional.smooth_l1_loss(estimate,target,beta=.25)*weight,estimate.detach()


def decode_distance(env,scores,decode):
    mat=decode(env,scores.detach().cpu().numpy()).matrix
    return torch.tensor(mat.astype(float),dtype=DTYPE)
