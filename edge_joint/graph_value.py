"""Independent graph value components in the original physical reward units."""
from math import log,log1p

import torch
from torch import nn
from torch.nn.functional import smooth_l1_loss

from edge_joint.graph_placement import ChainMessage,GraphPlacement,PhysicalAttention
from edge_joint.joint_timing import bootstrap_returns


VALUE_SCALES=(8.,4.)


class ConditionedPlacement(GraphPlacement):
    def __init__(self,base,reference):
        super().__init__(rank=2)
        self.load_state_dict(base.state_dict())
        self.lambda_direction=nn.Parameter(torch.zeros(32))
        self.reference=reference

    def forward(self,obs,multiplier):
        offset=log1p(multiplier/self.reference)-log(2.)
        return super().forward(obs,plan_adjustment=offset*self.lambda_direction)


class GraphValue(nn.Module):
    def __init__(self):
        super().__init__()
        width=32
        self.plan=nn.Sequential(nn.Linear(20,16),nn.SiLU())
        self.node=nn.Linear(20+16,width)
        self.stage=nn.Linear(12+16,width)
        self.physical=PhysicalAttention(width)
        self.chain=ChainMessage(width)
        self.interaction=nn.Sequential(nn.Linear(2*width+26,width),nn.SiLU(),nn.LayerNorm(width))
        self.value=nn.Sequential(nn.Linear(4*width+16+12,width),nn.SiLU(),nn.Linear(width,2))
        self.register_buffer("scale",torch.tensor(VALUE_SCALES))

    def forward(self,obs,macro):
        plan=self.plan(obs.plan)
        node=self.node(torch.cat((obs.nodes,plan.expand(len(obs.nodes),-1)),dim=-1))
        stage=self.stage(torch.cat((obs.stages,plan.expand(len(obs.stages),-1)),dim=-1))
        node=self.physical(node,obs.edge_index,obs.edges)
        stage=self.chain(stage,obs.chain,obs.chain_edge)
        pair=self.interaction(torch.cat((stage[:,None,:].expand(-1,len(node),-1),
                                        node[None,:,:].expand(len(stage),-1,-1),obs.pairs),dim=-1))
        summary=torch.cat((node.mean(0),node.max(0).values,stage.mean(0),pair.mean((0,1)),plan,macro))
        return self.value(summary)*self.scale

    def loss(self,values,targets):
        components=smooth_l1_loss(values/self.scale,targets/self.scale,reduction="none").mean(0)
        return components.mean(),components


def returns(rows,gamma,bootstrap):
    return torch.stack([bootstrap_returns([row["constraint"][key] for row in rows],gamma,float(bootstrap[i]))
                        for i,key in enumerate(("c","causal_g"))],dim=-1)


def mix(components,multiplier):
    return -components[...,0]-multiplier*components[...,1]


def legacy_components(gate,macro):
    h=gate.hidden(macro)
    a,b=gate.value.weight[0].split(h.shape[-1])
    drift=(h*b).sum(-1)
    return torch.stack((-(h*a).sum(-1)-gate.value.bias[0]+drift,-drift/gate.reference),dim=-1)
