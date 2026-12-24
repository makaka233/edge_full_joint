"""Independent shared cost/risk trunk for h and (h,Y)."""
import torch
from torch import nn
from torch.nn import functional as F


def features(h,scores):
    # Both unsampled component representations. No sampled z, posterior or action.
    return (scores.hidden.detach().mean(0),h.split.detach(),h.clock.detach(),
            h.risk_bins.detach(),h.links.detach())


class Critic(nn.Module):
    def __init__(self):
        super().__init__()
        self.cell = nn.Sequential(nn.Linear(128,32),nn.SiLU())
        self.node = nn.Sequential(nn.Linear(32+2+7+1,16),nn.SiLU())
        self.trunk = nn.Sequential(nn.Linear(32*16+3+8+104*2,64),nn.SiLU())
        self.cost = nn.Linear(64,1)
        self.risk = nn.Linear(64,1)

    def forward(self,history,counts=None):
        x,split,clock,bins,links = history
        valid = counts is not None
        if valid and (counts.shape!=(7,32) or counts.dtype!=torch.long or (counts<0).any()):
            raise ValueError("expected physical group-by-node counts")
        y = counts.T.to(x) if valid else x.new_zeros(32,7)
        flag = x.new_full((32,1),float(valid))
        cells = self.cell(x).mean(0)
        nodes = self.node(torch.cat((cells,split,y,flag),1))
        joint = self.trunk(torch.cat((nodes.flatten(),clock,bins,links.flatten())))
        return torch.cat((F.softplus(self.cost(joint)),self.risk(joint)))


def values(raw):
    return torch.stack((raw[...,0],raw[...,1].sigmoid()),dim=-1)


def value_loss(raw,target):
    # Same detached cost and failure target for both conditions.
    target = target.detach().expand_as(raw)
    cost = ((raw[:,0]-target[:,0])/30.).square()
    risk = F.binary_cross_entropy_with_logits(raw[:,1],target[:,1],reduction="none")
    return torch.stack((cost,risk),dim=1)
