"""Two-component DDQN on consecutive global scheduling decisions."""
from copy import deepcopy

import numpy as np
import torch
from torch import nn
from torch.nn.functional import smooth_l1_loss

from edge_d._engine.edge_rl.agents import polyak
from edge_s.agent import SchedulingAgent,resource_advantage


class ComponentDueling(nn.Module):
    def __init__(self,original,initial_lambda):
        super().__init__()
        self.encoder=deepcopy(original.encoder)
        old=self.encoder[0]
        self.encoder[0]=nn.Linear(28,old.out_features)
        with torch.no_grad():
            self.encoder[0].weight.zero_()
            self.encoder[0].weight[:,:24].copy_(old.weight)
            self.encoder[0].bias.copy_(old.bias)
        self.advantage=nn.ModuleList(deepcopy(original.advantage) for _ in range(2))
        self.value=nn.ModuleList(deepcopy(original.value) for _ in range(2))
        with torch.no_grad():
            for heads in (self.advantage,self.value):
                heads[0][-1].weight.zero_()
                heads[0][-1].bias.zero_()
                heads[1][-1].weight.mul_(-1./initial_lambda)
                heads[1][-1].bias.mul_(-1./initial_lambda)

    def forward(self,x):
        h=self.encoder(x)
        pooled=h.mean(1)
        z=torch.cat((h,pooled[:,None].expand_as(h)),dim=-1)
        mask=x[:,:,7]
        a=torch.stack([head(z).squeeze(-1) for head in self.advantage],dim=-1)
        center=(a*mask[:,:,None]).sum(1,keepdim=True)/mask.sum(1)[:,None,None].clamp_min(1.)
        value=torch.cat([head(pooled) for head in self.value],dim=-1)
        return value[:,None,:]+a-center


def choose(q,mask,prior,multiplier):
    score=-q[:,:,0]-multiplier*q[:,:,1]
    score=score.masked_fill(~mask,-torch.inf)
    if multiplier==0.:
        tied=mask&(score==score.max(1,keepdim=True).values)
        return prior.masked_fill(~tied,-torch.inf).argmax(1)
    return score.argmax(1)


class SystemSchedulingAgent(SchedulingAgent):
    def __init__(self,seed,initial_lambda):
        super().__init__(seed,features=24,resource_q_prior=True)
        self.features=28
        self.initial_lambda=self.multiplier=initial_lambda
        self.online=ComponentDueling(self.online,initial_lambda)
        self.target=deepcopy(self.online).requires_grad_(False)
        self.optimizer=torch.optim.Adam(self.online.parameters(),lr=self.c.learning_rate)

    def prior(self,x):
        return resource_advantage(x,self.c.latency_ref_seconds)

    def q_components(self,x,target=False):
        q=(self.target if target else self.online)(x)
        return torch.stack((q[:,:,0],q[:,:,1]-self.prior(x)/self.initial_lambda),dim=-1)

    def scheduler(self,rng,epsilon=0.):
        @torch.no_grad()
        def act(obs,mask):
            if rng.random()<epsilon:
                a=int(rng.choice(np.flatnonzero(mask)))
            else:
                x=torch.as_tensor(obs[None])
                a=int(choose(self.q_components(x),torch.as_tensor(mask[None]),self.prior(x),self.multiplier).item())
            if not mask[a]:
                raise ValueError("Illegal system scheduler action")
            self.actions+=1
            return a
        return act

    def update(self,batch):
        def tensor(values,dtype=torch.float32):
            return torch.as_tensor(np.asarray(values),dtype=dtype)
        x=tensor([t.first.obs for t in batch])
        nx=tensor([t.next_obs for t in batch])
        nm=tensor([t.next_mask for t in batch],torch.bool)
        action=tensor([t.first.action for t in batch],torch.long)
        reward=tensor([(t.cost,t.residual) for t in batch])
        discount=tensor([t.discount for t in batch])
        i=torch.arange(len(batch))
        with torch.no_grad():
            greedy=choose(self.q_components(nx),nm,self.prior(nx),self.multiplier)
            target=reward+discount[:,None]*self.q_components(nx,True)[i,greedy]
        predicted=self.q_components(x)[i,action]
        errors=(predicted-target).detach().abs().mean(0)
        loss=smooth_l1_loss(predicted,target)
        self.optimizer.zero_grad()
        loss.backward()
        gradient=nn.utils.clip_grad_norm_(self.online.parameters(),10.,error_if_nonfinite=True)
        self.optimizer.step()
        polyak(self.target,self.online,self.c.tau)
        self.updates+=1
        return dict(s_loss=float(loss.detach()),s_grad_norm=float(gradient),
            s_cost_td=float(errors[0]),s_constraint_td=float(errors[1]),
            s_nonzero_charge=float((reward.abs().sum(-1)>0).float().mean()))
