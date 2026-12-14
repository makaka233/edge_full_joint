"""Native 7200-second placement network and original legal deployment decoders.

These definitions preserve the migrated DirectMatrix/P8 mathematical contract.
There is no policy update or simulation at module import time.
"""
from __future__ import annotations

import numpy as np
import torch
from torch import nn

from simulation.reward import (
    legal, RAM_STAGE, SSD_STAGE, RAM_NODE, SSD_NODE,
)


class DirectMatrix39(nn.Module):
    """Original DirectMatrixPolicy network shape and Gaussian score semantics."""
    def __init__(self):
        super().__init__()
        self.cell_bias=nn.Parameter(torch.empty(28,32))
        self.skip=nn.Linear(39,1,bias=False)
        self.network=nn.Sequential(nn.Linear(39,24),nn.Tanh(),nn.Linear(24,1,bias=False))
        self.finish=nn.Parameter(torch.zeros(()))
        nn.init.normal_(self.cell_bias,std=.75)
        nn.init.zeros_(self.skip.weight)
        nn.init.xavier_uniform_(self.network[-1].weight,gain=.05)

    def forward(self,features):
        assert features.shape==(28,32,39)
        return (self.cell_bias+(self.skip(features)+self.network(features)).squeeze(-1)-self.finish).flatten()


class CompetitionMatrix39(nn.Module):
    """Opt-in D branch. No change to the DirectMatrix39 training default."""
    def __init__(self, base, *, peers=True):
        super().__init__()
        self.base = base
        self.peers = peers
        self.gate = nn.Sequential(nn.Linear(41, 16), nn.SiLU(), nn.Linear(16, 8), nn.Sigmoid())
        self.encode = nn.Sequential(nn.Linear(49, 24), nn.SiLU(), nn.Linear(24, 16), nn.SiLU())
        self.pressure = nn.Linear(16, 1)
        self.score = nn.Linear(17, 2)
        # Both arms start with the exact same action distribution as the base.
        nn.init.zeros_(self.score.weight)
        nn.init.zeros_(self.score.bias)

    def messages(self, f):
        """Use only prior placement and the original observation channels."""
        if f.shape[-3:] != (28, 32, 39):
            raise ValueError('Expected placement features (...,28,32,39)')
        x, cpu = f[..., 11], 20*f[..., 5]
        demand = (2*f[..., 0])*(8*f[..., 9])
        if self.peers:
            supply = (x*cpu).sum(-1, keepdim=True)
        else:
            # Local ablation has replica counts, but cannot see remote CPUs.
            supply = 32*f[..., 12]*cpu
        alternative = (supply-x*cpu).clamp_min(0.)
        claim = demand/torch.where(supply>0, supply, torch.ones_like(supply))
        claim = torch.where(supply>0, claim, 0.)
        local = torch.cat((f, torch.log1p(torch.stack((alternative/20, claim), -1))), -1)
        gate = self.gate(local)
        if not self.peers:
            return alternative, claim, gate*claim.unsqueeze(-1)
        load = x*claim
        message = gate*load.unsqueeze(-1)
        return (alternative, load.sum(-2, keepdim=True)-load,
                message.sum(-3, keepdim=True)-message)

    def context(self, f):
        other, pressure, peers = self.messages(f)
        physical = torch.cat((torch.stack((other/20, pressure), -1), peers), -1)
        hidden = self.encode(torch.cat((f, torch.log1p(physical)), -1))
        return torch.cat((hidden, self.pressure(hidden)), -1)

    def forward(self, features):
        base = self.base(features)
        stage, site = self.score(self.context(features)).unbind(-1)
        delta = stage.mean(-1, keepdim=True)+(site-site.mean(-1, keepdim=True))
        return base+delta.flatten()


def decode_gaussian_scores(scores):
    """Original DirectMatrixPolicy.decode_scores coverage-first RAM/SSD projection.

    True speculative additions only if score>0, no replica quotas. In the
    unlikely event greedy coverage fails, independent complete-construction
    fallback is explicit; it must not be silently treated as an identical decoder.
    """
    scores=np.asarray(scores,np.float64).reshape(28,32)
    order=np.argsort(-scores.flatten(),kind='stable')
    x=np.zeros((28,32),dtype=bool)
    free=np.column_stack((RAM_NODE,SSD_NODE)).copy()
    size=np.column_stack((RAM_STAGE,SSD_STAGE))
    missing=set(range(28))
    for idx in order:
        k,n=divmod(int(idx),32)
        if k in missing and np.all(size[k]<=free[n]+1e-9):
            x[k,n]=True;free[n]-=size[k];missing.remove(k)
            if not missing:break
    if missing:
        raise RuntimeError('Coverage-first greedy decoder infeasible; must use full can_complete fallback')
    for idx in order:
        if scores.flatten()[idx]<=0:break
        k,n=divmod(int(idx),32)
        if not x[k,n] and np.all(size[k]<=free[n]+1e-9):
            x[k,n]=True;free[n]-=size[k]
    if not legal(x):raise AssertionError('Illegal final D matrix')
    return x


def can_complete(matrix):
    """Source P8 greedy certificate + exact MILP fallback (feasibility, not action pool)."""
    from scipy.optimize import milp,Bounds,LinearConstraint
    from scipy.sparse import lil_matrix
    sizes=np.column_stack((RAM_STAGE,SSD_STAGE))
    capacity=np.column_stack((RAM_NODE,SSD_NODE))
    remaining=capacity-matrix.T@sizes
    if np.any(remaining < -1e-8):return False
    missing=np.flatnonzero(~matrix.any(1))
    if not len(missing):return True
    specs=sizes[missing]
    slots=np.floor(np.maximum(remaining,0)/specs.max(0)).min(1).sum()
    if slots>=len(missing):return True
    order=np.argsort(-np.max(specs/np.maximum(remaining.max(0),1e-9),axis=1))
    free=remaining.copy()
    for index in order:
        fits=np.flatnonzero((free+1e-9 >= specs[index]).all(1))
        if not len(fits):break
        n=fits[np.argmax((free[fits]/np.maximum(specs[index],1e-9)).min(1))]
        free[n]-=specs[index]
    else:return True
    m,n=len(missing),32
    a=lil_matrix((m+2*n,m*n),dtype=float)
    for i in range(m):
        a[i,i*n:(i+1)*n]=1
        for v in range(n):
            a[m+v,i*n+v]=specs[i,0];a[m+n+v,i*n+v]=specs[i,1]
    lower=np.r_[np.ones(m),np.full(2*n,-np.inf)]
    upper=np.r_[np.ones(m),remaining[:,0],remaining[:,1]]
    fits=(remaining[None,:,:]+1e-9>=specs[:,None,:]).all(2).ravel()
    result=milp(np.zeros(m*n),integrality=np.ones(m*n),
        bounds=Bounds(0,fits.astype(float)),
        constraints=LinearConstraint(a.tocsr(),lower,upper))
    if result.status==2:return False
    if not result.success:raise RuntimeError(f'MILP feasibility unknown: {result.message}')
    return True


def decode_scores_original(values):
    """DirectMatrixPolicy.decode_scores with source can_complete backtracking."""
    values=np.asarray(values,dtype=float)
    if values.shape not in ((28,32),(896,)) or not np.isfinite(values).all():
        raise ValueError('Expected complete 28x32 finite latent')
    values=values.reshape(-1);order=np.argsort(-values,kind='stable')
    sizes=np.column_stack((RAM_STAGE,SSD_STAGE))
    cap=np.column_stack((RAM_NODE,SSD_NODE))
    def cover(certify):
        matrix=np.zeros((28,32),dtype=bool);free=cap.copy();missing=np.ones(28,bool)
        remaining=28
        for idx in order:
            stage,node=divmod(int(idx),32)
            if not missing[stage] or np.any(sizes[stage]>free[node]+1e-9):continue
            matrix[stage,node]=True
            if certify and not can_complete(matrix):
                matrix[stage,node]=False;continue
            missing[stage]=False;remaining-=1;free[node]-=sizes[stage]
            if remaining==0:break
        return matrix,free,remaining
    matrix,free,remaining=cover(False)
    if remaining:
        matrix,free,remaining=cover(True)
        if remaining:raise RuntimeError('No legal layout covers every stage')
    for idx in order:
        if values[idx]<=0:break
        stage,node=divmod(int(idx),32)
        if not matrix[stage,node] and np.all(sizes[stage]<=free[node]+1e-9):
            matrix[stage,node]=True;free[node]-=sizes[stage]
    if not legal(matrix):raise AssertionError('DirectMatrix produced illegal matrix')
    return matrix


class JointPlacementPPO(nn.Module):
    """D12. Full-state set encoder and masked autoregressive matrix policy.

    Observation arrays retain all current job/source records. Learned pooling
    is a policy approximation, not a claim that pooled features are Markov.
    Coverage is certified by storage feasibility only, never CPU/reward rules.
    """
    def __init__(self, width=32):
        super().__init__()
        self.width = width
        def mlp(n):
            return nn.Sequential(nn.Linear(n,width),nn.Tanh(),nn.Linear(width,width),nn.Tanh())
        self.sets = nn.ModuleDict({k:mlp(n) for k,n in
                                  [('jobs',16),('resources',6),('users',21),('ledger',5)]})
        self.context = mlp(4*(2*width+1)+55+4+4)
        self.stage = mlp(5+32)
        self.node = mlp(4+28+32)
        layer = nn.TransformerEncoderLayer(width,4,2*width,dropout=0.,batch_first=True)
        self.joint = nn.TransformerEncoder(layer,1,enable_nested_tensor=False)
        self.cell = nn.Sequential(nn.Linear(2*width+5,width),nn.Tanh(),nn.Linear(width,1))
        self.stop = nn.Sequential(nn.Linear(width+2,width),nn.Tanh(),nn.Linear(width,1))
        self.value = nn.Sequential(nn.Linear(width,width),nn.Tanh(),nn.Linear(width,1))
        nn.init.orthogonal_(self.cell[-1].weight,gain=.01)
        nn.init.zeros_(self.cell[-1].bias)
        nn.init.orthogonal_(self.stop[-1].weight,gain=.01)
        # A broad untrained prior; no deployment, training weights or CPU rule.
        nn.init.constant_(self.stop[-1].bias,np.log(4.))

    @staticmethod
    def tensor(x):
        x=torch.as_tensor(np.asarray(x),dtype=torch.float32)
        return torch.sign(x)*torch.log1p(x.abs())

    def encode(self,obs):
        parts=[]
        for name,encoder in self.sets.items():
            raw=self.tensor(obs[name])
            if len(raw):
                z=encoder(raw)
                parts.extend((z.mean(0),z.max(0).values,z.new_tensor([np.log1p(len(z))])))
            else:
                parts.extend((raw.new_zeros(self.width),raw.new_zeros(self.width),raw.new_zeros(1)))
        parts.extend(self.tensor(obs[k]).flatten() for k in ('demand','meta','clock'))
        context=self.context(torch.cat(parts))
        stage=self.stage(self.tensor(obs['stage']))+context
        node=self.node(self.tensor(obs['node']))+context
        joint=self.joint(torch.cat((stage,node))[None])[0]
        return joint[:28],joint[28:],self.value(context).squeeze()

    def construction_context(self,obs,stage,node,value):
        return None

    def construction_logits(self,obs,stage,node,value,x,free,cap,k,coverage,active,context):
        extra=np.column_stack((free/cap,np.full(32,x[k].mean()),x.mean(0),x[k]))
        features=torch.cat((stage[k].expand(32,-1),node,self.tensor(extra)),-1)
        logits=self.cell(features).squeeze(-1)
        stop=self.stop(torch.cat((stage[k],value.new_tensor([x[k].mean(),x.mean()])))).reshape(1)
        return logits,stop

    def action(self,obs,generator=None,trace=None,greedy=False):
        stage,node,value=self.encode(obs)
        context=self.construction_context(obs,stage,node,value)
        x=np.zeros((28,32),bool)
        size=np.column_stack((RAM_STAGE,SSD_STAGE))
        cap=np.column_stack((RAM_NODE,SSD_NODE))
        free=cap.copy()
        active=np.ones(28,bool)
        tokens=[];logps=[];entropies=[];cursor=0
        # A fixed round-robin order makes the conditional likelihood exact and
        # gives all stages a chance to add replicas before the next round.
        def choose(k,coverage):
            nonlocal cursor
            feasible=(size[k]<=free+1e-9).all(1)&~x[k]
            if coverage:
                for n in np.flatnonzero(feasible):
                    x[k,n]=True
                    feasible[n]=can_complete(x)
                    x[k,n]=False
                if not feasible.any():raise RuntimeError('No completion for coverage prefix')
            logits,stop=self.construction_logits(obs,stage,node,value,x,free,cap,k,coverage,active,context)
            mask=torch.as_tensor(np.r_[feasible,not coverage])
            dist=torch.distributions.Categorical(logits=torch.cat((logits,stop)).masked_fill(~mask,-torch.inf))
            if trace is None:
                a=int(dist.logits.argmax()) if greedy else int(torch.multinomial(dist.probs,1,generator=generator))
            else:
                if cursor>=len(trace):raise ValueError('Short autoregressive trace')
                a=int(trace[cursor])
            if a<0 or a>32 or not mask[a]:raise ValueError('Invalid replay token')
            cursor+=1;tokens.append(a)
            logps.append(dist.log_prob(torch.tensor(a)));entropies.append(dist.entropy())
            if a<32:x[k,a]=True;free[a]-=size[k]
            return a
        for k in range(28):choose(k,True)
        active=np.ones(28,bool)
        while active.any():
            for k in np.flatnonzero(active):
                if choose(int(k),False)==32:active[k]=False
        if trace is not None and cursor!=len(trace):raise ValueError('Long autoregressive trace')
        if not legal(x):raise RuntimeError('Autoregressive legality')
        return x,tokens,torch.stack(logps).sum(),torch.stack(entropies).sum(),value


class RelationalPlacementPPO(JointPlacementPPO):
    """D14: chain messages and full construction-prefix relations.

    Zero-initialized residual readouts pair the initial distribution exactly
    with D12. Extra features are observations, never action feasibility rules.
    """
    def __init__(self,width=32,chain=True,prefix=True):
        super().__init__(width)
        from simulation.native.inputs import SERVICES
        previous=np.zeros((28,28));following=np.zeros((28,28));service=np.zeros((28,10))
        for j,stages in enumerate(SERVICES['services']):
            service[stages,j]=1
            for a,b in zip(stages[:-1],stages[1:]):previous[b,a]=1;following[a,b]=1
        self.register_buffer('previous',torch.tensor(previous,dtype=torch.float32))
        self.register_buffer('following',torch.tensor(following,dtype=torch.float32))
        self.register_buffer('service',torch.tensor(service,dtype=torch.float32))
        self.chain_enabled,self.prefix_enabled=chain,prefix
        self.relation=nn.Sequential(nn.Linear(3*width+44,width),nn.Tanh(),nn.Linear(width,width),nn.Tanh())
        self.relation_cell=nn.Sequential(nn.Linear(5*width+12,width),nn.Tanh(),nn.Linear(width,1,bias=False))
        self.relation_stop=nn.Sequential(nn.Linear(4*width+4,width),nn.Tanh(),nn.Linear(width,1,bias=False))
        nn.init.zeros_(self.relation_cell[-1].weight)
        nn.init.zeros_(self.relation_stop[-1].weight)

    def construction_context(self,obs,stage,node,value):
        previous=self.previous if self.chain_enabled else torch.zeros_like(self.previous)
        following=self.following if self.chain_enabled else torch.zeros_like(self.following)
        rates=self.tensor(obs['placement_rates'])
        queues=self.tensor(obs['placement_queues'])
        related=self.relation(torch.cat((stage,previous@stage,following@stage,
                                         rates,self.service,queues[:,:2]),-1))
        return related,previous,following

    def construction_logits(self,obs,stage,node,value,x,free,cap,k,coverage,active,context):
        logits,stop=super().construction_logits(obs,stage,node,value,x,free,cap,k,coverage,active,context)
        related,previous,following=context
        prefix=value.new_tensor(x if self.prefix_enabled else np.zeros_like(x))
        counts=prefix.sum(1).clamp_min(1)
        placed=prefix@node/counts[:,None]
        occupied=prefix.T@related/prefix.sum(0).clamp_min(1)[:,None]
        prev=(previous@placed)[k];nxt=(following@placed)[k]
        progress=value.new_tensor(active)@related/value.new_tensor(active).sum().clamp_min(1)
        raw=obs['placement_rates'][k]
        paths=obs['node'][:,32:64]
        prev_nodes=(previous[k]@prefix).detach().numpy()
        next_nodes=(following[k]@prefix).detach().numpy()
        # Mean path serialization coefficients, not predictions of actual S routes.
        prev_path=prev_nodes@paths/max(1.,prev_nodes.sum())
        next_path=paths@next_nodes/max(1.,next_nodes.sum())
        prefix_np=prefix.detach().numpy()
        own=prefix_np[k]
        queues=obs['placement_node_queues']
        numeric=np.column_stack((raw,np.full(32,raw.sum()),queues,
            prev_path*obs['stage'][k,1],next_path*obs['stage'][k,2],
            prev_nodes,next_nodes,own,free/cap,np.full(32,float(coverage))))
        features=torch.cat((related[k].expand(32,-1),node,occupied,
                             prev.expand(32,-1),nxt.expand(32,-1),self.tensor(numeric)),-1)
        logits=logits+self.relation_cell(features).squeeze(-1)
        scalars=value.new_tensor([float(coverage),float(active.sum())/28,float(x[k].sum())/32,float(x.sum())/896])
        stop=stop+self.relation_stop(torch.cat((related[k],prev,nxt,progress,scalars))).reshape(1)
        return logits,stop
