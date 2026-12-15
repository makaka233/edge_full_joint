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


class CompletionOracle:
    """Exact storage completion for a canonical row/count/subset prefix.

    Greedy success is a certificate. Greedy failure is never infeasibility.
    MILP unknown/error raises instead of pruning an otherwise legal action.
    """
    def __init__(self,sizes,capacities):
        self.sizes=np.asarray(sizes,float);self.capacities=np.asarray(capacities,float)
        self.stages,self.nodes=len(self.sizes),len(self.capacities)
        self.cache={};self.calls=self.hits=self.milps=0

    def feasible(self,x,k,remaining,last=-1):
        from scipy.optimize import milp,Bounds,LinearConstraint
        from scipy.sparse import lil_matrix
        self.calls+=1
        key=(x.tobytes(),k,remaining,last)
        if key in self.cache:self.hits+=1;return self.cache[key]
        free=self.capacities-x.T@self.sizes
        if (free < -1e-8).any():return False
        rows=([k] if remaining else [])+list(range(k+1,self.stages))
        needs=np.array(([remaining] if remaining else [])+[1]*(self.stages-k-1))
        if not rows:return True
        sizes=self.sizes[rows]
        allowed=(free[None]+1e-9>=sizes[:,None]).all(2)
        for i,row in enumerate(rows):
            allowed[i]&=~x[row]
            if row==k:allowed[i]&=np.arange(self.nodes)>last
        ok=True
        if (allowed.sum(1)<needs).any() or (needs@sizes>free.sum(0)+1e-8).any():ok=False
        else:
            spare=free.copy();used=~allowed.copy()
            order=sorted(range(len(rows)),key=lambda i:(allowed[i].sum()/needs[i],-sizes[i].max()))
            for i in order:
                for _ in range(needs[i]):
                    fits=np.flatnonzero(~used[i]&(spare+1e-9>=sizes[i]).all(1))
                    if not len(fits):ok=False;break
                    j=fits[np.argmax((spare[fits]/np.maximum(sizes[i],1e-12)).min(1))]
                    spare[j]-=sizes[i];used[i,j]=True
                if not ok:break
            if not ok:
                self.milps+=1;m,n=len(rows),self.nodes
                a=lil_matrix((m+2*n,m*n))
                for i in range(m):
                    a[i,i*n:(i+1)*n]=1
                    for j in range(n):
                        a[m+j,i*n+j]=sizes[i,0];a[m+n+j,i*n+j]=sizes[i,1]
                lower=np.r_[needs,np.full(2*n,-np.inf)]
                upper=np.r_[needs,free[:,0],free[:,1]]
                result=milp(np.zeros(m*n),integrality=np.ones(m*n),
                    bounds=Bounds(0,allowed.ravel().astype(float)),
                    constraints=LinearConstraint(a.tocsr(),lower,upper))
                if result.status==2:ok=False
                elif not result.success:raise RuntimeError('Unknown completion: '+result.message)
                else:
                    witness=np.rint(result.x).reshape(m,n)
                    if (not np.array_equal(witness.sum(1),needs) or
                            (witness>allowed).any() or (witness.T@sizes>free+1e-7).any()):
                        raise ArithmeticError('Invalid completion certificate')
                    ok=True
        if len(self.cache)>=16384:self.cache.clear()
        self.cache[key]=bool(ok)
        return bool(ok)

    def count_mask(self,x,k):
        if x[k].any():raise ValueError('Count must precede this row')
        low,high=0,self.nodes
        # Feasible counts form 1..maximum: deleting optional copies preserves a completion.
        while low<high:
            middle=(low+high+1)//2
            if self.feasible(x,k,middle):low=middle
            else:high=middle-1
        return np.arange(1,self.nodes+1)<=low

    def node_mask(self,x,k,remaining,last):
        if remaining<1:raise ValueError('No remaining subset slot')
        free=self.capacities-x.T@self.sizes
        mask=(np.arange(self.nodes)>last)&~x[k]&(free+1e-9>=self.sizes[k]).all(1)
        for j in np.flatnonzero(mask):
            x[k,j]=True
            try:mask[j]=self.feasible(x,k,remaining-1,int(j))
            finally:x[k,j]=False
        return mask


class CanonicalPlacementPolicy(RelationalPlacementPPO):
    """D16: learned count then increasing node subset; one trace per matrix."""
    def __init__(self,width=32):
        super().__init__(width)
        self.oracle=CompletionOracle(np.column_stack((RAM_STAGE,SSD_STAGE)),
                                     np.column_stack((RAM_NODE,SSD_NODE)))
        self.quantity=nn.Sequential(nn.Linear(3*width+896+65,width),nn.Tanh(),nn.Linear(width,32))
        self.location_condition=nn.Sequential(nn.Linear(2*width+3,width),nn.Tanh(),nn.Linear(width,1))
        for head in (self.quantity,self.location_condition):
            nn.init.orthogonal_(head[-1].weight,gain=.01);nn.init.zeros_(head[-1].bias)

    def action(self,obs,generator=None,trace=None):
        stage,node,unused_value=self.encode(obs)
        context=self.construction_context(obs,stage,node,unused_value)
        related=context[0];cap=self.oracle.capacities;size=self.oracle.sizes
        x=np.zeros((28,32),bool);tokens=[];logps=[];entropies=[];prefixes=[];cursor=0
        def choose(logits,mask,prefix):
            nonlocal cursor
            if not mask.any():raise RuntimeError('No feasible canonical continuation')
            dist=torch.distributions.Categorical(logits=logits.masked_fill(~torch.as_tensor(mask),-torch.inf))
            if trace is None:a=int(torch.multinomial(dist.probs,1,generator=generator))
            else:
                if cursor>=len(trace):raise ValueError('Short canonical trace')
                a=int(trace[cursor])
            if a<0 or a>=len(mask) or not mask[a]:raise ValueError('Invalid canonical trace token')
            cursor+=1;tokens.append(a);logps.append(dist.log_prob(torch.tensor(a)));entropies.append(dist.entropy())
            prefixes.append((x.copy(),*prefix))
            return a
        for k in range(28):
            free=cap-x.T@size
            prefix=stage.new_tensor(x)
            features=torch.cat((related[k],stage.mean(0),(prefix.T@related).mean(0),
                prefix.flatten(),self.tensor(free/cap).flatten(),stage.new_tensor([k/28.])))
            # Count token is n-1; subsequent tokens are ascending physical node IDs.
            n=1+choose(self.quantity(features),self.oracle.count_mask(x,k),(k,0,0,-1,0))
            last=-1
            for remaining in range(n,0,-1):
                free=cap-x.T@size;active=np.arange(28)>=k
                logits,_=self.construction_logits(obs,stage,node,unused_value,x,free,cap,k,False,active,context)
                cond=torch.cat((related[k].expand(32,-1),node,
                    stage.new_tensor([n/32.,remaining/32.,(last+1)/32.]).expand(32,-1)),-1)
                logits=logits+self.location_condition(cond).squeeze(-1)
                j=choose(logits,self.oracle.node_mask(x,k,remaining,last),(k,n,remaining,last,1))
                x[k,j]=True;last=j
        if trace is not None and cursor!=len(trace):raise ValueError('Long canonical trace')
        if not legal(x):raise ArithmeticError('Canonical matrix is illegal')
        return dict(matrix=x,trace=tokens,logps=torch.stack(logps),entropy=torch.stack(entropies),prefixes=prefixes)


class PopArtReadout(nn.Module):
    """Scalar output-preserving target normalization; no reward clipping."""
    def __init__(self,width):
        super().__init__();self.linear=nn.Linear(width,1)
        self.register_buffer('mu',torch.tensor(0.,dtype=torch.float64))
        self.register_buffer('sigma',torch.tensor(1.,dtype=torch.float64))
        self.register_buffer('updates',torch.tensor(0,dtype=torch.int64))

    def forward(self,features):
        return self.linear(features).squeeze(-1).double()*self.sigma+self.mu

    @torch.no_grad()
    def rescale(self,targets,optimizer=None,beta=.1):
        y=torch.as_tensor(targets,dtype=torch.float64)
        if y.numel()<1 or not torch.isfinite(y).all():raise ValueError('Finite targets required')
        rate=1. if self.updates==0 else beta
        mu=(1-rate)*self.mu+rate*y.mean()
        second=(1-rate)*(self.sigma.square()+self.mu.square())+rate*y.square().mean()
        sigma=(second-mu.square()).clamp_min(1.).sqrt()
        ratio=self.sigma/sigma
        self.linear.weight.mul_(ratio)
        self.linear.bias.copy_((self.sigma*self.linear.bias.double()+self.mu-mu)/sigma)
        # Adam moments are coordinate-dependent; start a fresh readout optimizer
        # history after rescaling, rather than claim full optimizer invariance.
        if optimizer is not None:
            for p in self.linear.parameters():optimizer.state.pop(p,None)
        self.mu.copy_(mu);self.sigma.copy_(sigma);self.updates.add_(1)


class PrefixValue(nn.Module):
    """Independent full-state graph encoder plus explicit canonical prefix."""
    def __init__(self,width=32):
        super().__init__();self.encoder=RelationalPlacementPPO(width)
        # Only state/chain encoding is used by the critic, not policy heads.
        for name in ('cell','stop','value','relation_cell','relation_stop'):
            setattr(self.encoder,name,nn.Identity())
        self.prefix=nn.Sequential(nn.Linear(896+5,width),nn.Tanh())
        self.hidden=nn.Sequential(nn.Linear(7*width,width),nn.Tanh())
        self.output=PopArtReadout(width)

    def state_features(self,obs):
        stage,node,_=self.encoder.encode(obs)
        related=self.encoder.construction_context(obs,stage,node,None)[0]
        return torch.cat((stage.mean(0),stage.max(0).values,node.mean(0),node.max(0).values,
                          related.mean(0),related.max(0).values))

    def features(self,state,prefixes):
        rows=[]
        for x,k,n,remaining,last,mode in prefixes:
            rows.append(np.r_[x.ravel(),k/28.,n/32.,remaining/32.,(last+1)/32.,mode])
        prefix=self.prefix(torch.as_tensor(np.array(rows),dtype=state.dtype))
        return self.hidden(torch.cat((state.expand(len(rows),-1),prefix),-1))

    def forward(self,obs,prefixes):
        return self.output(self.features(self.state_features(obs),prefixes))


class GlobalAllocation:
    """Joint binary optimization of one sampled utility matrix; no row order."""
    def __init__(self,sizes,capacities):
        from scipy.sparse import lil_matrix
        from scipy.optimize import Bounds,LinearConstraint
        self.sizes=np.asarray(sizes,float);self.capacities=np.asarray(capacities,float)
        k,n=len(sizes),len(capacities);self.shape=(k,n)
        a=lil_matrix((k+2*n,k*n))
        for i in range(k):
            a[i,i*n:(i+1)*n]=1
            for j in range(n):
                a[k+j,i*n+j]=sizes[i,0];a[k+n+j,i*n+j]=sizes[i,1]
        allowed=(self.sizes[:,None]<=self.capacities[None]+1e-9).all(-1)
        self.bounds=Bounds(0,allowed.ravel().astype(float))
        self.constraints=LinearConstraint(a.tocsr(),np.r_[np.ones(k),np.full(2*n,-np.inf)],
                                         np.r_[np.full(k,np.inf),self.capacities.T.ravel()])

    def solve(self,scores):
        from scipy.optimize import milp
        scores=np.asarray(scores,float)
        if scores.shape!=self.shape or not np.isfinite(scores).all():raise ValueError('Finite utility matrix required')
        result=milp(-scores.ravel(),integrality=np.ones(scores.size),bounds=self.bounds,
                    constraints=self.constraints,options={'mip_rel_gap':0.})
        if result.status!=0 or not result.success:
            raise RuntimeError('Uncertified global optimum: '+result.message)
        x=np.rint(result.x).reshape(self.shape).astype(bool)
        if not x.any(1).all() or (x.T@self.sizes>self.capacities+1e-6).any():
            raise ArithmeticError('Invalid global allocation')
        return x,dict(objective=float((x*scores).sum()),gap=float(result.mip_gap),
                      nodes=int(result.mip_node_count))


class GlobalPlacementPolicy(RelationalPlacementPPO):
    """Gaussian latent policy pushed through a fixed global allocation map.

    logp is the density of utilities, NEVER the probability of the matrix.
    All legal matrices have positive support; no Gibbs/uniform claim.
    """
    def __init__(self,width=32):
        super().__init__(width)
        self.utility=nn.Sequential(nn.Linear(3*width,width),nn.SiLU(),nn.Linear(width,1))
        nn.init.zeros_(self.utility[-1].weight);nn.init.zeros_(self.utility[-1].bias)
        self.log_scale=nn.Parameter(torch.tensor(0.))
        self.allocator=GlobalAllocation(np.column_stack((RAM_STAGE,SSD_STAGE)),np.column_stack((RAM_NODE,SSD_NODE)))

    def distribution(self,obs):
        stage,node,value=self.encode(obs)
        related=self.construction_context(obs,stage,node,value)[0]
        features=torch.cat((stage[:,None].expand(-1,32,-1),node[None].expand(28,-1,-1),
                            related[:,None].expand(-1,32,-1)),-1)
        mean=self.utility(features).squeeze(-1)
        return torch.distributions.Normal(mean,self.log_scale.clamp(-3,3).exp())

    def action(self,obs,generator=None,latent=None):
        dist=self.distribution(obs)
        if latent is None:latent=(dist.loc+dist.scale*torch.randn(dist.loc.shape,generator=generator)).detach()
        else:latent=torch.as_tensor(latent,dtype=dist.loc.dtype).detach()
        x,certificate=self.allocator.solve(latent.cpu().numpy())
        return dict(matrix=x,latent=latent,logp=dist.log_prob(latent).sum(),certificate=certificate)


class DeploymentValue(nn.Module):
    """Action-conditioned finite-continuation value with trainable raw-feature MLP.

    Input remains full current state. Deterministic aggregates are function
    approximation features, not a replacement Markov state or queue truncation.
    Known deployment charges are subtracted exactly; positive delay is learned.
    """
    def __init__(self,features):
        super().__init__()
        self.register_buffer('center',torch.zeros(features))
        self.register_buffer('scale',torch.ones(features))
        self.net=nn.Sequential(nn.Linear(features,96),nn.SiLU(),nn.Linear(96,64),nn.SiLU(),nn.Linear(64,1))

    @staticmethod
    def features(obs,x):
        from simulation.topology import SERVICES
        x=np.asarray(x,float);old=np.asarray(obs['stage'][:,5:],float)
        work=obs['stage'][:,0];cpu=obs['node'][:,0]
        queue=np.zeros((28,4));resource=np.zeros((168,3))
        jobs=obs['jobs'];now=obs['meta'][0]
        if len(jobs):
            lookup=np.full((10,3),-1,int)
            for service,chain in enumerate(SERVICES):lookup[service,:len(chain)]=chain
            ids=lookup[jobs[:,4].astype(int),jobs[:,5].astype(int)]
            res=jobs[:,8].astype(int)
            remaining=np.maximum(0,jobs[:,13]-jobs[:,14]*(now-obs['resources'][res,2]))
            age=np.maximum(0,now-jobs[:,2])
            for j,v in enumerate((np.ones(len(jobs)),age,remaining,remaining*(res<32))):np.add.at(queue[:,j],ids,v)
            for j,v in enumerate((np.ones(len(jobs)),remaining,age)):np.add.at(resource[:,j],res,v)
        rates=obs['placement_rates'];demand=rates.sum(1)
        capacity=x@cpu;oldcapacity=old@cpu
        # Fixed positive denominators keep all overload magnitudes; no clipping.
        stage=np.column_stack((x.sum(1),old.sum(1),capacity,oldcapacity,demand,
             demand*work/np.maximum(capacity,1e-9),queue,
             queue[:,0]*work/np.maximum(capacity,1e-9),queue[:,2]/np.maximum(capacity,1e-9)))
        paths=obs['node'][:,32:64]
        locality=(rates*(paths@x.T).T/np.maximum(x.sum(1)[:,None],1)).sum(1)
        pair=[]
        for chain in SERVICES:
            for a,b in zip(chain[:-1],chain[1:]):
                pair.extend([(x[a]*x[b]).sum(),x[a]@paths@x[b]/max(1.,x[a].sum()*x[b].sum())])
        # Ledger rows vary with horizon; use fixed moments instead of padding.
        ledger=np.asarray(obs['ledger'])
        raw=np.r_[stage.ravel(),locality,pair,resource.ravel(),x.ravel(),old.ravel(),
                  obs['demand'].ravel(),obs['clock'].ravel(),
                  ledger.sum(0) if len(ledger) else np.zeros(5),obs['resources'][:,1],
                  (x.T@np.column_stack((RAM_STAGE,SSD_STAGE))).ravel()]
        return np.sign(raw)*np.log1p(np.abs(raw))

    @torch.no_grad()
    def calibrate_inputs(self,features):
        self.center.copy_(features.mean(0));self.scale.copy_(features.std(0,unbiased=False).clamp_min(.1))

    def forward(self,features):
        return self.net((features-self.center)/self.scale).squeeze(-1)

    def value(self,features,known_cost):
        return -torch.expm1(self(features)).clamp_min(0)-known_cost


class ContrastValue(nn.Module):
    """Reference value plus separately scaled, exactly anchored action contrast."""
    def __init__(self,features):
        super().__init__()
        self.base=DeploymentValue(features);self.effect=DeploymentValue(features)
        self.register_buffer('effect_scale',torch.tensor(1.))

    def forward(self,candidate,reference):
        base=self.base(reference)
        effect=self.effect_scale*(self.effect(candidate)-self.effect(reference))
        return base,effect

    def value(self,candidate,reference,cost):
        base,effect=self(candidate,reference)
        return -(torch.expm1(base).clamp_min(0)+effect)-cost

    @staticmethod
    def features(obs,x):
        # Geometry/competition descriptors, not 896 independent layout IDs.
        f=DeploymentValue.features(obs,x)
        from simulation.topology import SERVICES
        edge_features=2*sum(len(c)-1 for c in SERVICES)
        begin=28*12+28+edge_features+168*3
        compact=np.r_[f[:begin],f[begin+2*896:]]
        resources=np.zeros((32,2));jobs=obs['jobs'];now=obs['meta'][0]
        cpu=jobs[:,8]<32
        if cpu.any():
            nodes=jobs[cpu,8].astype(int)
            remain=np.maximum(0,jobs[cpu,13]-jobs[cpu,14]*(now-obs['resources'][nodes,2]))
            np.add.at(resources[:,0],nodes,1.);np.add.at(resources[:,1],nodes,remain)
        # Candidate installations on already busy CPUs interact with old work.
        interaction=np.asarray(x,float)@resources/np.maximum(np.asarray(x).sum(1)[:,None],1.)
        users=obs['users']
        source=np.r_[users.mean(0),users.std(0),users.max(0)] if len(users) else np.zeros(63)
        extra=np.r_[interaction.ravel(),source]
        return np.r_[compact,np.sign(extra)*np.log1p(np.abs(extra))]


class WorkloadValue(nn.Module):
    """Nonnegative delay model above a proven current-work completion bound.

    Calibrated for D17's frozen continuation. Congestion is a forecast feature,
    not a hard feasibility constraint or a bound on future arrival work.
    """
    def __init__(self):
        super().__init__()
        self.coefficients=nn.Parameter(torch.zeros(2))
        self.health=nn.Sequential(nn.Linear(4,8),nn.SiLU(),nn.Linear(8,1))

    @staticmethod
    def work_bound(obs):
        jobs=obs['jobs'];resources=obs['resources'];period,horizon,_,gamma=obs['clock']
        value=0.
        for resource in np.unique(jobs[:,8]).astype(int):
            selected=jobs[jobs[:,8]==resource]
            cohorts=(selected[:,2]//7200).astype(int)
            use=cohorts<int(horizon);selected=selected[use];cohorts=cohorts[use]
            if not len(selected):continue
            counts=obs['ledger'][cohorts,1]
            if (counts<=0).any():raise ValueError('Unclosed or missing target cohort')
            weights=10.*gamma**(cohorts-period)/counts
            work=np.maximum(0,selected[:,13]-selected[:,14]*(obs['meta'][0]-resources[resource,2]))
            # Smith's rule minimizes weighted completion time with all jobs
            # available now on a dedicated resource, no downstream/new work.
            order=np.argsort(work/weights,kind='stable')
            value+=float((np.cumsum(work[order])/resources[resource,1]*weights[order]).sum())
        return value

    @staticmethod
    def features(obs,x):
        from simulation.topology import SERVICES
        if tuple(obs['clock'][:2])!=(1.,3.):
            raise ValueError('Workload critic is calibrated only for D17 boundary 1 / horizon 3')
        rates=obs['placement_rates'];demand=rates.sum(1);work=obs['stage'][:,0]
        cpu=obs['node'][:,0];capacity=x@cpu;copies=x.sum(1)
        arrivals=sum(demand[c[0]] for c in SERVICES)
        ratio=demand*work/np.maximum(capacity,1e-9)
        # Fluid overload pressure over the next 7200 s; NOT a true-delay label.
        pressure=10*7200/(2*max(arrivals,1e-9))*np.sum(demand*np.maximum(ratio-1,0))
        compute=np.sum(demand*work*copies/np.maximum(capacity,1e-9))/max(arrivals,1e-9)
        paths=obs['node'][:,32:64];wire=0.
        for chain in SERVICES:
            first=chain[0];hosts=np.flatnonzero(x[first])
            wire+=np.sum(rates[first]*paths[:,hosts].min(1))*obs['stage'][first,1]
            for a,b in zip(chain[:-1],chain[1:]):
                wire+=demand[a]*paths[np.ix_(np.flatnonzero(x[a]),np.flatnonzero(x[b]))].mean()*obs['stage'][a,2]
        wire/=max(arrivals,1e-9)
        load=np.sum(demand*work)/cpu.sum()
        # Shared small feature network, no node/user identifiers or sparse job fingerprints.
        return np.r_[WorkloadValue.work_bound(obs),pressure,np.log1p([compute,wire,load,arrivals/100.])]

    def forward(self,features):
        c=torch.nn.functional.softplus(self.coefficients)
        return (1+c[0])*features[:,0]+c[1]*features[:,1]+torch.nn.functional.softplus(self.health(features[:,2:]).squeeze(-1))
