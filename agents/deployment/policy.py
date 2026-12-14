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
