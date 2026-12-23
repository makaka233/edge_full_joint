"""A stochastic bipartite-graph output layer. The only action is its final adjacency."""
from dataclasses import dataclass
from functools import lru_cache
import numpy as np
import torch
from torch import nn


@dataclass(frozen=True)
class Action:
    action: np.ndarray
    original: bytes | None


@dataclass
class Decision:
    matrix: torch.Tensor
    available: torch.Tensor
    latent: torch.Tensor
    quantity: torch.Tensor
    location: torch.Tensor
    values: torch.Tensor = None
    shared: torch.Tensor = None


@lru_cache(maxsize=4)
def alphabet(requirements, ram, ssd):
    """Static node vocabulary. Contains no scores, host IDs or execution labels."""
    bits = torch.zeros((1,len(requirements)),dtype=torch.bool)
    usage = torch.zeros((1,2),dtype=torch.long)
    for j, cost in enumerate(requirements):
        enlarged = usage+torch.tensor(cost)
        ok = (enlarged<=torch.tensor([ram,ssd])).all(1)
        other = bits[ok]
        other[:,j] = True
        bits = torch.cat([bits,other])
        usage = torch.cat([usage,enlarged[ok]])
    return bits.float(),usage


def categorical(logits,legal,uniform):
    if not legal.any(-1).all() or not torch.isfinite(logits).all():
        raise ArithmeticError("invalid categorical domain")
    law = logits.masked_fill(~legal,-torch.inf).log_softmax(-1)
    with torch.no_grad():
        if uniform is None:
            idx = law.argmax(-1)
        else:
            cdf = law.double().exp().cumsum(-1)
            total = cdf[..., -1]
            u = torch.minimum(uniform*total,torch.nextafter(total,torch.zeros_like(total)))
            idx = (cdf<=u[...,None]).sum(-1)
    return idx,law.gather(-1,idx[...,None]).squeeze(-1)


def ranking(logits,legal,k,uniform):
    """Parallel Gumbel ranking. Probability is for the ordered internal trace."""
    if not torch.isfinite(logits).all() or ((k<1)|(k>legal.sum(-1))).any():
        raise ArithmeticError("invalid ranking domain")
    with torch.no_grad():
        score = logits if uniform is None else logits-(-uniform.clamp_min(1e-30).log()).log()
        order = score.masked_fill(~legal,-torch.inf).argsort(dim=-1,descending=True,stable=True)
        take = torch.arange(logits.shape[-1]) < k[...,None]
        chosen = torch.zeros_like(legal).scatter(-1,order,take)
    # A finite sentinel keeps the backward pass finite on unselected suffixes.
    ordered = logits.double().masked_fill(~legal,-1e100).gather(-1,order)
    denom = ordered.flip(-1).logcumsumexp(-1).flip(-1)
    lp = torch.where(take,ordered-denom,0.).sum(-1)
    return order,chosen,lp


class GraphAction(nn.Module):
    """Shared random support followed by conditionally independent row actions."""
    def __init__(self,dim,need):
        super().__init__()
        self.requirements = tuple(map(tuple,need.tolist()))
        self.register_buffer("need",torch.as_tensor(need))
        self.role = nn.Linear(dim,1)
        self.host = nn.Linear(dim,1)
        self.capacity = nn.Linear(dim,1)
        self.count = nn.Linear(dim,32)
        self.location = nn.Linear(dim,1)
        self.query = nn.Linear(dim,8)
        self.keys = nn.Parameter(.1*torch.randn(32,8))
        self.peer = nn.Sequential(nn.Linear(3*dim,dim),nn.SiLU(),nn.LayerNorm(dim))
        for head in (self.role,self.host,self.capacity,self.count,self.location,self.query):
            nn.init.orthogonal_(head.weight,gain=.2)
            nn.init.zeros_(head.bias)

    def forward(self,x,caps,keys):
        n = len(x)
        if keys is not None and len(keys)!=n:
            raise ValueError("one random key required per scene")
        rng = None if keys is None else [np.random.default_rng(key) for key in keys]
        def noise(*shape):
            if rng is not None:
                return torch.tensor(np.stack([r.random(shape) for r in rng]))
        # A shared latent permutation guarantees every stage has a nonempty
        # domain. No member of that domain is required in the emitted graph.
        common = (caps>=self.need.amax(0)).all(-1)
        k = torch.full((n,),22)
        stage,_,lp1 = ranking(self.role(x.mean(2)).squeeze(-1),
                              torch.ones(n,22,dtype=torch.bool),k,noise(22))
        host,_,lp2 = ranking(self.host(x.mean(1)).squeeze(-1),common,k,noise(32))
        # Vocabulary index 22 means unrestricted host.
        marker = torch.full((n,32),22).scatter(1,host[:,:22],stage)
        masks,usage = alphabet(self.requirements,*caps.amax((0,1)).tolist())
        contains = torch.cat([masks.T.bool(),torch.ones(1,len(masks),dtype=torch.bool)])
        legal = contains[marker] & (usage[:,0]<=caps[...,0:1]) & (usage[:,1]<=caps[...,1:2])
        score = self.capacity(x).squeeze(-1).transpose(1,2) @ masks.T
        latent,lp3 = categorical(score,legal,noise(32))
        domain = masks[latent].transpose(1,2).bool()
        size = domain.sum(2)
        # Update all possible edges synchronously, with both endpoint contexts.
        visible = x*domain[...,None]
        rows = visible.sum(2)/size[...,None]
        hosts = visible.sum(1)/domain.sum(1).clamp_min(1)[...,None]
        h = self.peer(torch.cat([x,rows[:,:,None].expand_as(x),hosts[:,None].expand_as(x)],-1))
        summary = (h*domain[...,None]).sum(2)/size[...,None]
        count,lp4 = categorical(self.count(summary),torch.arange(32)<size[...,None],noise(22))
        weights = self.location(h).squeeze(-1)+(self.query(h)*self.keys[count][:,:,None]).sum(-1)
        _,edges,lp5 = ranking(weights,domain,count+1,noise(22,32))
        if ((edges & ~domain).any() or not torch.equal(edges.sum(2),count+1)
                or (edges.long().transpose(1,2)@self.need>caps).any()):
            raise ArithmeticError("invalid graph action")
        result = Decision(edges.byte().contiguous(),domain,lp1+lp2+lp3.sum(1),lp4,lp5)
        if not all(torch.isfinite(p).all() for p in (result.latent,lp4,lp5)):
            raise ArithmeticError("nonfinite trace probability")
        return result


def generate(model,states,keys=None,clock=None):
    """Views only. Neither training nor evaluation can edit the actor's bytes."""
    d = model(states,keys,clock)
    items = []
    for m in d.matrix:
        a = m.numpy()
        a.flags.writeable = False
        items.append(Action(a,m.numpy().tobytes()))
    return items,d
