"""EXP124 learned stage--node Gaussian deployment scores and exact legal decoding.

This module never changes the physical environment.  The Actor retains individual
node, stage and pair embeddings. The MILP consumes detached sampled scores; its
integer solution is not a differentiable surrogate or a repaired binary draft.
"""
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from edge_joint.joint_value import NODE_DIM, STAGE_DIM, RELATION_DIM, GLOBAL_DIM, _aggregate
from edge_joint.joint_action_design import decode_scores


class PairPlacementPolicy(nn.Module):
    """Shared pair head over a typed graph, with a tractable 896-D density.

    No node-specific output weight or global-readout-to-896 projection exists.
    ``holding_weight`` and ``resource_normalizer`` describe frozen resource cost
    units, not a new penalty or a term imposed on the score output.
    """
    def __init__(self, seed=0, hidden=24, sigma=.5, holding_weight=.08, resource_normalizer=2.):
        super().__init__()
        if not np.isfinite(sigma) or sigma<=0:raise ValueError('Gaussian sigma must be positive')
        self.hidden=int(hidden);self.sigma=float(sigma)
        self.holding_weight=float(holding_weight);self.resource_normalizer=float(resource_normalizer)
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(int(seed))
            self.node_input=nn.Linear(NODE_DIM,self.hidden)
            self.stage_input=nn.Linear(STAGE_DIM,self.hidden)
            self.pair_input=nn.Linear(RELATION_DIM+6,self.hidden)
            self.global_input=nn.Linear(GLOBAL_DIM,self.hidden)
            self.link_message=nn.ModuleList([nn.Linear(self.hidden+3,self.hidden) for _ in range(2)])
            self.pre_message=nn.ModuleList([nn.Linear(self.hidden,self.hidden) for _ in range(2)])
            self.post_message=nn.ModuleList([nn.Linear(self.hidden,self.hidden) for _ in range(2)])
            self.pair_message=nn.ModuleList([nn.Linear(self.hidden*4,self.hidden) for _ in range(2)])
            self.node_update=nn.ModuleList([nn.Linear(self.hidden*3,self.hidden) for _ in range(2)])
            self.stage_update=nn.ModuleList([nn.Linear(self.hidden*4,self.hidden) for _ in range(2)])
            self.score_head=nn.Sequential(nn.Linear(self.hidden*4+6,self.hidden),nn.SiLU(),nn.Linear(self.hidden,1))
            # Small, unconstrained initial scores avoid a large arbitrary common
            # placement preference; this is parameter initialization, not a cap.
            nn.init.normal_(self.score_head[-1].weight,mean=0.,std=.01)
            nn.init.zeros_(self.score_head[-1].bias)

    def resource_features(self,state):
        spec,cap=state['stage_spec'],state['capacity']
        fraction=spec[:,None,:]/cap[None,:,:]
        old=state['relation'][...,0]
        cost=(self.holding_weight*self.resource_normalizer/cap.shape[0])*fraction.sum(-1)
        # Existing expense and possible add/remove expense are observed physical
        # quantities. They are features only, never score penalties or rewards.
        return torch.cat((fraction,cost[...,None],(old*cost)[...,None],
            ((1-old)*cost)[...,None],(-old*cost)[...,None]),dim=-1)

    def pair_embeddings(self,state):
        n,k=state['node'].shape[0],state['stage'].shape[0]
        resources=self.resource_features(state)
        node=F.silu(self.node_input(state['node']))
        stage=F.silu(self.stage_input(state['stage']))
        pair=F.silu(self.pair_input(torch.cat((state['relation'],resources),dim=-1)))
        global_context=F.silu(self.global_input(state['global_features']))
        src,dst=state['link_index'];pre,post=state['serial_index']
        for layer in range(2):
            wire=_aggregate(F.silu(self.link_message[layer](torch.cat((node[src],state['link']),dim=-1))),dst,n)
            predecessor=_aggregate(F.silu(self.pre_message[layer](stage[pre])),post,k)
            successor=_aggregate(F.silu(self.post_message[layer](stage[post])),pre,k)
            pair=F.silu(self.pair_message[layer](torch.cat((stage[:,None].expand(k,n,-1),
                node[None].expand(k,n,-1),pair,global_context.expand(k,n,-1)),dim=-1)))
            node=F.silu(self.node_update[layer](torch.cat((node,wire,pair.mean(0)),dim=-1)))
            stage=F.silu(self.stage_update[layer](torch.cat((stage,predecessor,successor,pair.mean(1)),dim=-1)))
        return torch.cat((stage[:,None].expand(k,n,-1),node[None].expand(k,n,-1),
            pair,global_context.expand(k,n,-1),resources),dim=-1)

    def forward(self,state):
        mean=self.score_head(self.pair_embeddings(state)).squeeze(-1)
        if not torch.isfinite(mean).all():raise FloatingPointError('Nonfinite D score mean')
        return mean

    def log_prob(self,state,score):
        mean=self(state)
        observed=torch.as_tensor(score,dtype=mean.dtype,device=mean.device).detach()
        if observed.shape!=mean.shape:raise ValueError('Sampled score shape differs from Actor output')
        return torch.distributions.Normal(mean,self.sigma).log_prob(observed).sum()

    def sample(self,state,rng,deterministic=False):
        mean=self(state)
        if deterministic:
            return dict(mean=mean,score=mean.detach().clone(),log_prob=None,sigma=self.sigma)
        noise=torch.as_tensor(rng.normal(size=mean.shape),dtype=mean.dtype,device=mean.device)
        score=(mean.detach()+self.sigma*noise).detach()
        logp=torch.distributions.Normal(mean,self.sigma).log_prob(score).sum()
        return dict(mean=mean,score=score,log_prob=logp,sigma=self.sigma)

    def decode(self,score,state,*,time_limit=30.):
        # Explicit gradient boundary: no differentiable relaxation or straight-
        # through estimator reaches the integer solver.
        scores=score.detach().cpu().numpy() if isinstance(score,torch.Tensor) else np.asarray(score)
        return decode_scores(scores,state['stage_spec'].detach().cpu().numpy(),
            state['capacity'].detach().cpu().numpy(),time_limit=time_limit)

    def parameter_count(self):return sum(p.numel() for p in self.parameters())


def matrix_hamming(first,second):
    return int(np.count_nonzero(np.asarray(first,dtype=bool)!=np.asarray(second,dtype=bool)))


def exact_layout_scores(layout):
    """A legal X* is the unique argmax for +1 on X*, -1 elsewhere.

    For any different feasible Y, f(X*)-f(Y)=Hamming(X*,Y)>0.
    This proves representability of the decoder score space, not learnability of
    the shared neural Actor or quality of X*.
    """
    layout=np.asarray(layout)
    if layout.ndim!=2 or not np.isin(layout,[0,1]).all():raise ValueError('Expected binary layout')
    return np.where(layout,1.,-1.)
