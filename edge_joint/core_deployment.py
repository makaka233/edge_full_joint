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


def augment_cpu_state(env, sim, state):
    """EXP125 add causal CPU quantities, without advancing or drawing arrivals.

    node_demand uses the revealed lifecycle plan/current macro demand rate. It
    is not the future realized request list. Inflight jobs are committed work,
    not work that can be relocated by installing a candidate.
    """
    from edge_joint.placement_state import capture_resources
    live=capture_resources(env,sim)
    result=dict(state)
    result['cpu_capacity']=torch.as_tensor(np.asarray(env.w.nodes[:,0]),dtype=torch.float32)
    result['stage_work_rate']=torch.as_tensor(np.asarray(env.w.node_demand()).sum(0)[env.w.stage_service]*env.w.stages[:,0],dtype=torch.float32)
    result['cpu_committed']=torch.as_tensor((live.cpu_work+live.inflight_work).sum(0),dtype=torch.float32)
    return result


def foundation_cpu_inputs(state):
    """Recover the exact published macro-state units for historical zero-GS fits.

    Fallback fields are reversible normalizations in EXP123 extract_state:
    node CPU /20, stage work /2, stage arrival rate /8, log(1+work/CPU).
    Explicit raw quantities from augment_cpu_state are preferred in new runs.
    """
    cpu=state.get('cpu_capacity',state['node'][:,0]*20.)
    work=state.get('stage_work_rate',state['stage'][:,0]*2.*state['stage'][:,16]*8.)
    committed=state.get('cpu_committed',(torch.expm1(state['relation'][...,1])+torch.expm1(state['relation'][...,3])).sum(0)*cpu)
    return tuple(v.detach().cpu().numpy().astype(float) if isinstance(v,torch.Tensor) else np.asarray(v,dtype=float) for v in (work,cpu,committed))


def _helmert(nodes):
    """Orthonormal columns spanning zero-sum node preferences."""
    result=np.zeros((nodes,nodes-1),dtype=np.float32)
    for j in range(nodes-1):
        result[:j+1,j]=1./np.sqrt((j+1)*(j+2));result[j+1,j]=-(j+1)/np.sqrt((j+1)*(j+2))
    return torch.tensor(result)


class FoundationPlacementPolicy(PairPlacementPolicy):
    """EXP125 policy over relative placement and stage-specific copy utilities.

    Action Z has (N-1) node contrasts, one marginal-copy coefficient and one
    log-curvature per stage. A tractable full-rank Gaussian in these coordinates
    uses correlated *physical-neighbour* location exploration. The same random
    policy is used for training and registered deployment. Mean decoding is an
    explicitly labelled diagnostic, never substituted as the deployed policy.
    No gradient goes through the integer solver or through sampled actions.
    """
    def __init__(self,seed=0,hidden=24,stages=28,nodes=32,cpu_weight=1.,
                 location_sigma=.20,marginal_sigma=.30,curvature_sigma=.25):
        super().__init__(seed=seed,hidden=hidden)
        self.stages=int(stages);self.nodes=int(nodes);self.cpu_weight=float(cpu_weight)
        self.location_sigma=float(location_sigma);self.marginal_sigma=float(marginal_sigma)
        self.curvature_sigma=float(curvature_sigma)
        if min(location_sigma,marginal_sigma,curvature_sigma)<=0 or cpu_weight<0:raise ValueError('Invalid foundation policy scales')
        dim=hidden*4+6
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(int(seed)+125)
            # The relative head has no output bias. The decoder also removes
            # any uniform offset exactly, so it cannot control replica count.
            self.score_head=nn.Sequential(nn.Linear(dim,hidden),nn.SiLU(),nn.Linear(hidden,1,bias=False))
            nn.init.normal_(self.score_head[-1].weight,std=.15)
            # Preserve local revealed pair contrasts instead of forcing them
            # through two rounds of mean aggregation before reaching the score.
            self.relative_residual=nn.Linear(RELATION_DIM+6,1,bias=False)
            nn.init.normal_(self.relative_residual.weight,std=.1)
            # No shared scalar can translate every stage's copy utility. These
            # are independent stage decision heads, not a broadcast bias.
            self.marginal_weight=nn.Parameter(torch.randn(stages,dim)*.02)
            self.marginal_bias=nn.Parameter(torch.zeros(stages))
            self.curvature_weight=nn.Parameter(torch.randn(stages,dim)*.02)
            self.curvature_bias=nn.Parameter(torch.full((stages,),-2.))
        self.register_buffer('contrast_basis',_helmert(nodes))

    def forward(self,state):
        embedding=self.pair_embeddings(state)
        if embedding.shape[:2]!=(self.stages,self.nodes):raise ValueError('Foundation policy topology mismatch')
        direct=torch.cat((state['relation'],self.resource_features(state)),dim=-1)
        raw=self.score_head(embedding).squeeze(-1)+self.relative_residual(direct).squeeze(-1)
        relative=raw-raw.mean(1,keepdim=True)
        pooled=embedding.mean(1)
        marginal=(pooled*self.marginal_weight).sum(-1)+self.marginal_bias
        curve=(pooled*self.curvature_weight).sum(-1)+self.curvature_bias
        mean=torch.cat((relative@self.contrast_basis,marginal[:,None],curve[:,None]),dim=1)
        if not torch.isfinite(mean).all():raise FloatingPointError('Nonfinite foundation policy mean')
        return mean

    def scale_tril(self,state):
        # Spatially correlated exploration follows the actual undirected graph;
        # self weight retains full rank. It uses no sampled future demand.
        n=self.nodes;basis=self.contrast_basis;adj=basis.new_zeros((n,n))
        src,dst=state['link_index'];adj[src,dst]=1.
        adj=(adj+adj.T).clamp_max(1.)
        averaging=adj/adj.sum(1,keepdim=True).clamp_min(1.)
        transform=torch.eye(n,dtype=basis.dtype,device=basis.device)+.5*averaging
        covariance=self.location_sigma**2*(basis.T@transform@transform.T@basis)
        covariance=covariance+torch.eye(n-1,dtype=basis.dtype,device=basis.device)*1e-7
        scale=basis.new_zeros((n+1,n+1));scale[:n-1,:n-1]=torch.linalg.cholesky(covariance)
        scale[n-1,n-1]=self.marginal_sigma;scale[n,n]=self.curvature_sigma
        return scale

    def log_prob(self,state,latent):
        mean=self(state);observed=torch.as_tensor(latent,dtype=mean.dtype,device=mean.device).detach()
        if observed.shape!=mean.shape:raise ValueError('Foundation action shape mismatch')
        return torch.distributions.MultivariateNormal(mean,scale_tril=self.scale_tril(state)).log_prob(observed).sum()

    def action_from_latent(self,latent):
        z=torch.as_tensor(latent,dtype=self.contrast_basis.dtype,device=self.contrast_basis.device).detach()
        if z.shape!=(self.stages,self.nodes+1):raise ValueError('Foundation latent shape mismatch')
        return dict(latent=z,score=z[:,:self.nodes-1]@self.contrast_basis.T,
                    marginal=z[:,self.nodes-1],curvature=F.softplus(z[:,self.nodes])+1e-4)

    def sample(self,state,rng,deterministic=False):
        mean=self(state);scale=self.scale_tril(state)
        if deterministic:latent=mean.detach().clone()
        else:
            noise=torch.as_tensor(rng.normal(size=mean.shape),dtype=mean.dtype,device=mean.device)
            latent=(mean.detach()+noise@scale.T).detach()
        result=self.action_from_latent(latent)
        result.update(mean=mean,log_prob=None if deterministic else torch.distributions.MultivariateNormal(mean,scale_tril=scale).log_prob(latent).sum(),
                      inference='mean_diagnostic' if deterministic else 'registered_stochastic',
                      distribution='stage_gaussian_spatial_contrasts_and_copy_utility')
        return result

    def decode(self,action,state,*,time_limit=30.):
        from edge_joint.joint_action_design import decode_foundation_scores
        if not isinstance(action,dict):action=self.action_from_latent(action)
        to_numpy=lambda x:x.detach().cpu().numpy() if isinstance(x,torch.Tensor) else np.asarray(x)
        work,cpu,committed=foundation_cpu_inputs(state)
        return decode_foundation_scores(to_numpy(action['score']),to_numpy(action['marginal']),to_numpy(action['curvature']),
            to_numpy(state['stage_spec']),to_numpy(state['capacity']),work,cpu,
            committed_work=committed,cpu_weight=self.cpu_weight,time_limit=time_limit)


class CoordinatedPlacementPolicy(FoundationPlacementPolicy):
    """EXP125R1: same registered Gaussian policy, finite CPU workload decoder.

    The inherited forward/sample/log_prob and model state are unchanged. Only
    the complete legal optimization mapping changes; gradients never cross it.
    """
    decoder_version='exp125r1_finite_workload_area'

    def decode(self,action,state,*,time_limit=30.):
        from edge_joint.joint_action_design import decode_capacity_scores
        if not isinstance(action,dict):action=self.action_from_latent(action)
        to_numpy=lambda x:x.detach().cpu().numpy() if isinstance(x,torch.Tensor) else np.asarray(x)
        work,cpu,committed=foundation_cpu_inputs(state)
        # extract_state's stage[:,0] is original stage CU / 2, available before
        # any future request arrival or completion. No new simulator access.
        stage_job_work=to_numpy(state['stage'])[:,0]*2.
        return decode_capacity_scores(to_numpy(action['score']),to_numpy(action['marginal']),to_numpy(action['curvature']),
            to_numpy(state['stage_spec']),to_numpy(state['capacity']),work,cpu,
            stage_job_work=stage_job_work,committed_work=committed,time_limit=time_limit)
