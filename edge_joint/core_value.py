"""EXP124 candidate-independent KEEP and shared physical return estimation.

Only the actually selected T action is regressed to its observed n-step return.
The return includes the legal delayed-reward releases computed by the driver;
this module neither substitutes an unobserved counterfactual nor reshapes it.
The actor parameters are not owned here. A single optimizer owns all shared
critic parameters; target parameters are frozen and Polyak-updated afterwards.
"""
from copy import deepcopy

import torch
from torch import nn
from torch.nn import functional as F

from .joint_value import RelationalEncoder


class CoreGraphValue(nn.Module):
    """V(s), Q_KEEP(s), Q_REDEPLOY(s, Xc), with explicit input isolation.

    KEEP invariance assumes a frozen follow-up policy and that a rejected
    candidate is discarded; it has no effect on the current physical state.
    """
    def __init__(self, seed=0, hidden=24):
        super().__init__()
        self.hidden=int(hidden)
        self.arm='EXP124'
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(seed)
            self.encoder=RelationalEncoder(self.hidden)
            self.v_head=nn.Linear(self.hidden*2,1)
            self.keep_head=nn.Linear(self.hidden*2,1)
            self.redeploy_head=nn.Linear(self.hidden*2,1)

    def value(self,state):
        return self.v_head(self.encoder(state,None)).squeeze(-1)

    def q_values(self,state,candidate):
        old=self.encoder(state,None)
        proposed=self.encoder(state,candidate)
        return torch.cat((self.keep_head(old),self.redeploy_head(proposed)),dim=-1)

    def forward(self,state,candidate):
        old=self.encoder(state,None)
        proposed=self.encoder(state,candidate)
        return self.v_head(old).squeeze(-1),torch.cat((self.keep_head(old),self.redeploy_head(proposed)),dim=-1)

    def selected(self,state,candidate,action):
        old=self.encoder(state,None)
        q=self.keep_head(old) if action==0 else self.redeploy_head(self.encoder(state,candidate))
        return self.v_head(old).squeeze(-1),q.squeeze(-1)

    def parameter_count(self):return sum(p.numel() for p in self.parameters())
    def optimizer_parameters(self):return list(self.parameters())


def _gradient_vector(loss,parameters):
    gradients=torch.autograd.grad(loss,parameters,retain_graph=True,allow_unused=True)
    return torch.cat([(torch.zeros_like(p) if g is None else g).reshape(-1) for p,g in zip(parameters,gradients)])


class CoreValue:
    """Fresh on-policy n-step critic data; no replicated replay or fake actions.

    V and the selected action Q use the same externally supplied actual-return
    target. V is a baseline for the actual Gaussian candidate, including when
    T rejects it. Finite n-step target bootstrapping and changing joint policies
    remain estimation approximations; structural KEEP invariance is not a
    claim of calibrated or unbiased learned Q values.
    """
    def __init__(self, seed, hidden=24, learning_rate=.001, tau=.01):
        if not 0.<=tau<=1.:raise ValueError('tau must be within [0,1]')
        self.online=CoreGraphValue(seed,hidden)
        self.target=deepcopy(self.online).requires_grad_(False)
        self.optimizer=torch.optim.Adam(self.online.optimizer_parameters(),lr=learning_rate)
        self.updates=0;self.samples=0;self.tau=float(tau)
        ids=[id(p) for group in self.optimizer.param_groups for p in group['params']]
        assert len(ids)==len(set(ids))

    @torch.no_grad()
    def value(self,state,target=False):
        return float((self.target if target else self.online).value(state))

    @torch.no_grad()
    def q_values(self,state,candidate,target=False):
        return (self.target if target else self.online).q_values(state,candidate).cpu().numpy()

    def update(self,batch):
        if not batch:raise ValueError('No fresh critic data')
        if len({id(t) for t in batch})!=len(batch):raise ValueError('Repeated sample object in fresh batch')
        before=torch.cat([p.detach().flatten().clone() for p in self.online.parameters()])
        vals=[];qs=[];targets=[];actions=[]
        for transition in batch:
            action=int(transition['action'])
            if action not in (0,1):raise ValueError('T action must be KEEP=0 or REDEPLOY=1')
            v,q=self.online.selected(transition['state'],transition['candidate'],action)
            vals.append(v);qs.append(q);targets.append(float(transition['target']));actions.append(action)
        vals=torch.stack(vals);qs=torch.stack(qs);targets=vals.new_tensor(targets)
        if not torch.isfinite(targets).all():raise ValueError('Nonfinite physical return target')
        vloss=F.smooth_l1_loss(vals,targets);qloss=F.smooth_l1_loss(qs,targets)
        shared=list(self.online.encoder.parameters())
        vg=_gradient_vector(vloss,shared);qg=_gradient_vector(qloss,shared)
        vn=torch.linalg.vector_norm(vg);qn=torch.linalg.vector_norm(qg)
        cosine=float(torch.dot(vg,qg)/(vn*qn).clamp_min(1e-30))
        loss=(vloss+qloss)/2
        self.optimizer.zero_grad(set_to_none=True);loss.backward()
        norm=torch.nn.utils.clip_grad_norm_(self.online.parameters(),5.)
        if not torch.isfinite(norm):raise FloatingPointError('Nonfinite critic gradient')
        self.optimizer.step()
        with torch.no_grad():
            for dest,source in zip(self.target.parameters(),self.online.parameters()):dest.lerp_(source,self.tau)
        self.updates+=1;self.samples+=len(batch)
        after=torch.cat([p.detach().flatten() for p in self.online.parameters()])
        return dict(loss=float(loss.detach()),value_loss=float(vloss.detach()),q_loss=float(qloss.detach()),
            gradnorm=float(norm),parameter_delta=float(torch.linalg.vector_norm(after-before)),
            value_MAE=float((vals-targets).abs().mean().detach()),q_MAE=float((qs-targets).abs().mean().detach()),
            shared_V_gradient_norm=float(vn),shared_Q_gradient_norm=float(qn),shared_V_Q_gradient_cosine=cosine,
            actual_KEEP_samples=actions.count(0),actual_REDEPLOY_samples=actions.count(1),
            actual_samples=len(batch),updates=self.updates,total_samples=self.samples)

    def state(self):
        return deepcopy(dict(arm=self.online.arm,hidden=self.online.hidden,online=self.online.state_dict(),
            target=self.target.state_dict(),optimizer=self.optimizer.state_dict(),updates=self.updates,samples=self.samples,tau=self.tau))

    def restore(self,z):
        if z['arm']!=self.online.arm or z['hidden']!=self.online.hidden:raise ValueError('Critic architecture identity mismatch')
        self.online.load_state_dict(z['online']);self.target.load_state_dict(z['target'])
        self.optimizer.load_state_dict(z['optimizer']);self.updates=z['updates'];self.samples=z['samples'];self.tau=z['tau']


# EXP125 is opt-in. The historical CoreValue and its state identity stay intact.
def deployment_capacity_features(state, matrix):
    """Known-demand ideal-flow lower bounds, never a future CPU observation.

    The saved EXP123/124 graph stores CPU/20, stage work/2 and arrival rate/8.
    Queue and in-flight work are already committed work, amortized over one
    unchanged 24-second window for the second diagnostic lower bound. Neither
    bound restricts legal actions or determines the timing action.
    """
    import numpy as np
    from scipy.optimize import linprog
    x=np.asarray(torch.as_tensor(matrix).detach().cpu(),dtype=bool)
    cpu=np.asarray(state.get('cpu_capacity',state['node'][:,0]*20.).detach().cpu(),dtype=float)
    work=np.asarray(state.get('stage_work_rate',state['stage'][:,0]*2*state['stage'][:,16]*8).detach().cpu(),dtype=float)
    relation=np.asarray(state['relation'].detach().cpu(),dtype=float)
    committed=(np.asarray(state['cpu_committed'].detach().cpu(),dtype=float)/24. if 'cpu_committed' in state else
               ((np.expm1(relation[...,1])+np.expm1(relation[...,3]))*cpu).sum(0)/24.)
    k,n=x.shape;covered=x.any(1);ij=np.argwhere(x);count=len(ij)
    eq=np.zeros((k,count+1));ub=np.zeros((n,count+1))
    for j,(stage,node) in enumerate(ij):eq[stage,j]=1.;ub[node,j]=1.
    ub[:,-1]=-cpu
    # An empty/uncovered initial layout is explicitly represented, not silently
    # called feasible. No uncovered work enters a fictitious flow variable.
    demands=work*covered
    def rho(extra):
        fit=linprog(np.r_[np.zeros(count),1.],A_ub=ub,b_ub=-extra,
                    A_eq=eq,b_eq=demands,bounds=[(0,None)]*(count+1),method='highs')
        if not fit.success:raise RuntimeError('EXP125 value CPU LP: '+fit.message)
        return float(fit.x[-1])
    share=x*work[:,None]/np.maximum(x.sum(1,keepdims=True),1)
    equal=(share.sum(0)+committed)/cpu
    spec=np.asarray(state['stage_spec'].detach().cpu(),dtype=float)
    cap=np.asarray(state['capacity'].detach().cpu(),dtype=float)
    used=(x.T@spec)/cap
    result=np.array([np.log1p(rho(np.zeros(n))),np.log1p(rho(committed)),
        np.log1p(equal.max()),np.log1p(equal.std()),
        work[~covered].sum()/max(work.sum(),1e-12),x.mean(),
        used[:,0].mean(),used[:,0].max(),used[:,1].mean(),used[:,1].max()],dtype=np.float32)
    if not np.isfinite(result).all():raise ValueError('Nonfinite deployment capacity features')
    return state['node'].new_tensor(result)


class FoundationGraphValueV1(nn.Module):
    """EXP125 relative timing value with a candidate-free state baseline.

    In normalized units, q_R=q_K+f(s,Xc)-f(s,Xold). The exact subtraction
    enforces no-op equivalence; it does not label a changed candidate as good.
    CPU LP outputs are input features learned from factual physical returns.
    """
    def __init__(self,seed=0,hidden=24):
        super().__init__();self.hidden=int(hidden);self.arm='EXP125'
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(seed)
            self.encoder=RelationalEncoder(hidden)
            self.encoder.output[-1]=nn.Identity()
            self.v_head=nn.Linear(hidden*2,1)
            self.keep_head=nn.Linear(hidden*2,1)
            self.delta_head=nn.Linear(hidden*2+10,1,bias=False)
        self.register_buffer('return_mean',torch.tensor(0.,dtype=torch.float64))
        self.register_buffer('return_scale',torch.tensor(1.,dtype=torch.float64))
        self._feature_cache={}

    def _capacity(self,state,candidate):
        # Cache only immutable contents, not object identity: checkpoints and
        # diagnostic states can be copied or updated by their callers.
        import hashlib
        h=hashlib.sha256()
        for value in (state['node'],state['stage'],state['relation'],state['stage_spec'],state['capacity'],torch.as_tensor(candidate)):
            h.update(value.detach().cpu().contiguous().numpy().tobytes())
        for name in ('cpu_capacity','stage_work_rate','cpu_committed'):
            if name in state:h.update(state[name].detach().cpu().contiguous().numpy().tobytes())
        key=h.digest()
        if key not in self._feature_cache:
            if len(self._feature_cache)>4096:self._feature_cache.clear()
            self._feature_cache[key]=deployment_capacity_features(state,candidate).detach().cpu()
        return self._feature_cache[key].to(state['node'])

    def _layout_value(self,state,layout):
        return self.delta_head(torch.cat((self.encoder(state,layout),self._capacity(state,layout)))).squeeze(-1)

    def normalized(self,state,candidate):
        old_features=self.encoder(state,None)
        v=self.v_head(old_features).squeeze(-1)
        keep=self.keep_head(old_features).squeeze(-1)
        old=state['relation'][...,0]
        proposed=torch.as_tensor(candidate,dtype=old.dtype,device=old.device)
        # Besides bit-exact equality, this avoids needless LP and encoder calls.
        # No-op has zero added switching cost in the frozen environment.
        delta=keep.new_zeros(()) if torch.equal(proposed,old) else self._layout_value(state,proposed)-self._layout_value(state,old)
        return v,torch.stack((keep,keep+delta))

    def forward(self,state,candidate):
        v,q=self.normalized(state,candidate)
        return v*self.return_scale.to(v)+self.return_mean.to(v),q*self.return_scale.to(q)+self.return_mean.to(q)

    def value(self,state):
        v=self.v_head(self.encoder(state,None)).squeeze(-1)
        return v*self.return_scale.to(v)+self.return_mean.to(v)

    def q_values(self,state,candidate):return self(state,candidate)[1]
    def selected(self,state,candidate,action):
        v,q=self(state,candidate);return v,q[int(action)]
    def parameter_count(self):return sum(p.numel() for p in self.parameters())
    def optimizer_parameters(self):return list(self.parameters())


class FoundationValueV1:
    """Causal running PopArt with one optimizer and fresh factual samples.

    Welford moments use only targets supplied to a completed update. Rescaling
    preserves online and target predictions in original Reward units. Optimizer
    moments of transformed heads are rescaled in the corresponding coordinates.
    The environment, actor advantage units, and reporting units are unchanged.
    """
    graph_type=FoundationGraphValueV1

    def __init__(self,seed,hidden=24,learning_rate=.001,tau=.01,normalize=True):
        if not 0<=tau<=1:raise ValueError('tau must be in [0,1]')
        self.online=self.graph_type(seed,hidden)
        self.target=deepcopy(self.online).requires_grad_(False)
        self.optimizer=torch.optim.Adam(self.online.parameters(),lr=learning_rate)
        self.tau=float(tau);self.normalize=bool(normalize)
        self.updates=0;self.samples=0;self.moment_count=0;self.moment_mean=0.;self.moment_m2=0.
        ids=[id(p) for group in self.optimizer.param_groups for p in group['params']]
        assert len(ids)==len(set(ids))

    @torch.no_grad()
    def _rescale(self,mean,scale):
        if not scale>0:raise ValueError('Positive return scale required')
        for model in (self.online,self.target):
            old_mean=float(model.return_mean);old_scale=float(model.return_scale);ratio=old_scale/scale
            for head in (model.v_head,model.keep_head,model.delta_head):
                head.weight.mul_(ratio)
                if head.bias is not None:head.bias.mul_(ratio).add_((old_mean-mean)/scale)
                if model is self.online:
                    for p in head.parameters():
                        state=self.optimizer.state.get(p,{})
                        if 'exp_avg' in state:state['exp_avg'].mul_(ratio)
                        if 'exp_avg_sq' in state:state['exp_avg_sq'].mul_(ratio*ratio)
                        if 'max_exp_avg_sq' in state:state['max_exp_avg_sq'].mul_(ratio*ratio)
            model.return_mean.fill_(mean);model.return_scale.fill_(scale)

    def observe_targets(self,targets):
        """Update statistics once per newly admitted factual target, never holdout."""
        values=torch.as_tensor(targets,dtype=torch.float64)
        if not values.numel() or not torch.isfinite(values).all():raise ValueError('Finite target batch required')
        if not self.normalize:return
        count=values.numel();mean=float(values.mean());m2=float(((values-mean)**2).sum())
        delta=mean-self.moment_mean;total=self.moment_count+count
        self.moment_m2+=m2+delta*delta*self.moment_count*count/total
        self.moment_mean+=delta*count/total;self.moment_count=total
        self._rescale(self.moment_mean,max((self.moment_m2/total)**.5,1.))

    @torch.no_grad()
    def value(self,state,target=False):return float((self.target if target else self.online).value(state))
    @torch.no_grad()
    def q_values(self,state,candidate,target=False):return (self.target if target else self.online).q_values(state,candidate).cpu().numpy()

    def target_offsets(self,batch):return torch.zeros(len(batch),dtype=torch.float32)

    def update(self,batch,*,update_statistics=True):
        if not batch or len({id(t) for t in batch})!=len(batch):raise ValueError('Fresh distinct factual samples required')
        if any(int(t['action']) not in (0,1) for t in batch):raise ValueError('Unknown timing action')
        targets=torch.tensor([float(t['target']) for t in batch],dtype=torch.float32)
        if not torch.isfinite(targets).all():raise ValueError('Nonfinite return target')
        offsets=self.target_offsets(batch)
        if update_statistics:self.observe_targets(targets-offsets)
        before=torch.cat([p.detach().flatten().clone() for p in self.online.parameters()])
        vals=[];qs=[]
        for t in batch:
            v,q=self.online.normalized(t['state'],t['candidate']);vals.append(v);qs.append(q[int(t['action'])])
        vals=torch.stack(vals);qs=torch.stack(qs)
        mean=self.online.return_mean.to(vals);scale=self.online.return_scale.to(vals)
        normalized=(targets-offsets-mean)/scale
        # Squared standardized errors retain information in large residuals;
        # the old raw-unit Huber derivative saturated on almost every target.
        vl=F.mse_loss(vals,normalized);ql=F.mse_loss(qs,normalized);loss=(vl+ql)/2
        shared=list(self.online.encoder.parameters())
        vg=_gradient_vector(vl,shared);qg=_gradient_vector(ql,shared)
        cosine=float(torch.dot(vg,qg)/(torch.linalg.vector_norm(vg)*torch.linalg.vector_norm(qg)).clamp_min(1e-30))
        self.optimizer.zero_grad(set_to_none=True);loss.backward()
        grad=torch.nn.utils.clip_grad_norm_(self.online.parameters(),5.)
        if not torch.isfinite(grad):raise FloatingPointError('Nonfinite EXP125 critic gradient')
        self.optimizer.step()
        with torch.no_grad():
            for dest,source in zip(self.target.parameters(),self.online.parameters()):dest.lerp_(source,self.tau)
        self.updates+=1;self.samples+=len(batch)
        after=torch.cat([p.detach().flatten() for p in self.online.parameters()])
        return dict(loss=float(loss.detach()),value_loss=float(vl.detach()),q_loss=float(ql.detach()),
            value_MAE=float((vals.detach()*scale+mean+offsets-targets).abs().mean()),
            q_MAE=float((qs.detach()*scale+mean+offsets-targets).abs().mean()),gradnorm=float(grad),
            parameter_delta=float(torch.linalg.vector_norm(after-before)),shared_V_Q_gradient_cosine=cosine,
            return_mean=float(mean),return_scale=float(scale),target_min=float(targets.min()),target_max=float(targets.max()),
            known_offset_min=float(offsets.min()),known_offset_max=float(offsets.max()),
            residual_target_min=float((targets-offsets).min()),residual_target_max=float((targets-offsets).max()),
            actual_samples=len(batch),actual_KEEP_samples=sum(t['action']==0 for t in batch),
            actual_REDEPLOY_samples=sum(t['action']==1 for t in batch),updates=self.updates,total_samples=self.samples)

    def state(self):
        return deepcopy(dict(arm=self.online.arm,hidden=self.online.hidden,online=self.online.state_dict(),
            target=self.target.state_dict(),optimizer=self.optimizer.state_dict(),updates=self.updates,samples=self.samples,
            tau=self.tau,normalize=self.normalize,moment_count=self.moment_count,moment_mean=self.moment_mean,moment_m2=self.moment_m2))

    def restore(self,z):
        if z['arm']!=self.online.arm or z['hidden']!=self.online.hidden:raise ValueError('EXP125 value architecture mismatch')
        self.online.load_state_dict(z['online']);self.target.load_state_dict(z['target']);self.optimizer.load_state_dict(z['optimizer'])
        for name in ('updates','samples','tau','normalize','moment_count','moment_mean','moment_m2'):setattr(self,name,z[name])


def known_settlement_liability(state,gamma=.99):
    """Candidate-independent, already incurred part of the next rho release.

    At macro t, cohort t-1's arrivals have closed. Its accrued residence cannot
    be undone. Future residence and fixed deadline penalties are NOT guessed.
    This is an algebraic value decomposition, not an added reward or a label
    for an unexecuted timing action.
    """
    g=state['global_features'];count=torch.expm1(g[24])
    return torch.where(count>0,-10.*torch.expm1(g[26])/(gamma*count.clamp_min(1e-12)),g.new_zeros(()))


class FoundationGraphValue(FoundationGraphValueV1):
    """EXP125 v2: known liability + learned residual, with direct queue inputs.

    V1 remains loadable for the already completed negative fit audit. The direct
    state path is linear, uses no Tanh, and does not add an independent optimizer.
    """
    def __init__(self,seed=0,hidden=24):
        super().__init__(seed,hidden);self.arm='EXP125-value-v2'
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(seed+1)
            self.v_head=nn.Linear(hidden*2+22,1)
            self.keep_head=nn.Linear(hidden*2+22,1)

    def direct_state_features(self,state):
        g=state['global_features'];count=torch.expm1(g[24]);den=count.clamp_min(1.)
        relation=state['relation'];cpu_window=torch.expm1(relation[...,1]).sum(0)/24.
        inflight_window=torch.expm1(relation[...,3]).sum(0)/24.
        wire_window=torch.expm1(state['link'][:,1])/24.
        facts=torch.stack((torch.expm1(g[26])/den,torch.expm1(g[27])/den,
            torch.expm1(g[25])/den,g[28],g[24],g[23],cpu_window.mean(),cpu_window.max(),
            inflight_window.mean(),inflight_window.max(),wire_window.mean(),wire_window.max()))
        return torch.cat((self._capacity(state,relation[...,0]),facts))

    def _state_features(self,state):
        return torch.cat((self.encoder(state,None),self.direct_state_features(state)))

    def normalized(self,state,candidate):
        features=self._state_features(state)
        v=self.v_head(features).squeeze(-1);keep=self.keep_head(features).squeeze(-1)
        old=state['relation'][...,0];proposed=torch.as_tensor(candidate,dtype=old.dtype,device=old.device)
        delta=keep.new_zeros(()) if torch.equal(proposed,old) else self._layout_value(state,proposed)-self._layout_value(state,old)
        return v,torch.stack((keep,keep+delta))

    def forward(self,state,candidate):
        v,q=self.normalized(state,candidate);b=known_settlement_liability(state)
        return b+v*self.return_scale.to(v)+self.return_mean.to(v),b+q*self.return_scale.to(q)+self.return_mean.to(q)

    def value(self,state):
        v=self.v_head(self._state_features(state)).squeeze(-1)
        return known_settlement_liability(state)+v*self.return_scale.to(v)+self.return_mean.to(v)


class FoundationValue(FoundationValueV1):
    graph_type=FoundationGraphValue

    def target_offsets(self,batch):
        return torch.stack([known_settlement_liability(t['state']).detach() for t in batch])


class ContinuingValue(FoundationValue):
    """EXP125R1 critic: revise factual returns across optimizer boundaries.

    Network, optimizer, loss, learning rate, target synchronization and original
    reward units are unchanged. The difference is the persistent same-world
    return ledger. Old candidates are critic data only. This class never
    computes or replays a deployment actor log probability.

    V and selected Q fit returns under the actually evolving behavior policies.
    With changing D/S/T versions these are not unbiased current-policy Q labels.
    Counterfactual actions receive no fabricated reward target.
    """
    continuation_schema = 'EXP125R1-continuing-value-v1'

    def __init__(self, seed=0, hidden=24, learning_rate=.001, tau=.01,
                 normalize=True, gamma=.99, trace_lambda=1., world_length=168):
        from .long_credit import WorldReturnLedger
        # The preserved known-liability decomposition has the frozen .99
        # discount in its physical delayed-credit identity.
        if gamma != .99:
            raise ValueError('EXP125 frozen macro credit uses gamma=.99')
        super().__init__(seed, hidden, learning_rate, tau, normalize)
        self.ledger = WorldReturnLedger(gamma, trace_lambda, world_length)
        self.target_registry = {}
        self.last_target_audit = []

    def _observe_revised_targets(self, batch):
        """Replace target moments by identity, never count replay as new data.

        Finalized past-world entries stay in the statistic. Current-world
        entries replace their old residual target when later real rho arrives.
        PopArt preserves original-unit online/target predictions at rescaling.
        """
        offsets = self.target_offsets(batch).double()
        for row, offset in zip(batch, offsets):
            self.target_registry[(row['world'], row['period'])] = float(row['target'])-float(offset)
        if not self.normalize:
            return
        values = torch.tensor(list(self.target_registry.values()), dtype=torch.float64)
        if not torch.isfinite(values).all():
            raise ValueError('Nonfinite registered factual target')
        self.moment_count = len(values)
        self.moment_mean = float(values.mean())
        self.moment_m2 = float(((values-self.moment_mean)**2).sum())
        self._rescale(self.moment_mean, max((self.moment_m2/self.moment_count)**.5, 1.))

    def ingest_block(self, rows):
        """Admit newly observed steps and perform ONE continuing critic update.

        Required row fields: state, candidate, action, rho, after, world,
        period, terminal, versions=(D,S,T). Only terminal period 168 has
        after=None in the physical driver. Caller uses ``fresh_targets`` ONLY
        with fresh/current behavior actor scores; retained targets are solely
        factual critic labels. Full checkpoint includes unfinished ledger.
        """
        fresh_start = self.ledger.append(rows)
        targets, bootstrap = self.ledger.targets(lambda s: self.value(s, target=True))
        revisions = self.ledger.record_targets(targets)
        batch = [dict(row, target=target) for row, target in zip(self.ledger.entries, targets)]
        self._observe_revised_targets(batch)
        log = super().update(batch, update_statistics=False)
        old_revisions = [r['revision'] for r in revisions if r['revision'] is not None]
        terminal = bool(batch[-1]['terminal'])
        log.update(continuation='observed_same_world_interim_forward_return',
            trace_lambda=self.ledger.trace_lambda, gamma=self.ledger.gamma,
            bootstrap=bootstrap, real_terminal=terminal,
            world=batch[-1]['world'], observed_through=batch[-1]['period'],
            newly_admitted=len(rows), unique_samples=self.ledger.unique_samples,
            sample_presentations=self.samples, retained_samples=len(batch),
            revised_prior_samples=len(old_revisions),
            target_revision_MAE=(sum(map(abs, old_revisions))/len(old_revisions) if old_revisions else 0.),
            total_target_revisions=self.ledger.revision_count,
            max_behavior_age_GS=max(r['age_in_GS'] for r in revisions),
            behavior_version_groups=len(set(row['versions'] for row in self.ledger.entries)),
            policy_scope='factual evolving behavior continuation; no current-policy importance correction')
        self.last_target_audit = deepcopy(revisions)
        result = dict(fresh_targets=targets[fresh_start:], retained_targets=targets,
                      target_revision=deepcopy(revisions), metrics=log)
        if terminal:
            self.ledger.close_terminal()
        return result

    def state(self):
        result = super().state()
        result['continuation'] = deepcopy(dict(schema=self.continuation_schema,
            ledger=self.ledger.state(), target_registry=self.target_registry,
            last_target_audit=self.last_target_audit))
        return result

    def restore(self, state):
        continuation = state.get('continuation')
        if continuation is None or continuation['schema'] != self.continuation_schema:
            raise ValueError('Continuing critic requires a complete EXP125R1 checkpoint')
        # Validate ledger settings before mutating network or optimizer.
        for key in ('gamma', 'trace_lambda', 'world_length'):
            if continuation['ledger'][key] != getattr(self.ledger, key):
                raise ValueError('Continuing critic configuration mismatch: ' + key)
        super().restore(state)
        self.ledger.restore(continuation['ledger'])
        self.target_registry = deepcopy(continuation['target_registry'])
        self.last_target_audit = deepcopy(continuation['last_target_audit'])


class HorizonGraphValue(FoundationGraphValue):
    """EXP125R2: complete causal baseline + explicitly shrinking residual.

    The encoder, heads and paired parameter initialization are unchanged.
    The output residual is measured in reference-168-period return units:
    g(H)=sum(gamma**j,j<H)/sum(gamma**j,j<168). Thus the residual cannot leave
    a nonzero continuation after the true terminal state. The known incurred
    liability remains an existing input; it is NOT added again to the complete
    historical-rho baseline.
    """
    def __init__(self,seed=0,hidden=24):
        super().__init__(seed,hidden)
        self.arm='EXP125R2-horizon-residual'
        self.gamma=.99;self.world_length=168

    def _context(self,state):
        from .causal_value import context_values
        return context_values(state,gamma=self.gamma,world_length=self.world_length)

    def direct_state_features(self,state):
        facts=super().direct_state_features(state)
        # The old direct slot 15 repeats global_features[23] (active requests),
        # which remains fully available through the unchanged global encoder.
        # Reuse that one slot for the known mean defining B, keeping precisely
        # the same parameter budget. Division by the original delay weight 10
        # is a fixed input unit conversion, not a reward modification.
        self._context(state)
        mean=facts.new_tensor(state['value_context']['history_mean']/10.)
        return torch.cat((facts[:15],mean.reshape(1),facts[16:]))

    def forward(self,state,candidate):
        base,factor,h=self._context(state)
        if h==0:
            zero=self.v_head.weight.new_zeros(())
            return zero,torch.stack((zero,zero))
        v,q=self.normalized(state,candidate)
        return (base+factor*(v*self.return_scale.to(v)+self.return_mean.to(v)),
                base+factor*(q*self.return_scale.to(q)+self.return_mean.to(q)))

    def value(self,state):
        base,factor,h=self._context(state)
        if h==0:return self.v_head.weight.new_zeros(())
        v=self.v_head(self._state_features(state)).squeeze(-1)
        return base+factor*(v*self.return_scale.to(v)+self.return_mean.to(v))


class R2Value(ContinuingValue):
    """Four controlled conditions, preserving the observed-return ledger.

    A=(False,False) exactly delegates the EXP125R1 numerical update. B changes
    only the output/target decomposition, C only nominal row loss weights,
    D both. No old candidate is supplied to an actor optimizer. Historical
    labels still describe actually evolving behavior, not current-policy Q.
    """
    r2_schema='EXP125R2-causal-horizon-and-loss-weight-v1'

    def __init__(self,seed=0,hidden=24,learning_rate=.001,tau=.01,normalize=True,
                 gamma=.99,trace_lambda=1.,world_length=168,block_size=8,
                 horizon_base=True,balanced=True):
        from .causal_value import CausalRewardHistory
        from .value_weighting import prefix_loss_weights
        prefix_loss_weights(block_size,balanced=balanced,world_length=world_length,block_size=block_size)
        self.horizon_base=bool(horizon_base);self.balanced=bool(balanced)
        self.block_size=int(block_size)
        self.graph_type=HorizonGraphValue if self.horizon_base else FoundationGraphValue
        super().__init__(seed,hidden,learning_rate,tau,normalize,gamma,trace_lambda,world_length)
        if self.horizon_base:
            for model in (self.online,self.target):
                model.gamma=gamma;model.world_length=world_length
        self.history=CausalRewardHistory(gamma,world_length)
        self.cumulative_loss_weights={}
        self.prediction_only_session=False

    def contextualize(self,state):
        return self.history.contextualize(state)

    def observe_reward(self,rho,world,period):
        self.history.observe_reward(rho,world,period)

    def reset_prediction_history(self):
        """Frozen external evaluation only; never reset statistics mid-training."""
        from .causal_value import CausalRewardHistory
        if self.ledger.entries:raise ValueError('Cannot reset history during an unfinished simulation segment')
        self.history=CausalRewardHistory(self.ledger.gamma,self.ledger.world_length)
        self.prediction_only_session=True

    @torch.no_grad()
    def value(self,state,target=False):
        if state is None:return 0.
        return super().value(self.contextualize(state),target=target)

    @torch.no_grad()
    def q_values(self,state,candidate,target=False):
        if state is None:return torch.zeros(2).numpy()
        return super().q_values(self.contextualize(state),candidate,target=target)

    @torch.no_grad()
    def decompose(self,state,candidate):
        from .causal_value import context_values
        state=self.contextualize(state)
        base,factor,h=context_values(state,gamma=self.ledger.gamma,world_length=self.ledger.world_length)
        if h==0:return dict(value=0.,q=[0.,0.],baseline=0.,factor=0.,remaining=0,
                            value_residual=0.,q_residual=[0.,0.],known_liability=0.)
        value,q=self.online(state,candidate)
        offset=base if self.horizon_base else float(known_settlement_liability(state))
        multiplier=factor if self.horizon_base else 1.
        return dict(value=float(value),q=q.tolist(),baseline=base,factor=factor,remaining=h,
            output_offset=offset,output_factor=multiplier,
            value_residual=float((value-offset)/multiplier),q_residual=((q-offset)/multiplier).tolist(),
            residual_contribution=float(value-offset),known_liability=float(known_settlement_liability(state)),
            history_count=state['value_context']['history_count'],history_mean=state['value_context']['history_mean'])

    def _validate_rows(self,rows):
        from .causal_value import context_values
        import math
        if self.prediction_only_session:raise ValueError('Frozen prediction session cannot train')
        for row in rows:
            state=row['state'];c=state.get('value_context')
            if c is None:raise ValueError('Missing decision-time causal history context')
            _,_,h=context_values(state,gamma=self.ledger.gamma,world_length=self.ledger.world_length)
            if h!=self.ledger.world_length-int(row['period'])+1:raise ValueError('Decision period and horizon mismatch')
            i=c['history_count']
            if i>=self.history.count or self.history.identities[i]!=(row['world'],row['period']):
                raise ValueError('Publish each actual rho after its decision and before critic admission')
            if float(row['rho'])!=self.history.values[i]:raise ValueError('Training reward differs from causal history release')
            # A context captured after its own reward would have count i+1 and
            # therefore fail the identity test above, even with the same mean.
            import numpy as np
            prefix=self.history.values[:i]
            mean=float(np.mean(prefix,dtype=np.float64)) if prefix else 0.
            if not math.isclose(c['history_mean'],mean,rel_tol=1e-12,abs_tol=1e-12):
                raise ValueError('Decision context contains an unavailable reward')
            if row['after'] is not None:
                after=row['after'];a=after.get('value_context')
                if a is None or a['history_count']!=i+1:raise ValueError('Successor lacks just-released reward context')
                _,_,ah=context_values(after,gamma=self.ledger.gamma,world_length=self.ledger.world_length)
                if ah!=h-1:raise ValueError('Successor remaining periods inconsistent')
                amean=float(np.mean(self.history.values[:i+1],dtype=np.float64))
                if not math.isclose(a['history_mean'],amean,rel_tol=1e-12,abs_tol=1e-12):
                    raise ValueError('Successor context includes unavailable reward')

    def _residual_targets(self,batch):
        from .causal_value import context_values
        if not self.horizon_base:
            return torch.tensor([float(r['target']) for r in batch],dtype=torch.float64)-self.target_offsets(batch).double()
        values=[]
        for row in batch:
            base,factor,h=context_values(row['state'],gamma=self.ledger.gamma,world_length=self.ledger.world_length)
            if h==0:raise ValueError('A post-terminal state cannot be a decision training sample')
            values.append((float(row['target'])-base)/factor)
        return torch.tensor(values,dtype=torch.float64)

    def _observe_revised_targets(self,batch):
        if not self.horizon_base:return super()._observe_revised_targets(batch)
        values=self._residual_targets(batch)
        for row,value in zip(batch,values):self.target_registry[(row['world'],row['period'])]=float(value)
        if not self.normalize:return
        all_values=torch.tensor(list(self.target_registry.values()),dtype=torch.float64)
        if not torch.isfinite(all_values).all():raise ValueError('Nonfinite horizon residual target')
        self.moment_count=len(all_values);self.moment_mean=float(all_values.mean())
        self.moment_m2=float(((all_values-self.moment_mean)**2).sum())
        self._rescale(self.moment_mean,max((self.moment_m2/self.moment_count)**.5,1.))

    def update(self,*args,**kwargs):
        raise RuntimeError('R2Value trains only through factual, causally validated ingest_block')

    def _fit_weighted(self,batch,weights):
        from .causal_value import context_values
        before=torch.cat([p.detach().flatten().clone() for p in self.online.parameters()])
        vals=[];qs=[];offsets=[];factors=[]
        for row in batch:
            v,q=self.online.normalized(row['state'],row['candidate']);vals.append(v);qs.append(q[int(row['action'])])
            if self.horizon_base:
                base,g,_=context_values(row['state'],gamma=self.ledger.gamma,world_length=self.ledger.world_length)
            else:base,g=float(known_settlement_liability(row['state'])),1.
            offsets.append(base);factors.append(g)
        vals=torch.stack(vals);qs=torch.stack(qs)
        offsets=vals.new_tensor(offsets);factors=vals.new_tensor(factors)
        targets=vals.new_tensor([float(r['target']) for r in batch])
        mean=self.online.return_mean.to(vals);scale=self.online.return_scale.to(vals)
        # C differs from A only in row weights; preserve A's float32 target
        # subtraction/reduction inputs rather than adding a precision change.
        normalized=((self._residual_targets(batch).to(vals)-mean)/scale if self.horizon_base else
                    (targets-offsets-mean)/scale)
        if self.balanced:
            w=vals.new_tensor(weights)
            vl=(w*(vals-normalized).square()).sum();ql=(w*(qs-normalized).square()).sum()
        else:
            vl=F.mse_loss(vals,normalized);ql=F.mse_loss(qs,normalized)
        loss=(vl+ql)/2
        shared=list(self.online.encoder.parameters());vg=_gradient_vector(vl,shared);qg=_gradient_vector(ql,shared)
        cosine=float(torch.dot(vg,qg)/(torch.linalg.vector_norm(vg)*torch.linalg.vector_norm(qg)).clamp_min(1e-30))
        self.optimizer.zero_grad(set_to_none=True);loss.backward()
        grad=torch.nn.utils.clip_grad_norm_(self.online.parameters(),5.)
        if not torch.isfinite(grad):raise FloatingPointError('Nonfinite EXP125R2 critic gradient')
        self.optimizer.step()
        with torch.no_grad():
            for dest,source in zip(self.target.parameters(),self.online.parameters()):dest.lerp_(source,self.tau)
        self.updates+=1;self.samples+=len(batch)
        after=torch.cat([p.detach().flatten() for p in self.online.parameters()])
        raw_v=offsets+factors*(vals.detach()*scale+mean);raw_q=offsets+factors*(qs.detach()*scale+mean)
        return dict(loss=float(loss.detach()),value_loss=float(vl.detach()),q_loss=float(ql.detach()),
            value_MAE=float((raw_v-targets).abs().mean()),q_MAE=float((raw_q-targets).abs().mean()),
            gradnorm=float(grad),parameter_delta=float(torch.linalg.vector_norm(after-before)),
            shared_V_Q_gradient_cosine=cosine,return_mean=float(mean),return_scale=float(scale),
            target_min=float(targets.min()),target_max=float(targets.max()),
            residual_target_min=float(self._residual_targets(batch).min()),residual_target_max=float(self._residual_targets(batch).max()),
            actual_samples=len(batch),actual_KEEP_samples=sum(r['action']==0 for r in batch),
            actual_REDEPLOY_samples=sum(r['action']==1 for r in batch),updates=self.updates,total_samples=self.samples)

    def ingest_block(self,rows):
        from .value_weighting import prefix_loss_weights
        from .causal_value import context_values
        self._validate_rows(rows)
        admitted_states={r['period']:r['state'] for r in self.ledger.entries+list(rows)}
        frontier=int(rows[-1]['period'])
        weights=prefix_loss_weights(frontier,balanced=self.balanced,
            world_length=self.ledger.world_length,block_size=self.block_size)
        if not self.horizon_base and not self.balanced:
            # Preserve the exact R1 update, including reduction order and
            # normalization, as the A control; context fields are ignored.
            result=super().ingest_block(rows)
        else:
            start=self.ledger.append(rows)
            targets,bootstrap=self.ledger.targets(lambda s:self.value(s,target=True))
            revisions=self.ledger.record_targets(targets)
            batch=[dict(row,target=target) for row,target in zip(self.ledger.entries,targets)]
            self._observe_revised_targets(batch)
            log=self._fit_weighted(batch,weights)
            old=[r['revision'] for r in revisions if r['revision'] is not None]
            log.update(continuation='observed_same_simulation_segment_return',trace_lambda=self.ledger.trace_lambda,
                gamma=self.ledger.gamma,bootstrap=bootstrap,real_terminal=bool(rows[-1]['terminal']),
                world=rows[-1]['world'],observed_through=frontier,newly_admitted=len(rows),
                unique_samples=self.ledger.unique_samples,sample_presentations=self.samples,retained_samples=len(batch),
                revised_prior_samples=len(old),target_revision_MAE=sum(map(abs,old))/len(old) if old else 0.,
                total_target_revisions=self.ledger.revision_count,
                max_behavior_age_GS=max(r['age_in_GS'] for r in revisions),
                behavior_version_groups=len(set(r['versions'] for r in self.ledger.entries)),
                policy_scope='actual changing behavior continuation, not unbiased current-policy Q')
            self.last_target_audit=deepcopy(revisions)
            result=dict(fresh_targets=targets[start:],retained_targets=targets,
                target_revision=deepcopy(revisions),metrics=log)
            if rows[-1]['terminal']:self.ledger.close_terminal()
        for revision,weight in zip(result['target_revision'],weights):
            key=(revision['world'],revision['period'])
            self.cumulative_loss_weights[key]=self.cumulative_loss_weights.get(key,0.)+weight
            s=admitted_states[revision['period']]
            base,g,h=context_values(s,gamma=self.ledger.gamma,world_length=self.ledger.world_length)
            offset=base if self.horizon_base else float(known_settlement_liability(s))
            factor=g if self.horizon_base else 1.
            scale=result['metrics']['return_scale']
            revision.update(loss_weight=weight,cumulative_loss_weight=self.cumulative_loss_weights[key],
                causal_baseline=base,output_offset=offset,output_factor=factor,remaining_periods=h,
                history_count=s['value_context']['history_count'],history_mean=s['value_context']['history_mean'],
                popart_scale=scale,raw_squared_error_coefficient_per_head=.5*weight/(factor*scale)**2)
        self.last_target_audit=deepcopy(result['target_revision'])
        result['metrics'].update(horizon_base=self.horizon_base,balanced=self.balanced,
            nominal_loss_mass=sum(weights),nominal_loss_weight_min=min(weights),nominal_loss_weight_max=max(weights),
            causal_history_count=self.history.count,loss_weight_scope='Nominal coefficients before PopArt scale and clipping; not an effective optimizer-step equivalence')
        return result

    def state(self):
        result=super().state()
        result['r2']=deepcopy(dict(schema=self.r2_schema,horizon_base=self.horizon_base,balanced=self.balanced,
            block_size=self.block_size,history=self.history.state(),cumulative_loss_weights=self.cumulative_loss_weights,
            prediction_only_session=self.prediction_only_session))
        return result

    def restore(self,state):
        extra=state.get('r2')
        if extra is None or extra['schema']!=self.r2_schema:raise ValueError('Complete EXP125R2 checkpoint required')
        for key in ('horizon_base','balanced','block_size'):
            if extra[key]!=getattr(self,key):raise ValueError('EXP125R2 condition mismatch: '+key)
        super().restore(state)
        self.history.restore(extra['history']);self.cumulative_loss_weights=deepcopy(extra['cumulative_loss_weights'])
        self.prediction_only_session=bool(extra['prediction_only_session'])
