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
