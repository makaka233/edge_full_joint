"""Native 7200-second D/T timing and factual credit orchestration.

The source P8 update schedule, networks, Replay and delayed-credit rules are
preserved. Agent-D owns the deployment network and legal decoder; this module
owns the joint D/T execution and credit relationship.
"""
from __future__ import annotations

import hashlib
import math
from collections import deque
from copy import deepcopy
from dataclasses import dataclass

import numpy as np
import torch
from torch import nn
from torch.nn import functional as TF
from torch.nn import functional as F

from edge_d.native7200 import (
    DirectMatrix39, decode_gaussian_scores, decode_scores_original,
)


class Timing74(nn.Module):
    """EXP112 planned timing Network: encoder74->32->16 plus dueling heads."""
    def __init__(self):
        super().__init__()
        self.encoder=nn.Sequential(nn.Linear(74,32),nn.ReLU(),nn.Linear(32,16),nn.ReLU())
        self.value=nn.Linear(16,1)
        self.advantage=nn.Linear(16,2)
    def forward(self,x):
        h=self.encoder(x)
        a=self.advantage(h)
        return self.value(h)+a-a.mean(-1,keepdim=True)


class DecisionCredit:
    """P8-like factual D/T delayed credit; no D gradient for a KEEP proposal."""
    def __init__(self,seed, *,batch=2,warmup=2,d_interval=8,t_interval=1):
        torch.manual_seed(int(seed)+559)
        self.d=DirectMatrix39()
        self.dopt=torch.optim.Adam(self.d.parameters(),lr=3e-4)
        self.t=Timing74()
        self.t_target=deepcopy(self.t).requires_grad_(False)
        self.topt=torch.optim.Adam(self.t.parameters(),lr=3e-4)
        self.rng=np.random.default_rng(int(seed)+1818)
        self.d_rng=torch.Generator(device='cpu').manual_seed(int(seed)+127)
        self.t_replay=deque(maxlen=2048)
        self.executed=[]
        self.d_losses=[];self.t_losses=[]
        self.d_updates=0;self.t_updates=0
        self.t_batch=batch;self.t_warmup=warmup;self.d_interval=d_interval;self.t_interval=t_interval
        self.last_reward=-float('inf')
        self.t_actions={}
        self.t_successors={}
        self.t_rewards={}
        self.t_admitted=set()
        self.t_last_update_admitted=0
        self.records=[]
        self.proposal_count=0;self.executed_count=0
        self.sigma=.4

    def propose(self,features):
        with torch.no_grad():
            mean=self.d(features)
            z=mean+self.sigma*torch.randn(mean.shape,generator=self.d_rng)
            layout=decode_gaussian_scores(z.numpy())
            self.proposal_count+=1
            return layout,(features.detach().clone(),z.detach().clone(),
                         float(torch.distributions.Normal(mean,self.sigma).log_prob(z).sum()))

    def decide(self,obs,period):
        if period<self.t_warmup:return 0
        if self.rng.random()<.2:return int(self.rng.integers(2))
        with torch.no_grad():return int(self.t(torch.as_tensor(obs,dtype=torch.float32)).argmax())

    def observe_successor(self,obs,period):
        # The next physical decision is observed at the start of period, but
        # the previous arrival-owned reward may not settle until period+1.5s.
        if period>1:self.t_successors[period-1]=np.asarray(obs,dtype=np.float32).copy()
        self._admit_ready()

    def record_decision(self,obs,action,period):
        if period>0:
            if period in self.t_actions:raise RuntimeError('Duplicate T action')
            self.t_actions[period]=(np.asarray(obs,dtype=np.float32).copy(),int(action))

    def _admit_ready(self):
        for p in sorted(set(self.t_actions)&set(self.t_rewards)&set(self.t_successors)-self.t_admitted):
            obs,action=self.t_actions[p]
            self.t_replay.append((obs,action,self.t_rewards[p],self.t_successors[p],False))
            self.t_admitted.add(p)

    def record_reward(self,period,reward,sample,executed):
        if not math.isfinite(reward):raise FloatingPointError('Nonfinite macro reward')
        self.last_reward=float(reward)
        self.t_rewards[period]=float(reward)
        self.records.append((period,float(reward)))
        if executed and period>0:
            self.executed_count+=1
            self.executed.append((period,sample,float(reward)))
        self._admit_ready()
        if (period+1)%self.d_interval==0:self.update_d()

    def finish_period(self,period):
        if (period+1)%self.t_interval==0 and len(self.t_replay)>=self.t_batch and len(self.t_admitted)>self.t_last_update_admitted:
            self.update_t()
            self.t_last_update_admitted=len(self.t_admitted)

    def update_t(self):
        if len(self.t_replay)<self.t_batch:return
        picks=self.rng.integers(len(self.t_replay),size=self.t_batch)
        rs=[self.t_replay[int(i)] for i in picks]
        x=torch.as_tensor(np.stack([r[0] for r in rs]),dtype=torch.float32)
        a=torch.as_tensor([r[1] for r in rs],dtype=torch.long)
        reward=torch.as_tensor([r[2] for r in rs],dtype=torch.float32)
        y=torch.as_tensor(np.stack([r[3] for r in rs]),dtype=torch.float32)
        done=torch.as_tensor([r[4] for r in rs],dtype=torch.bool)
        with torch.no_grad():
            nxt=self.t_target(y).gather(1,self.t(y).argmax(1)[:,None]).squeeze(1)
            target=reward+.99*(~done).to(torch.float32)*nxt
        loss=TF.smooth_l1_loss(self.t(x).gather(1,a[:,None]).squeeze(1),target)
        if not torch.isfinite(loss):raise FloatingPointError('Nonfinite T loss')
        self.topt.zero_grad();loss.backward()
        nn.utils.clip_grad_norm_(self.t.parameters(),5.,error_if_nonfinite=True)
        self.topt.step();self.t_updates+=1;self.t_losses.append(float(loss))
        if self.t_updates%64==0:self.t_target.load_state_dict(self.t.state_dict())

    def update_d(self):
        if not self.executed:return
        # P8: only executed REDEPLOY scored, no invented counterfactual reward.
        losses=[]
        actual=dict(self.records)
        final=max(actual) if actual else -1
        for period,(features,latent,behavior_logp),r in self.executed:
            if any(t not in actual for t in range(period,final+1)):
                continue
            factual_return=sum(.99**(t-period)*actual[t] for t in range(period,final+1))
            mean=self.d(features)
            logp=torch.distributions.Normal(mean,self.sigma).log_prob(latent).sum()
            ratio=float(logp.detach())-behavior_logp
            if abs(ratio)>12:continue
            losses.append(-math.exp(ratio)*factual_return*logp/896.)
        if losses:
            loss=torch.stack(losses).mean()
            if not torch.isfinite(loss):raise FloatingPointError('Nonfinite D loss')
            self.dopt.zero_grad();loss.backward()
            nn.utils.clip_grad_norm_(self.d.parameters(),5.,error_if_nonfinite=True)
            self.dopt.step();self.d_updates+=1;self.d_losses.append(float(loss))
        self.executed.clear()

    def finish(self,terminal=False):
        # Only an actual 168th physical decision is a T horizon terminal.
        if terminal and self.t_actions:
            p=max(self.t_actions)
            if p in self.t_rewards and p not in self.t_admitted:
                obs,action=self.t_actions[p]
                self.t_replay.append((obs,action,self.t_rewards[p],
                                      np.zeros(74,dtype=np.float32),True))
                self.t_admitted.add(p)
        if terminal and len(self.t_replay)>=self.t_batch:
            self.update_t()
        self.update_d()


@dataclass
class DSample:
    period:int
    features:torch.Tensor
    latent:torch.Tensor
    behavior_log_probability:float
    proposal_identity:str


class StrictP8:
    """Source P8 OnlineDTCredit credit windows and optimizer semantics.
    A faithful standalone adapter is necessary because the original P8 class
    requires a Python P4 simulator object, replaced by the native runner.
    """
    def __init__(self,seed,*,sigma=.5,gamma=.99,t_warmup_periods=32,
                 t_update_interval=8,d_update_interval=8,t_batch=32):
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(int(seed)+559)
            self.d=DirectMatrix39();self.t=Timing74()
        self.dopt=torch.optim.Adam(self.d.parameters(),lr=3e-3)
        self.t_target=deepcopy(self.t).requires_grad_(False)
        self.topt=torch.optim.Adam(self.t.parameters(),lr=3e-4)
        self.np_rng=np.random.default_rng(seed)
        self.torch_rng=torch.Generator(device='cpu').manual_seed(int(seed))
        self.behavior_rng=np.random.default_rng(seed+1)
        self.sigma=sigma;self.gamma=gamma
        self.t_warmup=t_warmup_periods;self.t_interval=t_update_interval
        self.d_interval=d_update_interval;self.t_batch=t_batch
        self.t_replay=deque(maxlen=2048)
        self.proposals={};self.executions={};self.rewards={};self.successors={}
        self.t_admitted=set();self.d_last_closed_block=-1;self.d_baseline=None
        self.d_updates=self.t_updates=0;self.d_skipped_stale=0
        self.last_physical_period=-1;self.next_decision=1
        self.redeploy_count=0;self.keep_count=0;self.d_proposals=0
        self.last_reports=[]
    def propose(self,features,period):
        p=int(period)
        if p<=0 or p in self.proposals or p in self.executions:
            raise RuntimeError('P8 requires one nonbootstrap proposal per GS')
        features=torch.as_tensor(features,dtype=torch.float32).detach().clone()
        with torch.no_grad():
            mean=self.d(features)
            latent=mean+self.sigma*torch.randn(mean.shape,generator=self.torch_rng)
            matrix=decode_scores_original(latent.numpy())
            behavior=float(torch.distributions.Normal(mean,self.sigma).log_prob(latent).sum())
        ident=hashlib.sha256(matrix.tobytes()).hexdigest()
        self.proposals[p]=DSample(p,features,latent,behavior,ident)
        self.d_proposals+=1
        return matrix
    def decide(self,observation,p):
        epsilon=.20+(.05-.20)*min(1.,max(0.,p/5040.))
        if self.behavior_rng.random()<epsilon:
            return int(self.behavior_rng.integers(2))
        with torch.no_grad():
            return int(self.t(torch.as_tensor(observation,dtype=torch.float32)).argmax())
    def observe_decision(self,p,action,observation,candidate,old_layout):
        if p!=self.next_decision or action not in ('KEEP','REDEPLOY'):
            raise RuntimeError('P8 decision clock/action mismatch')
        sample=self.proposals.pop(p,None)
        identity=hashlib.sha256(candidate.tobytes()).hexdigest()
        previous=hashlib.sha256(old_layout.tobytes()).hexdigest()
        if sample is None or sample.proposal_identity!=identity:
            raise RuntimeError('P8 executed proposal identity mismatch')
        if action=='REDEPLOY' and identity!=previous:
            self.proposals[p]=sample
            self.redeploy_count+=1
        elif action=='KEEP':self.keep_count+=1
        x=np.asarray(observation,dtype=np.float32)
        if x.shape!=(74,) or not np.isfinite(x).all():raise RuntimeError('P8 74D observation invalid')
        self.executions[p]=(tuple(map(float,x)),int(action=='REDEPLOY'))
        preceding=p-1
        if preceding in self.executions and preceding%168!=167:
            self.successors[preceding]=tuple(map(float,x))
        self.next_decision+=1
    def settle(self,period,action,reward):
        p=int(period)
        if p in self.rewards:raise RuntimeError('Duplicate physical reward')
        if p==0 and action!='BOOTSTRAP':raise RuntimeError('Incorrect bootstrap credit')
        if p>0:
            if p not in self.executions:raise RuntimeError('Missing factual T action')
            if bool(action=='REDEPLOY')!=bool(self.executions[p][1]):
                raise RuntimeError('T physical action/Reward mismatch')
            if p in self.proposals and action!='REDEPLOY':
                raise RuntimeError('Unexecuted D sample credited')
        if not np.isfinite(reward):raise RuntimeError('Nonfinite actual reward')
        self.rewards[p]=float(reward)
    def _admit_t(self,end_period):
        new=[]
        for p in sorted(self.executions):
            if p in self.t_admitted or p>end_period or p not in self.rewards:continue
            terminal=(p%168==167)
            if not terminal and p not in self.successors:continue
            obs,action=self.executions[p]
            nxt=tuple([0.]*74) if terminal else self.successors.pop(p)
            self.t_replay.append((obs,action,self.rewards[p],nxt,terminal))
            self.t_admitted.add(p);new.append(p)
        return new
    def _update_t(self):
        if len(self.t_replay)<self.t_batch:return None
        batch=[self.t_replay[int(i)] for i in self.np_rng.integers(len(self.t_replay),size=self.t_batch)]
        x=torch.as_tensor(np.array([e[0] for e in batch]),dtype=torch.float32)
        nx=torch.as_tensor(np.array([e[3] for e in batch]),dtype=torch.float32)
        a=torch.as_tensor([e[1] for e in batch],dtype=torch.long)
        rew=torch.as_tensor([e[2] for e in batch],dtype=torch.float32)
        done=torch.as_tensor([e[4] for e in batch],dtype=torch.bool)
        with torch.no_grad():
            greedy=self.t(nx).argmax(1)
            target_next=self.t_target(nx).gather(1,greedy[:,None]).squeeze(1)
            target=rew+self.gamma*(~done).to(rew.dtype)*target_next
        q=self.t(x).gather(1,a[:,None]).squeeze(1)
        loss=F.smooth_l1_loss(q,target)
        if not torch.isfinite(loss):raise FloatingPointError('P8 T nonfinite')
        self.topt.zero_grad();loss.backward()
        grad=torch.nn.utils.clip_grad_norm_(self.t.parameters(),5.,error_if_nonfinite=True)
        self.topt.step();self.t_updates+=1
        if self.t_updates%64==0:self.t_target.load_state_dict(self.t.state_dict())
        return dict(loss=float(loss.detach()),grad_norm=float(grad))
    def _update_d_block(self,block,end_period):
        begin=1+block*self.d_interval;end=begin+self.d_interval
        if end-1>end_period or any(p not in self.rewards for p in range(begin,end)):
            return None
        losses=[];returns=[];stale=[]
        for p in range(begin,end):
            sample=self.proposals.pop(p,None)
            if sample is None:continue
            value=sum(self.gamma**(j-p)*self.rewards[j] for j in range(p,end))
            returns.append(value)
            mean=self.d(sample.features)
            logp=torch.distributions.Normal(mean,self.sigma).log_prob(sample.latent).sum()
            ratio=float(logp.detach())-sample.behavior_log_probability
            if not math.isfinite(ratio) or abs(ratio)>12.:
                self.d_skipped_stale+=1;stale.append(p);continue
            reference=self.d_baseline if self.d_baseline is not None else 0.
            losses.append(-math.exp(ratio)*(value-reference)*(logp/mean.numel()))
        report=None
        if losses:
            loss=torch.stack(losses).mean()
            if not torch.isfinite(loss):raise FloatingPointError('P8 D nonfinite')
            self.dopt.zero_grad();loss.backward()
            grad=torch.nn.utils.clip_grad_norm_(self.d.parameters(),5.,error_if_nonfinite=True)
            self.dopt.step();self.d_updates+=1
            report=dict(used=len(losses),loss=float(loss.detach()),grad_norm=float(grad),stale=stale)
        if returns:
            v=float(np.mean(returns))
            self.d_baseline=v if self.d_baseline is None else .95*self.d_baseline+.05*v
        self.d_last_closed_block=block
        return report or dict(used=0,reason='No executed D sample with factual block credit')
    def finish_period(self,p):
        if p!=self.last_physical_period+1:raise RuntimeError('P8 physical clock nonsequential')
        self.last_physical_period=p
        new=self._admit_t(p)
        tinfo=None
        if p>=self.t_warmup and (p+1)%self.t_interval==0:
            tinfo=self._update_t()
        dinfo=[]
        block=self.d_last_closed_block+1
        while p>=1+(block+1)*self.d_interval-1:
            result=self._update_d_block(block,p)
            if result is None:break
            dinfo.append(result);block+=1
        report=dict(period=p,T_admitted=new,T_update=tinfo,D_updates=dinfo,
            S_credit_is_physical=True,real_T_replay=len(self.t_replay),
            d_update_count=self.d_updates,t_update_count=self.t_updates)
        self.last_reports.append(report)
        if len(self.last_reports)>64:self.last_reports.pop(0)
        return report
