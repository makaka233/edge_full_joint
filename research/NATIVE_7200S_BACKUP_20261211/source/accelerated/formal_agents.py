"""P7 architecture compatible 24-feature DDQN and P8 architecture compatible D/T.

Single continuous native V1 physics. There is NO PPO, candidate layout pool,
replica cap, reward clipping, fake GS terminal, or reward filtering.

Caveat: standalone lifecycle feature generator is reconstructed from V1's
available demand telemetry; it is NOT the original EXP112 UserPlan.summary.
"""
from __future__ import annotations
import math
from collections import deque
from dataclasses import dataclass
from copy import deepcopy
import numpy as np
import torch
from torch import nn
from torch.nn import functional as TF
import sys
sys.path.insert(0,str(__import__("pathlib").Path(__file__).resolve().parents[1]))
from deployment_resources import legal, RAM_STAGE, SSD_STAGE, RAM_NODE, SSD_NODE


class DuelingS24(nn.Module):
    """Exact original DuelingNetwork backbone, 24 competition features."""
    def __init__(self, hidden=64):
        super().__init__()
        self.encoder=nn.Sequential(nn.Linear(24,hidden),nn.ReLU(),nn.Linear(hidden,hidden),nn.ReLU())
        self.advantage=nn.Sequential(nn.Linear(2*hidden,hidden),nn.ReLU(),nn.Linear(hidden,1))
        self.value=nn.Sequential(nn.Linear(hidden,hidden),nn.ReLU(),nn.Linear(hidden,1))

    def forward(self,x):
        h=self.encoder(x)
        global_h=h.mean(1)
        a=self.advantage(torch.cat((h,global_h[:,None].expand_as(h)),dim=-1)).squeeze(-1)
        mask=x[:,:,7]
        center=(a*mask).sum(1,keepdim=True)/mask.sum(1,keepdim=True).clamp_min(1.)
        return self.value(global_h)+a-center


class RealStageS24:
    """Native masked DDQN, terminal only for actual request completion/deadline."""
    def __init__(self,seed:int,capacity=25000):
        torch.manual_seed(int(seed)+941)
        self.online=DuelingS24()
        self.target=deepcopy(self.online).requires_grad_(False)
        self.optimizer=torch.optim.Adam(self.online.parameters(),lr=3e-4)
        self.buffer=deque(maxlen=capacity)
        self.rng=np.random.default_rng(int(seed)+401)
        self.updates=0
        self.terminal=0
        self.failed=0
        self.offered=0
        self.epsilon=.2

    def feed(self,samples):
        for item in samples:
            if item['obs'].shape!=(32,24) or item['next_obs'].shape!=(32,24):
                raise ValueError('Real native S24 samples have invalid shape')
            if item['action']<0 or not item['mask'][item['action']]:
                raise RuntimeError('Native physical stage selected an illegal node')
            if not math.isfinite(item['reward']):raise FloatingPointError('Nonfinite real stage credit')
            self.buffer.append(item)
            self.offered+=1
            self.terminal+=int(item['terminal'])
            self.failed+=int(item['terminal'] and item['reward']<-10.)

    def train(self,nupdates=4,batch=64):
        if len(self.buffer)<batch:return []
        report=[]
        for _ in range(nupdates):
            choices=self.rng.integers(len(self.buffer),size=batch)
            xs=[self.buffer[int(i)] for i in choices]
            x=torch.as_tensor(np.stack([t['obs'] for t in xs]),dtype=torch.float32)
            y=torch.as_tensor(np.stack([t['next_obs'] for t in xs]),dtype=torch.float32)
            nm=torch.as_tensor(np.stack([t['next_mask'] for t in xs]),dtype=torch.bool)
            action=torch.as_tensor([t['action'] for t in xs],dtype=torch.long)
            rew=torch.as_tensor([t['reward'] for t in xs],dtype=torch.float32)
            terminal=torch.as_tensor([t['terminal'] for t in xs],dtype=torch.bool)
            with torch.no_grad():
                best=self.online(y).masked_fill(~nm,-1e9).argmax(-1)
                nxt=self.target(y).gather(1,best[:,None]).squeeze(1)
                target=rew+.99*(~terminal).to(torch.float32)*nxt
            q=self.online(x).gather(1,action[:,None]).squeeze(1)
            loss=TF.smooth_l1_loss(q,target)
            if not torch.isfinite(loss):raise FloatingPointError('S nonfinite loss')
            self.optimizer.zero_grad();loss.backward()
            norm=nn.utils.clip_grad_norm_(self.online.parameters(),10.,error_if_nonfinite=True)
            self.optimizer.step()
            self.updates+=1
            with torch.no_grad():
                for a,b in zip(self.target.parameters(),self.online.parameters()):a.lerp_(b,.01)
            report.append(dict(loss=float(loss.detach()),grad_norm=float(norm)))
        return report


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
