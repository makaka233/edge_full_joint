"""P7/P8 training-credit semantic port, WITHOUT changing models or rewards.

Physics remains in native_exact.cpp. Reference behavior:
 edge_joint/physical_rebuild/p7_s_learning.py, p7_stages.py, p8_learning.py
 @ 733dbbc77d8e392e33808456efd1ed0297ab64df.
P7 stage reservoir is in C++ (4096 uniform entries per physical GS),
P7 SReplay is circular with uniform-with-replacement DDQN minibatches.
"""
from __future__ import annotations
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from collections import deque
from copy import deepcopy
from dataclasses import dataclass
import hashlib, math
import numpy as np
import torch
from torch.nn import functional as F
from formal_agents import RealStageS24,DirectMatrix39,Timing74
from deployment_resources import legal,RAM_STAGE,SSD_STAGE,RAM_NODE,SSD_NODE

class StrictS(RealStageS24):
    """Native P7 schedule and buffer; same Dueling backbone & gradient equations."""
    def __init__(self,seed,*,updates_per_macro=1,batch=64,capacity=32768):
        super().__init__(seed,capacity=capacity)
        self.data=[];self.position=0;self.capacity=capacity
        self.rng=np.random.default_rng(int(seed))
        self.version=0;self.next_macro=0
        self.updates_per_macro=updates_per_macro;self.batch=batch
        self.approved=0;self.pending=0;self.macro_receipts=[]
        self.last_observed=0;self.last_timeout=0;self.last_terminal=0
    @staticmethod
    def original_resource_q_prior(obs, latency_ref=1.0):
        """Verbatim P7 edge_s.agent.resource_advantage mathematical contract."""
        cpu_rate=obs[...,0]*20
        own_work=obs[...,8]*2
        service_time=own_work/cpu_rate.clamp_min(torch.finfo(obs.dtype).eps)
        cpu_queue,cpu_inflight,route_queue=torch.expm1(obs[...,16:19]).unbind(-1)
        solo_wire=obs[...,5]
        cost=service_time+cpu_queue+cpu_inflight+route_queue+solo_wire
        proxy=torch.log1p(cost/latency_ref)
        valid=obs[...,7]>.5
        center=(proxy*valid).sum(-1,keepdim=True)/valid.sum(-1,keepdim=True).clamp_min(1)
        return (center-proxy).masked_fill(~valid,0.)

    def team_q(self, obs, target=False):
        model=self.target if target else self.online
        return model(obs)+self.original_resource_q_prior(obs)

    def __getstate__(self):
        # Checkpoint-only serialization optimization: pack physical stage replay
        # contiguously, preserving EXACT sample order and values. Training
        # policy, replay capacity and random sampling semantics are unchanged.
        from native_bridge import SAMPLE_DTYPE
        state=self.__dict__.copy()
        data=self.data
        packed=np.empty(len(data),dtype=SAMPLE_DTYPE)
        for i,x in enumerate(data):
            packed['obs'][i]=x['obs'].reshape(-1)
            packed['next_obs'][i]=x['next_obs'].reshape(-1)
            packed['mask'][i]=x['mask'].astype(np.uint8)
            packed['next_mask'][i]=x['next_mask'].astype(np.uint8)
            for key,field in (('action','action'),('reward','reward'),
                    ('terminal','terminal'),('stage','stage'),('owner','owner'),
                    ('policy_version','policy_version'),('dispatch_period','dispatch_period'),
                    ('timed_out','timed_out')):
                packed[field][i]=x[key]
        state['data']=None
        state['_packed_native_replay']=packed
        return state

    def __setstate__(self,state):
        packed=state.pop('_packed_native_replay',None)
        self.__dict__.update(state)
        if packed is not None:
            self.data=[]
            for x in packed:
                self.data.append(dict(obs=x['obs'].reshape(32,24).copy(),
                  next_obs=x['next_obs'].reshape(32,24).copy(),
                  mask=x['mask'].astype(bool).copy(),
                  next_mask=x['next_mask'].astype(bool).copy(),
                  action=int(x['action']),reward=float(x['reward']),
                  terminal=bool(x['terminal']),stage=int(x['stage']),
                  owner=int(x['owner']),policy_version=int(x['policy_version']),
                  dispatch_period=int(x['dispatch_period']),
                  timed_out=bool(x['timed_out'])))

    def advance_macro(self,native,p):
        if p!=self.next_macro or native.time<(p+1)*7200-1.e-8:
            raise RuntimeError('P7 physical period misalignment')
        counters=native.stage_counters()
        rows,receipt=native.drain_samples24()
        count=counters['observed']-self.last_observed
        terminal=counters['terminal']-self.last_terminal
        timed_out=counters['timed_out']-self.last_timeout
        if len(rows)>4096 or len(rows)>count:raise RuntimeError('Corrupt P7 uniform sample receipt')
        if any((not np.isfinite(t['reward']) or t['dispatch_period']>p or
                t['action']<0 or not t['mask'][t['action']]) for t in rows):
            raise RuntimeError('Invalid P7 real stage sample')
        for row in rows:
            # The recorded behavior version belongs to DISPATCH, not completion.
            if row['policy_version']>self.version or row['dispatch_period']<0:
                raise RuntimeError('Source policy version is not causal')
            if len(self.data)<self.capacity:self.data.append(row)
            else:self.data[self.position]=row
            self.position=(self.position+1)%self.capacity
        self.approved+=count;self.pending=receipt['pending_stages']
        self.last_observed=counters['observed'];self.last_terminal=counters['terminal'];self.last_timeout=counters['timed_out']
        losses=[]
        if len(self.data)>=self.batch:
            for _ in range(self.updates_per_macro):
                ix=self.rng.integers(len(self.data),size=self.batch)
                xs=[self.data[int(i)] for i in ix]
                x=torch.as_tensor(np.stack([t['obs'] for t in xs]),dtype=torch.float32)
                y=torch.as_tensor(np.stack([t['next_obs'] for t in xs]),dtype=torch.float32)
                nm=torch.as_tensor(np.stack([t['next_mask'] for t in xs]),dtype=torch.bool)
                action=torch.as_tensor([t['action'] for t in xs],dtype=torch.long)
                reward=torch.as_tensor([t['reward'] for t in xs],dtype=torch.float32)
                terminal_=torch.as_tensor([t['terminal'] for t in xs],dtype=torch.bool)
                with torch.no_grad():
                    greedy=self.team_q(y).masked_fill(~nm,-1e9).argmax(-1)
                    target_next=self.team_q(y,target=True).gather(1,greedy[:,None]).squeeze(1)
                    targets=reward+.99*(~terminal_).float()*target_next
                q=self.team_q(x).gather(1,action[:,None]).squeeze(1)
                loss=F.smooth_l1_loss(q,targets)
                if not torch.isfinite(loss):raise FloatingPointError('Nonfinite P7 S loss')
                self.optimizer.zero_grad();loss.backward()
                grad=torch.nn.utils.clip_grad_norm_(self.online.parameters(),10.,error_if_nonfinite=True)
                self.optimizer.step();self.updates+=1
                with torch.no_grad():
                    for tgt,src in zip(self.target.parameters(),self.online.parameters()):
                        tgt.lerp_(src,.01)
                losses.append(dict(loss=float(loss.detach()),grad_norm=float(grad)))
            self.version+=1
        self.next_macro+=1
        info=dict(period=p,observed=count,selected=len(rows),terminal=terminal,timed_out=timed_out,
             pending=receipt['pending_stages'],S_updates=len(losses),total_S_updates=self.updates,
             S_version=self.version,sample_hash=hashlib.sha256(
                 b''.join(f"{r['owner']}:{r['stage']}:{r['dispatch_period']}:{r['policy_version']}\n".encode() for r in rows)).hexdigest())
        self.macro_receipts.append(info)
        return info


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
