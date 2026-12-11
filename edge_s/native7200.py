"""Native 7200-second masked DDQN and original per-GS scheduler learning.

The native replay dtype is imported only when serializing actual checkpoints.
Reading or constructing the scheduler does not load the physical engine.
"""
from __future__ import annotations

import hashlib
import math
from collections import deque
from copy import deepcopy

import numpy as np
import torch
from torch import nn
from torch.nn import functional as TF
from torch.nn import functional as F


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
        from edge_joint.native7200.native_bridge import SAMPLE_DTYPE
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
