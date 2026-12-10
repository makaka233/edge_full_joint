"""Separate estimated-reward D/T learner. Never impersonates P8 full-physics credit."""
import math
from collections import deque
from copy import deepcopy
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from research.D_LEARNED.policy import DirectMatrixPolicy,decode_scores
from edge_joint.adaptive_physics import footprint,switch_cost,capacity_ok

CREDIT='FAST_ESTIMATED_MACRO_REWARD_V1'
NAMES=([f'service_rate_{i}' for i in range(10)]+
       [f'region_{i}_service_{j}' for i in range(4) for j in range(10)]+
       [f'region_{i}_demand_drift' for i in range(4)]+
       [f'region_{i}_{kind}_offered_pressure' for i in range(4) for kind in ('cpu','wireless')]+
       ['queue_active','queue_cpu_remaining','queue_wired_remaining','queue_wireless_remaining']+
       ['replica_fraction','holding_cost','candidate_switch_cost','changed_fraction']+
       ['daily_sin','daily_cos','since_last_switch','has_closed_previous_macro'])
assert len(NAMES)==74

def t_observation(env,previous,old,candidate,p,changed):
    """True known current intensity + observed previous macro, no future tape."""
    demand=np.asarray(env.w.node_demand(),float)
    if demand.shape!=(32,10):raise ValueError('Unexpected demand dimensions')
    regional=np.zeros((4,10))
    np.add.at(regional,env.w.regions,demand)
    x=[*demand.sum(0),*regional.ravel()]
    if previous is None:
        drift=np.zeros(4);queue=np.zeros(4);has=0.
    else:
        if previous['end_seconds']!=p*7200.:
            raise ValueError('T previous demand state is not adjacent')
        earlier=np.asarray(previous['demand']['region_service_rate'],float)
        drift=(regional.sum(1)-earlier.sum(1))/np.maximum(earlier.sum(1),.01)
        q=previous['queue']
        if q['status']=='NOT_OBSERVED':
            # The last feature is an explicit MISSINGNESS MASK.
            # Zeros in four queue slots are neutral placeholders only,
            # NOT physical claims of no queue or no residual work.
            queue=np.zeros(4);has=0.
        elif q['status'] in ('EMPIRICAL_MATCH','EXACT_CERTIFIED'):
            queue=np.array([q['active_foreground']/100.,
                sum(q['cpu_remaining'])/max(float(env.w.nodes[:,0].sum()),1.),
                sum(q['wired_remaining'])/max(sum(link[2] for link in env.w.directed),1.),
                sum(q['wireless_remaining'])/max(32.*300.,1.)])
            has=1.
        else:raise ValueError('Queue provenance not supported by fast T')
    x.extend(np.sign(drift)*np.log1p(np.abs(drift)))
    work=env.w.stages[:,0]
    for region in range(4):
        nodes=np.flatnonzero(env.w.regions==region)
        offered=sum(regional[region,s]*sum(work[k] for k in chain)
                    for s,chain in enumerate(env.c.services))
        cpu=float(env.w.nodes[nodes,0].sum())
        upload=sum(regional[region,s]*env.w.stages[chain[0],1]
                   for s,chain in enumerate(env.c.services))
        x.extend((np.log1p(offered/max(cpu,1e-8)),
                  np.log1p(upload/(len(nodes)*300.))))
    x.extend(queue)
    x.extend((old.mean(),env.cost['holding_weight']*footprint(env,old),
              switch_cost(env,old,candidate),
              np.count_nonzero(old!=candidate)/(28*32)))
    phase=2*math.pi*((p*7200)%86400)/86400.
    x.extend((math.sin(phase),math.cos(phase),min(1.,(p-changed)/168.),has))
    x=np.asarray(x,np.float32)
    if x.shape!=(74,) or not np.isfinite(x).all():raise ValueError('T74 contract invalid')
    return x

class FastTimingNetwork(nn.Module):
    def __init__(self):
        super().__init__()
        self.net=nn.Sequential(nn.Linear(74,64),nn.ReLU(),nn.Linear(64,32),
                               nn.ReLU(),nn.Linear(32,2))
    def forward(self,x):return self.net(x)

class FastDTCredit:
    def __init__(self,seed,warm=4):
        torch.manual_seed(seed+201)
        self.d=DirectMatrixPolicy()
        self.t=FastTimingNetwork()
        self.target=deepcopy(self.t).requires_grad_(False)
        self.dopt=torch.optim.Adam(self.d.parameters(),lr=.0003)
        self.topt=torch.optim.Adam(self.t.parameters(),lr=.0003)
        self.rand=torch.Generator().manual_seed(seed+392)
        self.rng=np.random.default_rng(seed+403)
        self.warm=warm
        self.druns=[]
        self.treplay=deque(maxlen=256)
        self.pending=None
        self.rewards=[]
        self.updates=dict(D=0,T=0)
    @torch.no_grad()
    def propose(self,env,features,p):
        x=features.detach().to(torch.float32)
        mean=self.d.mean_from_features(x).flatten()
        latent=mean+.5*torch.randn(mean.shape,generator=self.rand)
        matrix=decode_scores(env,latent.numpy()).matrix
        if not capacity_ok(matrix,env.spec,env.capacity):raise RuntimeError('D illegal matrix')
        return matrix,(p,x,latent,float(torch.distributions.Normal(mean,.5).log_prob(latent).sum()))
    def choose(self,obs,p):
        if p<self.warm:return 0
        if self.rng.random()<.3:return int(self.rng.integers(2))
        with torch.no_grad():return int(self.t(torch.as_tensor(obs[None])).argmax(1).item())
    def start(self,obs,p):
        if self.pending is not None:
            x,a,r=self.pending
            if p<self.warm+1:raise RuntimeError('T clock out of order')
            self.treplay.append((x,a,r,obs.copy()))
            self.pending=None
    def finish(self,p,obs,act,reward,source,sample,executed):
        if source!=CREDIT:raise ValueError('Do not write approximation into exact P8 ledger')
        if p!=len(self.rewards) or not math.isfinite(reward):raise RuntimeError('Credit clock invalid')
        self.rewards.append(float(reward))
        if executed and sample is not None:self.druns.append(sample)
        if p>=self.warm:self.pending=(obs.copy(),act,float(reward))
        if (p+1)%8==0:self._update_d(p)
        if p>=self.warm+2 and (p+1)%4==0:self._update_t()
    def _update_d(self,p):
        loss=[]
        for start,x,latent,behavior in self.druns:
            if start<p-7:continue
            v=sum(.99**(j-start)*self.rewards[j] for j in range(start,p+1))
            m=self.d.mean_from_features(x).flatten()
            lp=torch.distributions.Normal(m,.5).log_prob(latent).sum()
            importance=(lp.detach()-behavior).clamp(-8.,8.).exp()
            loss.append(-importance*v*lp/m.numel())
        if loss:
            z=torch.stack(loss).mean()
            if not torch.isfinite(z):raise FloatingPointError('D gradient')
            self.dopt.zero_grad();z.backward()
            nn.utils.clip_grad_norm_(self.d.parameters(),5,error_if_nonfinite=True)
            self.dopt.step();self.updates['D']+=1
        self.druns=[]
    def _update_t(self):
        if len(self.treplay)<2:return
        batch=[self.treplay[int(i)] for i in self.rng.integers(len(self.treplay),size=4)]
        x=torch.as_tensor(np.stack([z[0] for z in batch]),dtype=torch.float32)
        nx=torch.as_tensor(np.stack([z[3] for z in batch]),dtype=torch.float32)
        a=torch.as_tensor([z[1] for z in batch],dtype=torch.long)
        r=torch.as_tensor([z[2] for z in batch],dtype=torch.float32)
        with torch.no_grad():
            index=self.t(nx).argmax(-1)
            target=r+.99*self.target(nx).gather(1,index[:,None]).flatten()
        q=self.t(x).gather(1,a[:,None]).flatten()
        loss=F.smooth_l1_loss(q,target)
        if not torch.isfinite(loss):raise FloatingPointError('T gradient')
        self.topt.zero_grad();loss.backward()
        nn.utils.clip_grad_norm_(self.t.parameters(),5,error_if_nonfinite=True)
        self.topt.step()
        self.target.load_state_dict(self.t.state_dict())
        self.updates['T']+=1
