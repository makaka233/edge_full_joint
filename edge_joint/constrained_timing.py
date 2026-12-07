"""EXP091 finite-horizon timing DDQN. Scheduling/deployment agents are untouched."""
from copy import deepcopy
from dataclasses import dataclass, asdict
from hashlib import sha256
import json
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from edge_d._engine.edge_rl.agents import double_dqn_value
from edge_d._engine.edge_rl.replay import SReplay


@dataclass
class Transition:
    obs: list
    action: int
    next_obs: list
    terminated: bool
    period: int
    h: int
    cost: float
    released_P: float
    released_N: int
    released_legacy_delay_cost: float
    world: str
    source: str
    age: float
    command_age: float
    collection_step: int
    pair_id: str | None = None
    demand_change: float = 0.
    queue: float = 0.
    candidate: str = ''
    observation_available_micro: float = 0.
    credit_available_micro: float = 0.


def fingerprint(value):
    return sha256(json.dumps(value,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()


class Network(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder=nn.Sequential(nn.Linear(54,32),nn.ReLU(),nn.Linear(32,16),nn.ReLU())
        self.value=nn.Linear(16,1);self.advantage=nn.Linear(16,2)

    def forward(self,x):
        hidden=self.encoder(x);a=self.advantage(hidden)
        return self.value(hidden)+a-a.mean(-1,keepdim=True)


class Agent:
    def __init__(self,network_seed,sampling_seed,behavior_seed,arm,scales):
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(network_seed);self.online=Network()
        self.target=deepcopy(self.online).requires_grad_(False)
        self.optimizer=torch.optim.Adam(self.online.parameters(),lr=3e-4)
        self.replay=SReplay(20000,10**12)
        self.sampling=np.random.default_rng(sampling_seed);self.behavior=np.random.default_rng(behavior_seed)
        self.arm=arm;self.scales=deepcopy(scales);self.lam=1.;self.lambda_version=0
        self.updates=0;self.decisions=0;self.factual_clock=0;self.regular_syncs=0;self.boundary_syncs=0
        self.logs=[];self.exposures=[];self.content_hashes=[]

    @property
    def b(self):
        s=self.scales
        return s['bA'] if self.arm=='A' else -s['mean_cost_C0']-self.lam*s['mean_P_P0']

    def utilities(self,batch):
        if hasattr(self, 'system_credit'):
            risk = self.system_credit['mode'] == 'risk'
            return [-(t.cost + t.released_legacy_delay_cost + (t.released_severity if risk else 0.))
                    / self.system_credit['reward_scale'] for t in batch]
        if self.arm=='A':return [-(t.cost+t.released_legacy_delay_cost)/self.scales['A0'] for t in batch]
        return [-t.cost/self.scales['C0']-self.lam*t.released_P/self.scales['P0'] for t in batch]

    def add(self,transitions):
        assert len(self.replay)+len(transitions)<=20000
        self.replay.add(transitions)
        self.content_hashes.extend(fingerprint(asdict(t)) for t in transitions)
        self.exposures.extend([0]*len(transitions))

    def epsilon(self):return .20-.15*min(1.,self.decisions/1002.)

    @torch.no_grad()
    def act(self,obs,epsilon=0.):
        q=self.online(torch.tensor(obs,dtype=torch.float32)).numpy()
        if epsilon:
            explore=self.behavior.random()<epsilon
            action=int(self.behavior.integers(2)) if explore else int(q.argmax())
        else:explore=False;action=int(q.argmax())
        return action,q.tolist(),bool(explore)

    def update(self):
        rng=deepcopy(self.sampling);idx=rng.integers(len(self.replay),size=64).tolist()
        batch=self.replay.sample(64,0,self.sampling)
        assert rng.bit_generator.state==self.sampling.bit_generator.state
        x=torch.tensor([t.obs for t in batch],dtype=torch.float32)
        nx=torch.tensor([t.next_obs for t in batch],dtype=torch.float32)
        action=torch.tensor([t.action for t in batch]);done=torch.tensor([t.terminated for t in batch])
        u=torch.tensor(self.utilities(batch),dtype=torch.float32);b=self.b
        with torch.no_grad():
            value=double_dqn_value(self.online(nx),self.target(nx),torch.ones((64,2),dtype=torch.bool))
            y=u-b+(~done).float()*value
        aq = self.online(x, factual=True) if hasattr(self, 'system_credit') else self.online(x)
        q=aq.gather(1,action[:,None]).squeeze(1)
        loss=F.smooth_l1_loss(q,y,beta=1.)
        # Optional training-only auxiliary objective; absent for all historical agents.
        auxiliary_log={}
        if hasattr(self,'auxiliary_objective'):
            extra,auxiliary_log=self.auxiliary_objective()
            loss=loss+extra
        self.optimizer.zero_grad();loss.backward()
        grad=nn.utils.clip_grad_norm_(self.online.parameters(),5.,error_if_nonfinite=True)
        self.optimizer.step();self.updates+=1
        if self.updates%64==0:
            self.target.load_state_dict(self.online.state_dict());self.regular_syncs+=1
        for i in idx:self.exposures[i]+=1
        h=np.array([t.h for t in batch]);qa=aq.detach().numpy()
        log=dict(update=self.updates,lambda_value=self.lam,lambda_version=self.lambda_version,b=b,
            decisions=self.decisions,factual_clock=self.factual_clock,indices=idx,index_hash=fingerprint(idx),
            content_hash=fingerprint([self.content_hashes[i] for i in idx]),loss=float(loss.detach()),gradient=float(grad),
            td_mae=float((q.detach()-y).abs().mean()),centered_target=float(y.mean()),utility=float(u.mean()),
            q_keep=float(qa[:,0].mean()),q_redeploy=float(qa[:,1].mean()),
            Q_keep=float((qa[:,0]+h*b).mean()),Q_redeploy=float((qa[:,1]+h*b).mean()),
            delta_q=float((qa[:,1]-qa[:,0]).mean()),sampled_pair_transitions=sum(t.pair_id is not None for t in batch),
            regular_syncs=self.regular_syncs,boundary_syncs=self.boundary_syncs)
        log.update(auxiliary_log)
        self.logs.append(log);return log

    def block_sync(self,new_lambda=None):
        if new_lambda is not None:self.lam=float(new_lambda);self.lambda_version+=1
        self.target.load_state_dict(self.online.state_dict());self.boundary_syncs+=1

    def state(self):
        return dict(online=self.online.state_dict(),target=self.target.state_dict(),optimizer=self.optimizer.state_dict(),
            replay=[asdict(t) for t in self.replay.data],position=self.replay.position,
            sampling=self.sampling.bit_generator.state,behavior=self.behavior.bit_generator.state,
            meta={k:deepcopy(getattr(self,k)) for k in ('arm','scales','lam','lambda_version','updates','decisions','factual_clock',
                'regular_syncs','boundary_syncs','logs','exposures','content_hashes')})

    def restore(self,state):
        self.online.load_state_dict(state['online']);self.target.load_state_dict(state['target'])
        self.optimizer.load_state_dict(state['optimizer']);self.replay.data=[Transition(**t) for t in state['replay']]
        self.replay.position=state['position'];self.sampling.bit_generator.state=state['sampling'];self.behavior.bit_generator.state=state['behavior']
        for k,v in state['meta'].items():setattr(self,k,deepcopy(v))
