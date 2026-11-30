"""Eight-step actor-critic and uncentered timing DDQN for EXP098."""
from copy import deepcopy
from types import SimpleNamespace
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from edge_joint.constrained_timing import Network
from edge_d._engine.edge_rl.replay import SReplay


def returns_n(rewards, bootstrap):
    out = []; value = float(bootstrap)
    for reward in reversed(rewards):
        value = float(reward) + value; out.append(value)
    return torch.tensor(out[::-1], dtype=torch.float32)


class Value(nn.Module):
    def __init__(self, inputs):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(inputs,64),nn.ReLU(),nn.Linear(64,32),nn.ReLU(),nn.Linear(32,1))

    def forward(self,x): return self.net(x).squeeze(-1)


class MacroValue(nn.Module):
    """Reuse the existing Gate value path; the unused policy head is not trained."""
    def __init__(self, gate):
        super().__init__()
        self.hidden=gate.hidden
        self.value=gate.value
        self.requires_grad_(True)

    def forward(self,x):return self.value(self.hidden(x)).squeeze(-1)


class Timing:
    def __init__(self, seed):
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(seed); self.online=Network()
        self.target=deepcopy(self.online).requires_grad_(False)
        self.optimizer=torch.optim.Adam(self.online.parameters(),lr=3e-4)
        self.replay=SReplay(20000,10**12)
        self.behavior=np.random.default_rng(seed+1);self.sampling=np.random.default_rng(seed+2)
        self.updates=self.decisions=self.transitions=0

    @torch.no_grad()
    def act(self,obs,epsilon):
        q=self.online(torch.tensor(obs,dtype=torch.float32))
        exploratory=epsilon>0 and self.behavior.random()<epsilon
        a=int(self.behavior.integers(2)) if exploratory else int(q.argmax())
        return a,q.tolist(),bool(exploratory)

    def add(self,obs,action,reward,next_obs,terminated,step):
        self.replay.add([SimpleNamespace(obs=obs,action=action,reward=reward,next_obs=next_obs,
                                        terminated=terminated,collection_step=step)])
        self.transitions+=1
        return 2 if len(self.replay)>=64 else 0

    def update(self):
        batch=self.replay.sample(64,0,self.sampling)
        x=torch.tensor([t.obs for t in batch],dtype=torch.float32)
        nx=torch.tensor([t.next_obs for t in batch],dtype=torch.float32)
        act=torch.tensor([t.action for t in batch])
        rewards=torch.tensor([t.reward for t in batch],dtype=torch.float32)
        alive=torch.tensor([not t.terminated for t in batch],dtype=torch.float32)
        with torch.no_grad():
            choice=self.online(nx).argmax(1)
            target=rewards+alive*self.target(nx).gather(1,choice[:,None]).squeeze(1)
        q=self.online(x).gather(1,act[:,None]).squeeze(1)
        loss=F.smooth_l1_loss(q,target)
        self.optimizer.zero_grad();loss.backward()
        norm=nn.utils.clip_grad_norm_(self.online.parameters(),5.,error_if_nonfinite=True)
        self.optimizer.step();self.updates+=1
        if self.updates%64==0:self.target.load_state_dict(self.online.state_dict())
        return dict(loss=float(loss.detach()),gradient=float(norm),td_mae=float((q.detach()-target).abs().mean()),update=self.updates,
                    sampled_reward_mean=float(rewards.mean()),target_mean=float(target.mean()))

    def state(self):
        return dict(online=self.online.state_dict(),target=self.target.state_dict(),optimizer=self.optimizer.state_dict(),
                    replay=self.replay,behavior=self.behavior.bit_generator.state,sampling=self.sampling.bit_generator.state,
                    updates=self.updates,decisions=self.decisions,transitions=self.transitions)

    def restore(self,v):
        for n in ('online','target','optimizer'):getattr(self,n).load_state_dict(v[n])
        self.replay=v['replay']
        self.behavior.bit_generator.state=v['behavior'];self.sampling.bit_generator.state=v['sampling']
        for n in ('updates','decisions','transitions'):setattr(self,n,v[n])


class StageSink:
    """Release real completed stage transitions without retaining full stage logs."""
    def __init__(self,replay,offset):
        self.replay=replay;self.gs_offset=offset;self.budget=0;self.closed=0;self.excluded=0;self.last_step=None

    def prefix(self,sim,gs,excluded):
        records=sim.transitions
        if excluded:
            self.excluded+=len(records)
            for t in records:
                if sim.dispatch_tags is not None:sim.dispatch_tags.pop((t.request_id,t.stage_index),None)
        else:
            for t in records:
                assert t.collection_step<=gs and t.mask[t.action] and np.isfinite(t.reward)
            self.replay.add(records);self.replay.prune(gs);self.closed+=len(records)
            if gs!=self.last_step:
                self.budget+=8 if len(self.replay)>=128 else 0
                self.last_step=gs
        sim.transitions=[]
        assert self.closed+self.excluded+len(sim.dispatch_tags)==sim.decisions
