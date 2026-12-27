"""Joint latent-policy credit and separate publication of physical knowledge."""
from collections import deque
from copy import deepcopy
from time import perf_counter

import numpy as np
import torch
from torch import nn

from agents.physics175 import label, physical_loss
from agents.rank176 import Policy, objective, physical_grid, categorical_kl
from agents.proposal176 import kl
from agents.loads176 import features
from training.learn175 import batch


def clip(params):
    return float(nn.utils.clip_grad_norm_(params,5.,error_if_nonfinite=True))


def interpolate(module, a, b, w):
    module.load_state_dict({k:torch.lerp(v,b[k],w) if v.is_floating_point() else b[k]
                            for k,v in a.items()})


class ExposureValue(nn.Module):
    """A factual one-period head plus a centered downstream correction.

    All rows of the same depth have the same remaining horizon. A common
    offset in their return does not identify any placement effect. At the
    last decision the downstream term is identically zero.
    """
    def __init__(self):
        super().__init__()
        self.register_buffer("rate",torch.ones(()))
        self.register_buffer("scale",torch.ones(()))
        self.register_buffer("seen",torch.zeros(()))
        self.stage = nn.Sequential(nn.Linear(4,12),nn.SiLU(),nn.Linear(12,2))
        width = 22*136*2+32*8*24+168+32*3+104*3+704+3296+3
        self.body = nn.Sequential(nn.Linear(width,96),nn.LayerNorm(96),nn.SiLU(),
                                  nn.Linear(96,48),nn.SiLU(),nn.Linear(48,2))
        nn.init.normal_(self.body[-1].weight,std=.001)
        nn.init.zeros_(self.body[-1].bias)

    def parts(self,s):
        carry = s["carry"].clamp_min(0).log1p()
        rem = s["residual"].clamp_min(0).log1p()
        left = 168.-s["t"]
        raw = torch.cat((self.stage(carry).flatten(1),s["h"].log1p().flatten(1),
                         rem.flatten(1),s["nodes"].log1p().flatten(1),s["links"].log1p().flatten(1),
                         s["previous"].flatten(1),s["feedback"].clamp_min(0).log1p(),
                         torch.stack((left/168.,carry.sum((1,2,3)).log1p(),rem.sum(1).log1p()),1)),1)
        a,b = self.body(raw).unbind(1)
        immediate = self.rate*torch.exp(torch.asinh(a))
        exposure = self.rate*(left-1.).clamp_min(0.)
        future = exposure*torch.exp(torch.asinh(b*self.scale/(exposure+self.scale)))
        return immediate,future

    def forward(self,s):
        now,future = self.parts(s)
        return now+future

    @torch.no_grad()
    def calibrate(self,costs):
        self.seen.add_(1.)
        w = max(1./float(self.seen),.04)
        self.rate.lerp_(costs.mean().clamp_min(1.e-6),w)
        self.scale.lerp_(costs.square().mean().sqrt().clamp_min(1.),w)


class Learner:
    def __init__(self,variant,size=16):
        self.variant = variant
        self.policy = Policy(size,variant)
        self.physics = nn.ModuleList([deepcopy(self.policy.physical),deepcopy(self.policy.resource)])
        self.critic = ExposureValue()
        self.actor_opt = torch.optim.Adam([
            dict(params=self.policy.proposal.parameters(),lr=.000065),
            dict(params=self.policy.select.parameters(),lr=.001)])
        self.world_opt = torch.optim.AdamW([
            dict(params=self.physics[0].parameters(),lr=.001),
            dict(params=self.physics[1].parameters(),lr=.003)],weight_decay=.0001)
        self.value_opt = torch.optim.Adam(self.critic.parameters(),lr=.001)
        self.recent = deque(maxlen=80)
        self.moments = deque(maxlen=24)
        self.release = .25
        self.step = 0

    def state(self):
        return {k:(v.state_dict() if isinstance(v,(nn.Module,torch.optim.Optimizer)) else v)
                for k,v in vars(self).items()}

    def restore(self,saved):
        if self.variant!=saved["variant"] or set(saved)!=set(vars(self)):
            raise ValueError("checkpoint implementation mismatch")
        for name,item in saved.items():
            obj = getattr(self,name)
            if hasattr(obj,"load_state_dict"):
                obj.load_state_dict(item)
            else:
                setattr(self,name,item)

    @torch.no_grad()
    def returns(self,lanes):
        ts = [t for lane in lanes for t in lane]
        v = self.critic(batch([t.path.state for t in ts]))
        after = self.critic(batch([b.after for a,b in lanes]))
        for i,(a,b) in enumerate(lanes):
            a.low, b.low = float(v[2*i]),float(v[2*i+1])
            b.target = b.cost+(0. if b.out["done"] else float(after[i]))
            a.target = a.cost+b.target
        return ts

    def train_actor(self,ts,pair):
        self.actor_opt.zero_grad(set_to_none=True)
        # Conditional controls never use current-period labels as coefficients.
        beta = 0.
        if len(self.moments)>=4:
            xy,xx = np.sum(self.moments,0)
            beta = float(np.clip(xy/max(1.e-12,xx),0.,1.))
        total = 0.
        rate = float(self.critic.rate)
        for k,t in enumerate(ts):
            lane,period = divmod(k,2)
            w = .0625 if lane in (pair,4) else .125
            outcome = t.target - t.low
            if period==0 and lane in (pair,4):
                # Same initial state and independent policy random streams.
                other = ts[8 if lane==pair else 2*pair]
                outcome = t.target-other.target
            obj = objective(self.policy,t.path,outcome,beta,rate)
            (w*obj/100.).backward()
            total += w*float(obj.detach())
        q,select = self.policy.proposal,self.policy.select
        old = [deepcopy(m.state_dict()) for m in (q,select)]
        opt = deepcopy(self.actor_opt.state_dict())
        a,b = clip(q.parameters()),clip(select.parameters())
        self.actor_opt.step()
        new = [deepcopy(m.state_dict()) for m in (q,select)]
        with torch.no_grad():
            for j in range(10):
                frac = 2.**-j
                if j:
                    for m,l,r in zip((q,select),old,new):
                        interpolate(m,l,r,frac)
                gaps = []
                for t in ts:
                    p=t.path
                    gap = kl(q,p.bundle)
                    x = torch.from_numpy(p.bundle.x).float()
                    u = self.policy.score(x,p.parts,p.pending,p.radio,p.state["t"].expand(len(x)))
                    gaps.append((gap,categorical_kl(p.logits,u)))
                    if sum(gaps[-1])>1.2:
                        break
                if len(gaps)==len(ts) and np.mean(np.sum(gaps,1))<=.30 and np.max(np.sum(gaps,1))<=1.2:
                    break
            else:
                for m,l in zip((q,select),old):
                    m.load_state_dict(l)
                self.actor_opt.load_state_dict(opt)
                frac = 0.
                gaps = [(0.,0.)]*len(ts)
        left,right = ts[2*pair],ts[8]
        def estimate(t):
            return float(t.path.estimates[t.path.index])
        d = estimate(left)-estimate(right)
        self.moments.append((d*(left.cost-right.cost),d*d))
        return dict(policy_norm=a,selector_norm=b,pg=total,beta=beta,fraction=frac,
                    proposal_kl=float(np.mean(gaps,0)[0]),selector_kl=float(np.mean(gaps,0)[1]),
                    joint_kl=float(np.mean(np.sum(gaps,1)))), np.array(gaps)[:,0]

    def train_value(self,ts,pair):
        # Compare against targets formed before any parameter or rate update.
        s = batch([t.path.state for t in ts])
        v = torch.tensor([t.target for t in ts],dtype=torch.float32)
        before = torch.tensor([t.low for t in ts],dtype=torch.float32)
        w = v.new_full((len(ts),),.125)
        w[[2*pair,2*pair+1,8,9]] = .0625
        observed = torch.tensor([t.cost for t in ts],dtype=torch.float32)
        for _ in range(4):
            now,future = self.critic.parts(s)
            error_now = (now-observed)/self.critic.scale
            e = (future-(v-observed))/self.critic.scale
            # Center matched time points separately. A common drift in the
            # historical rate must not be learned as action-dependent debt.
            center = (e*w).reshape(-1,2).sum(0)*2.
            contrast = (e.reshape(-1,2)-center).flatten()
            obj = (error_now.square()+contrast.square())@w + .125*(e[2*pair+1]-e[9]).square()
            self.value_opt.zero_grad(set_to_none=True)
            obj.backward()
            norm = clip(self.critic.parameters())
            self.value_opt.step()
        self.critic.calibrate(observed[:8])
        return dict(value=float(before@w),target=float(v@w),td_bias=float((v-before)@w),
                    value_norm=norm,value_rate=float(self.critic.rate),value_scale=float(self.critic.scale))

    def train_world(self,ts,pair,rng):
        rows = [(t.full,torch.tensor(t.path.x,dtype=torch.float32),t.labels) for t in ts]
        fixed = [2*pair,8]
        fresh = [rows[i] for i in fixed+[j for j in range(len(ts)) if j not in fixed]]
        history = []
        for turn in range(3):
            examples = fresh
            if turn and self.recent:
                ix = rng.choice(len(self.recent),6,replace=False)
                examples = fresh[:2]+fresh[1+turn::2]+[self.recent[i] for i in ix]
            os,x,y = zip(*examples)
            state,x,target = batch(os),torch.stack(x),batch(y)
            pred = self.physics[0](state,x)
            base,terms = physical_loss(pred,target,[(0,1)])
            raw = pred["y"].detach()
            feats = features(state,x,raw)
            true = torch.cat((target["y"][:,:3296],target["boundary_dwell"]),1)
            events = self.physics[1].objective(feats,physical_grid(raw),physical_grid(true).sum(1))
            self.world_opt.zero_grad(set_to_none=True)
            (base+events).backward()
            norms = [clip(m.parameters()) for m in self.physics]
            self.world_opt.step()
            history.append([float(base.detach()),float(events.detach())])
        self.recent.extend(rows)
        return dict(world_losses=history,world_norm=norms,terms={k:float(v) for k,v in terms.items()})

    @torch.no_grad()
    def publish(self,ts,proposal_kl):
        # Measure the entire changed distribution on the recorded banks.
        active = nn.ModuleList([self.policy.physical,self.policy.resource])
        old = deepcopy(active.state_dict())
        mix = self.release
        interpolate(active,old,self.physics.state_dict(),mix)
        gaps = []
        for t,delta in zip(ts,proposal_kl):
            p = t.path
            x = torch.from_numpy(p.bundle.x).float()
            logits = self.policy.decode(p.state,x)[1]
            gaps.append(delta+categorical_kl(p.logits,logits))
        if not np.isfinite(gaps).all():
            raise ArithmeticError("nonfinite latent KL")
        if np.mean(gaps)>.45 or max(gaps)>1.5:
            active.load_state_dict(old)
            self.release = max(.0001,mix*.5)
            return dict(physics_fraction=0.,trial_kl=float(np.mean(gaps)))
        self.release = min(1.,mix*1.3)
        return dict(physics_fraction=mix,trial_kl=float(np.mean(gaps)),joint_kl=float(np.mean(gaps)))

    def update(self,lanes,pair,split,rng):
        if split:
            raise AssertionError("latent paths must not share sampled prefixes")
        ts = self.returns(lanes)
        start = perf_counter()
        log,proposal_kl = self.train_actor(ts,pair)
        log["policy_s"]=perf_counter()-start
        log.update(self.train_value(ts,pair))
        start = perf_counter()
        log.update(self.train_world(ts,pair,rng))
        log.update(self.publish(ts,proposal_kl))
        log["physical_s"]=perf_counter()-start
        self.step += 1
        return log
