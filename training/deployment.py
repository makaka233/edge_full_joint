"""D01 training contracts. No implicit optimizer steps or simulator rollouts."""
from __future__ import annotations

from dataclasses import dataclass
from copy import deepcopy
from hashlib import sha256
import math

import numpy as np
import torch
from torch.nn import functional as F

from agents.deployment.actor import Proposal
from simulation.reward import WEIGHTS, holding_cost, legal, switch_cost, system_reward


@dataclass(frozen=True)
class Decision:
    proposal: Proposal
    action: str
    layout: np.ndarray
    changed: bool
    cost: float
    candidate_id: str

    @property
    def joint_sample(self):
        # Includes both KEEP and identical REDEPLOY proposals. A deterministic
        # initial placement has no behavior density to differentiate.
        return self.proposal if self.proposal.sigma > 0 else None


def submit(runner, old, proposal, decide=None):
    """T observes the exact submitted candidate. None denotes a scheduled install."""
    candidate = proposal.matrix.detach().cpu().numpy().copy()
    if candidate.dtype != bool or not legal(candidate):
        raise ValueError("Illegal D matrix")
    identity = sha256(candidate.tobytes()).hexdigest()
    candidate.setflags(write=False)
    if old is None:
        if runner.time != 0 or decide is not None or proposal.sigma != 0:
            raise ValueError("Bootstrap requires a deterministic first placement")
        action = "BOOTSTRAP"
        before = candidate
    else:
        if old.dtype != bool or not legal(old) or not np.array_equal(old, runner.read_layout()):
            raise ValueError("Stale previous deployment")
        before = old.copy()
        action = "REDEPLOY" if decide is None else decide(candidate)
        if action not in ("KEEP", "REDEPLOY"):
            raise ValueError("Invalid timing action")
    if sha256(candidate.tobytes()).hexdigest() != identity:
        raise ValueError("T changed the proposal")
    layout = before if action == "KEEP" else candidate
    changed = not np.array_equal(before, layout)
    if changed or action == "BOOTSTRAP":
        runner.set_layout(layout)
    if runner.read_layout().tobytes() != layout.tobytes():
        raise RuntimeError("Executed matrix differs from timing decision")
    return Decision(proposal, action, layout.copy(), changed,
                    float(holding_cost(layout) + switch_cost(before, layout)), identity)


def phase(period):
    """Zero-based 84+84 GS trial. Clock opportunities, never synthetic updates."""
    if period < 0 or period >= 168:
        raise ValueError("Outside D01 trial")
    return dict(bootstrap=period == 0,
                propose=period >= 84 or period % 4 == 0,
                timing=period >= 84,
                synchronize=(period+1) % 4 == 0)


@dataclass(frozen=True)
class Pair:
    center: torch.Tensor
    noise: torch.Tensor
    sigma: float
    positive: torch.Tensor
    negative: torch.Tensor


@torch.no_grad()
def paired_proposals(actor, state, generator, sigma=.5):
    """Offline only. Return both arms before observing any outcome."""
    if not math.isfinite(sigma) or sigma <= 0 or generator is None:
        raise ValueError("Pair requires an explicit generator and positive sigma")
    center = actor(state)
    noise = torch.randn(center.shape, device=center.device, generator=generator)
    step = sigma*noise
    a, b = actor.decode(torch.stack((center + step, center - step)))
    return Pair(center, noise, sigma, a, b)


def independent_return(layout, means, horizon):
    """Fixed-H new cohorts, no switch or pre-existing cohort charge."""
    if horizon < 1 or len(means) != horizon or not legal(layout):
        raise ValueError("Incorrect deployment horizon or matrix")
    if any(x is None or not math.isfinite(x) or x < 0 for x in means):
        raise ValueError("Unsettled independent branch")
    return sum(system_reward(x, holding_cost(layout)) for x in means)


def _check_center(mean, center):
    # In eval mode PyTorch uses different fused attention kernels under
    # no_grad. Allow float32 roundoff, but reject stale behavior means.
    if mean.shape != center.shape or not torch.allclose(mean.detach(), center, rtol=1e-6, atol=2e-6):
        raise ValueError("Recompute with the same behavior parameters and state")


def pair_loss(mean, pair, positive, negative):
    """Minimize the negative score estimator. No gradient through noise or G."""
    _check_center(mean, pair.center)
    if positive is None or negative is None:
        raise ValueError("Both real branches must settle")
    a, b = [torch.as_tensor(x, device=mean.device, dtype=mean.dtype).detach()
            for x in (positive, negative)]
    if a.shape != b.shape or a.shape != pair.noise.shape[:-1] or not torch.isfinite(a-b).all():
        raise ValueError("Missing or invalid paired feedback")
    slope = (a-b) / (2*pair.sigma)
    return -(slope * (mean * pair.noise.detach()).sum(-1)).mean()


def startup_pair_loss(mean, pair, passed, warm):
    """Two-GS startup score estimator with a separate score at each decision.

    passed counts consecutive 30-second checks in each arm. Only a surviving
    arm has a second decision. Its own return-to-go multiplies its own signed
    noise; the two second states generally differ. No completed-only filter.
    """
    if len(passed) != 2 or len(warm) != 2:
        raise ValueError("Need both arms")
    if any(type(k) is not int or not 0 <= k <= 480 for k in passed):
        raise ValueError("Invalid number of passed startup checks")
    loss = pair_loss(mean, pair, passed[0]/480, passed[1]/480)
    for k, score in zip(passed, warm):
        if (k >= 240) != (score is not None):
            raise ValueError("Missing or spurious second decision")
        if score is not None:
            second_mean, signed_eps = score
            if second_mean.shape != mean.shape or signed_eps.shape != mean.shape:
                raise ValueError("Wrong second score shape")
            loss = loss - ((k-240)/480) * (second_mean*signed_eps.detach()).sum() / (2*pair.sigma)
    return loss


@dataclass(frozen=True)
class VotePair:
    obs: object
    anchor: torch.Tensor
    coordinates: torch.Tensor
    eps: torch.Tensor
    positive: torch.Tensor
    negative: torch.Tensor


@torch.no_grad()
def vote_pair(actor, obs, generator):
    """Independent offline arms, sharing exactly one pre-decision state."""
    if generator is None:
        raise ValueError('Exploration needs its own seed')
    base = actor.anchor(obs)
    center = actor.coordinates(obs, base)
    eps = torch.randn(center.shape, generator=generator, device=center.device)
    scale = actor.scales(base)
    plus, minus = actor.decode(base + scale*torch.stack([center+eps, center-eps]))
    return VotePair(obs, base, center, eps, plus, minus)


def physical_contrast(plus, minus, hold=None):
    """Return one preference for a matched pair, not a surrogate E2E value.

    Cold arms each keep their placement. Warm arms share a KEEP continuation.
    For completed matches subtracting the common KEEP value cancels exactly.
    """
    for row in [plus, minus] + ([] if hold is None else [hold]):
        k, result = row['passed'], row['complete']
        if type(k) is not int or not 0 <= k <= 480:
            raise ValueError('Invalid checkpoint count')
        if result is not None and (k != 480 or not math.isfinite(result['reward'])):
            raise ValueError('Cannot use incomplete or non-finite reward')
    a, b = plus['complete'], minus['complete']
    if (a is None) != (b is None):
        return dict(source='settlement', weight=1. if a is not None else -1., reward_gap=None)
    if a is None:
        width = 240 if hold is not None else 480
        return dict(source='progress', weight=(plus['passed']-minus['passed'])/width, reward_gap=None)
    difference = a['reward']-b['reward']
    return dict(source='reward', weight=difference/(1.+abs(difference)), reward_gap=difference)


class DeploymentUpdate:
    """One optimizer per role. Test proposed steps in whitened output space.

    This is an empirical constraint over observed states; no unseen-state
    guarantee. No rollouts, outcome queries or candidate ranking in backtracking.
    """
    def __init__(self, actor, radius=2., total=6.):
        if not 0 < radius <= total or not math.isfinite(total):
            raise ValueError('Invalid distribution budgets')
        self.actor = actor
        self.radius, self.total = radius, total
        self.optimizer = torch.optim.Adam([
            dict(params=actor.policy.parameters(), lr=3e-4),
            dict(params=[actor.level], lr=.25)])
        self.states = []

    def update(self, pairs):
        actor, optimizer = self.actor, self.optimizer
        optimizer.zero_grad(set_to_none=True)
        record = dict(pairs=len(pairs), applied=False, norm=0., fraction=0.,
                      max_step=0., max_total=0.)
        if not pairs:
            return record
        for pair, signal in pairs:
            value = actor.coordinates(pair.obs, pair.anchor)
            _check_center(value, pair.coordinates)
            if not math.isfinite(signal) or abs(signal)>1.:
                raise ValueError('Invalid paired contrast')
            # z = anchor + scale*(coordinates + eps); d log p / d coordinates = eps.
            (-signal*(value*pair.eps).sum()/(2*len(pairs))).backward()
            if not any(obs is pair.obs for obs, _ in self.states):
                self.states.append((pair.obs, pair.anchor))
        norm = torch.nn.utils.clip_grad_norm_(actor.parameters(), 5., error_if_nonfinite=True)
        record['norm'] = float(norm)
        if norm > 0:
            self._constrain(record)
        return record

    @torch.no_grad()
    def _constrain(self, record):
        params = [p for p in self.actor.parameters() if p.requires_grad]
        old = [p.clone() for p in params]
        state = deepcopy(self.optimizer.state_dict())
        def outputs():
            return torch.stack([self.actor.coordinates(s, a) for s, a in self.states])
        before = outputs()
        try:
            self.optimizer.step()
            candidate = [p.clone() for p in params]
            for k in range(16):
                fraction = .5**k
                for p, start, end in zip(params, old, candidate):
                    p.copy_(torch.lerp(start, end, fraction))
                after = outputs()
                step = float((after-before).norm(dim=1).max())
                total = float(after.norm(dim=1).max())
                if 0 < step <= self.radius and total <= self.total:
                    record.update(applied=True, fraction=fraction, max_step=step, max_total=total)
                    break
        finally:
            if not record['applied']:
                for p, start in zip(params, old):
                    p.copy_(start)
                self.optimizer.load_state_dict(state)


def joint_losses(mean, decision, value, target):
    """Joint policy loss and separate pre-proposal critic regression."""
    sample = decision.joint_sample
    if sample is None or target is None or not math.isfinite(target):
        raise ValueError("Need a sampled proposal and a valid joint target")
    if mean.shape != sample.latent.shape or value.ndim != 0:
        raise ValueError("Expected one pre-proposal baseline and one latent")
    _check_center(mean, sample.center)
    density = torch.distributions.Normal((mean - mean.detach()) + sample.center.detach(), sample.sigma)
    logp = density.log_prob(sample.latent.detach()).sum()
    y = value.new_tensor(float(target))
    return -(y-value.detach())*logp, F.mse_loss(value, y)


def block_target(credits, next_value, gamma=.99):
    """Four GS bootstrap. At true termination include settlement credit first."""
    if len(credits) != 4 or not all(math.isfinite(x) for x in (*credits, next_value)):
        raise ValueError("A full block and a finite continuation value are required")
    return sum(gamma**i * float(r) for i, r in enumerate((*credits, next_value)))


class CohortCredit:
    """Incremental time integral by arrival cohort, including terminal background flow.

    For period k supply runner.cohort_ages(min(k+1, horizon)) at its right
    boundary. Each observation is cumulative, never a partial cohort mean.
    """
    def __init__(self, horizon, gamma=.99):
        if horizon < 1 or not 0 < gamma <= 1:
            raise ValueError("Invalid horizon or discount")
        self.horizon, self.gamma = horizon, gamma
        self.last = np.empty((0, 4))
        self.period = 0

    def record(self, period, ages, cost):
        k = self.period
        a = np.asarray(ages, dtype=np.float64)
        n = min(k+1, self.horizon)
        if period != k or a.shape != (n, 4) or not np.isfinite(a).all() or (a < 0).any():
            raise ValueError("Invalid cohort snapshot or boundary")
        if not math.isfinite(cost) or cost < 0 or (k >= self.horizon and cost != 0):
            raise ValueError("Invalid cost or charged background period")
        count, pending, done, age = a.T
        prev = self.last
        m = len(prev)
        if ((a[:, :2] != np.floor(a[:, :2])).any() or (pending > count).any()
                or ((pending == 0) & (age != 0)).any()
                or ((pending == count) & (done != 0)).any()
                or not np.array_equal(prev[:, 0], count[:m])
                or (pending[:m] > prev[:, 1]).any()
                or (done[:m] < prev[:, 2]).any()
                or ((prev[:, 1] == 0) & (done[:m] != prev[:, 2])).any()):
            raise ValueError("Invalid or reopened arrival cohort")
        integral = done + age
        integral[:m] -= prev[:, 2] + prev[:, 3]
        if (integral < -1e-8).any():
            raise ValueError("Negative delay increment")
        by_cohort = np.divide(integral, count, out=np.zeros(n), where=count > 0)
        credit = -WEIGHTS['delay_weight'] * (self.gamma**(np.arange(n)-k) @ by_cohort) - cost
        self.last = a.copy()
        self.period += 1
        return float(credit)

    @property
    def settled(self):
        return self.period >= self.horizon and not self.last[:, 1].any()


class PlacementPPO:
    """D12 on-policy PPO/GAE. Rollout cuts bootstrap; backlog never terminates."""
    def __init__(self,seed,lr=3e-4,gamma=.99,lam=.95,variant='baseline'):
        from agents.deployment.policy import JointPlacementPPO,RelationalPlacementPPO
        if variant not in ('baseline','relational','no-chain','no-prefix'):raise ValueError('Unknown placement variant')
        self.variant=variant
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(seed)
            self.actor=(JointPlacementPPO() if variant=='baseline' else
                RelationalPlacementPPO(chain=variant!='no-chain',prefix=variant!='no-prefix'))
        self.optimizer=torch.optim.Adam(self.actor.parameters(),lr=lr)
        self.generator=torch.Generator().manual_seed(seed+127)
        self.gamma,self.lam=gamma,lam
        self.updates=0

    @staticmethod
    def advantages(rewards,values,bootstrap,gamma=.99,lam=.95):
        result=np.empty(len(rewards),dtype=np.float64)
        following=float(bootstrap);running=0.
        for i in reversed(range(len(rewards))):
            delta=rewards[i]+gamma*following-values[i]
            running=delta+gamma*lam*running
            result[i]=running;following=values[i]
        return result,result+np.asarray(values)

    def update(self,rollout,bootstrap):
        adv,targets=self.advantages([r['reward'] for r in rollout],
            [r['value'] for r in rollout],bootstrap,self.gamma,self.lam)
        # No batch-mean subtraction with one sample. Scale changes magnitude,
        # not the sign of evidence relative to the pre-action value baseline.
        scale=max(1.,float(np.sqrt(np.mean(adv**2))))
        reports=[]
        for epoch in range(3):
            losses=[];kls=[];ratios=[]
            for i,r in enumerate(rollout):
                _,_,logp,entropy,value=self.actor.action(r['obs'],trace=r['trace'])
                change=logp-r['logp']
                ratio=torch.exp(change)
                a=value.new_tensor(adv[i]/scale)
                policy=-torch.minimum(ratio*a,ratio.clamp(.8,1.2)*a)*self.gamma**r['period']
                critic=F.smooth_l1_loss(value,value.new_tensor(targets[i]))
                # Entropy remains reported; no extra entropy reward/objective.
                losses.append(policy+.5*critic)
                kls.append(float((ratio.detach()-1)-change.detach()))
                ratios.append(float(ratio.detach()))
            kl=float(np.mean(kls))
            if epoch and kl>.03:break
            loss=torch.stack(losses).mean()
            if not torch.isfinite(loss):raise FloatingPointError('Nonfinite PPO loss')
            self.optimizer.zero_grad(set_to_none=True);loss.backward()
            norm=torch.nn.utils.clip_grad_norm_(self.actor.parameters(),.5,error_if_nonfinite=True)
            self.optimizer.step()
            reports.append(dict(epoch=epoch,loss=float(loss.detach()),kl=kl,
                                ratios=ratios,grad_norm=float(norm)))
        self.updates+=1
        return dict(update=self.updates,advantages=adv.tolist(),targets=targets.tolist(),epochs=reports)

    def tail_update(self,obs,reward,next_obs,terminal):
        value=self.actor.encode(obs)[2]
        with torch.no_grad():
            bootstrap=0. if terminal else float(self.actor.encode(next_obs)[2])
        target=value.new_tensor(reward+self.gamma*bootstrap)
        loss=F.smooth_l1_loss(value,target)
        self.optimizer.zero_grad(set_to_none=True)
        # No deployment decisions in the settlement tail: only calibrate the
        # value readout, without moving the policy's shared state encoder.
        params=list(self.actor.value.parameters())
        grads=torch.autograd.grad(loss,params)
        for p,g in zip(params,grads):p.grad=g
        torch.nn.utils.clip_grad_norm_(self.actor.parameters(),.5,error_if_nonfinite=True)
        self.optimizer.step()
        return dict(value=float(value.detach()),target=float(target),terminal=terminal)


class CanonicalActorCritic:
    """D16 mechanism prototype: one on-policy score-function step, separate value fit.

    Targets must be supplied in original units and explicitly identified as MC
    or bootstrapped. This is deliberately not token-wise PPO clipping.
    """
    def __init__(self,seed,policy_lr=3e-4,value_lr=3e-3):
        from agents.deployment.policy import CanonicalPlacementPolicy,PrefixValue
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(seed)
            self.policy=CanonicalPlacementPolicy();self.critic=PrefixValue()
        self.policy_optimizer=torch.optim.Adam(self.policy.parameters(),lr=policy_lr)
        self.value_optimizer=torch.optim.Adam(self.critic.parameters(),lr=value_lr)
        self.generator=torch.Generator().manual_seed(seed+127)
        self.policy_version=0

    @torch.no_grad()
    def sample(self,obs):
        a=self.policy.action(obs,self.generator)
        return dict(obs=obs,matrix=a['matrix'],trace=a['trace'],logps=a['logps'].clone(),
                    baselines=self.critic(obs,a['prefixes']).clone(),
                    scale=float(self.critic.output.sigma),version=self.policy_version)

    def policy_step(self,samples,targets,*,target_kind,gamma=.99,periods=None):
        if target_kind not in ('complete_return','bootstrapped'):raise ValueError('Identify target meaning')
        if not samples or len(samples)!=len(targets):raise ValueError('One target per physical decision')
        if periods is None:periods=[0]*len(samples)
        if len(periods)!=len(samples):raise ValueError('One physical period per sample')
        if any(s['scale']!=samples[0]['scale'] for s in samples):
            raise ValueError('Use one pre-sampling global scale per policy batch')
        losses=[]
        for sample,target,period in zip(samples,targets,periods):
            if sample['version']!=self.policy_version:raise ValueError('Off-policy sample needs a different estimator')
            if not math.isfinite(float(target)) or period<0:raise ValueError('Invalid target/period')
            a=self.policy.action(sample['obs'],trace=sample['trace'])
            torch.testing.assert_close(a['logps'].detach(),sample['logps'],rtol=1e-5,atol=1e-5)
            advantage=(float(target)-sample['baselines'])/sample['scale']
            # Sum internal choices, average physical samples. No token discount.
            losses.append(-gamma**period*(a['logps']*advantage.detach()).sum())
        self.policy_optimizer.zero_grad(set_to_none=True)
        loss=torch.stack(losses).mean();loss.backward()
        norm=torch.nn.utils.clip_grad_norm_(self.policy.parameters(),.5,error_if_nonfinite=True)
        self.policy_optimizer.step();self.policy_version+=1
        return dict(loss=float(loss.detach()),unclipped_gradient_norm=float(norm),
                    physical_samples=len(samples),target_kind=target_kind,policy_version=self.policy_version)

    def value_step(self,samples,targets,epochs=16):
        if not samples or len(samples)!=len(targets):raise ValueError('One target per physical sample')
        self.critic.output.rescale(targets,self.value_optimizer)
        histories=[]
        # Baselines saved before these fits remain immutable for actor estimation.
        for _ in range(epochs):
            losses=[]
            for sample,target in zip(samples,targets):
                with torch.no_grad():a=self.policy.action(sample['obs'],trace=sample['trace'])
                value=self.critic(sample['obs'],a['prefixes'])
                losses.append(((value-float(target))/self.critic.output.sigma).square().mean())
            loss=torch.stack(losses).mean()
            self.value_optimizer.zero_grad(set_to_none=True);loss.backward()
            torch.nn.utils.clip_grad_norm_(self.critic.parameters(),10.,error_if_nonfinite=True)
            self.value_optimizer.step();histories.append(float(loss.detach()))
        return dict(normalized_mse=histories,mu=float(self.critic.output.mu),sigma=float(self.critic.output.sigma))

    def state_dict(self):
        return dict(policy=self.policy.state_dict(),critic=self.critic.state_dict(),
                    policy_optimizer=self.policy_optimizer.state_dict(),value_optimizer=self.value_optimizer.state_dict(),
                    generator=self.generator.get_state(),policy_version=self.policy_version)

    def load_state_dict(self,state):
        self.policy.load_state_dict(state['policy']);self.critic.load_state_dict(state['critic'])
        self.policy_optimizer.load_state_dict(state['policy_optimizer']);self.value_optimizer.load_state_dict(state['value_optimizer'])
        self.generator.set_state(state['generator']);self.policy_version=state['policy_version']


class GlobalScoreLearner:
    """Score-gradient on the actual Gaussian latent, with a frozen state baseline.

    An action-conditioned Q must not be subtracted as an uncorrected baseline.
    This mechanism entry does not supply physical returns or run training.
    """
    def __init__(self,seed):
        from agents.deployment.policy import GlobalPlacementPolicy
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(seed);self.policy=GlobalPlacementPolicy()
        self.optimizer=torch.optim.Adam(self.policy.parameters(),lr=3e-4)
        self.generator=torch.Generator().manual_seed(seed+127);self.version=0

    @torch.no_grad()
    def sample(self,obs,baseline=0.):
        if not math.isfinite(baseline):raise ValueError('Finite pre-action state baseline required')
        result=self.policy.action(obs,self.generator)
        return dict(**result,obs=obs,baseline=float(baseline),version=self.version)

    def update(self,samples,returns):
        if not samples or len(samples)!=len(returns):raise ValueError('One complete return per sample')
        losses=[]
        for sample,target in zip(samples,returns):
            if sample['version']!=self.version:raise ValueError('Off-policy latent sample')
            if not math.isfinite(target):raise ValueError('Complete finite returns required')
            logp=self.policy.distribution(sample['obs']).log_prob(sample['latent']).sum()
            torch.testing.assert_close(logp.detach(),sample['logp'],rtol=1e-5,atol=1e-5)
            losses.append(-logp*(target-sample['baseline']))
        self.optimizer.zero_grad(set_to_none=True);loss=torch.stack(losses).mean();loss.backward()
        norm=torch.nn.utils.clip_grad_norm_(self.policy.parameters(),.5,error_if_nonfinite=True)
        self.optimizer.step();self.version+=1
        return dict(loss=float(loss.detach()),gradient_norm=float(norm),version=self.version)

    def update_pair(self,samples,returns):
        """Independent same-state draws: each OTHER return is a valid baseline.

        A shared external future is allowed. This is not subtraction of the
        same action's fitted Q and is not a general off-policy pair estimator.
        """
        if len(samples)!=2 or len(returns)!=2 or samples[0]['obs'] is not samples[1]['obs']:
            raise ValueError('Two independent samples from the same state required')
        if torch.equal(samples[0]['latent'],samples[1]['latent']):
            raise ValueError('Distinct independently sampled utilities required')
        paired=[dict(s,baseline=float(returns[1-i])) for i,s in enumerate(samples)]
        result=self.update(paired,returns)
        return dict(result,baseline_kind='independent leave-one-out',physical_samples=2)
