"""Opt-in D/T updates from exact P4 arrival-owned 7200-second rewards.

Only an *executed* redeployment is eligible for D policy-gradient credit.
T's next observation is taken from the next actual continuous physical boundary;
the 168-period learning horizon never resets a physical queue. Old P4 rewards
remain unmodified. This code is experimental, not a convergence certificate.
"""
from __future__ import annotations
from collections import deque
from dataclasses import dataclass
import math

import numpy as np
import torch
from torch.nn import functional as F


@dataclass(frozen=True)
class TimingExperience:
    period: int
    observation: tuple
    action: int
    reward_raw: float
    next_observation: tuple
    terminal: bool


@dataclass(frozen=True)
class DeploymentExperience:
    period: int
    features: torch.Tensor
    latent: torch.Tensor
    behavior_log_probability: float
    proposal_identity: str


class OnlineDTCredit:
    """Coordinate online D and T without external physical branches/restarts.

    The module does not modify S and does not manufacture a reward for a KEEP
    proposal. For T, a period is eligible after both exact reward release and
    the factual next decision observation exist (or true 168-step terminal).
    For D, REINFORCE uses the actual discounted returns of its 8-step block.
    """
    def __init__(self, learners, *, seed: int, sigma: float | None = None,
                 gamma: float = .99, t_warmup_periods: int = 32,
                 t_update_interval: int = 8, d_update_interval: int = 8,
                 t_batch: int = 32, t_replay_capacity: int = 2048,
                 max_importance_log_ratio: float = 12.,
                 t_epsilon_start: float = .20, t_epsilon_end: float = .05,
                 t_epsilon_decay_periods: int = 5040):
        if getattr(learners.cfg, 'd_actor', None) != 'direct-matrix':
            raise ValueError('Online D requires original direct-matrix actor')
        d = learners.d
        if not (hasattr(d, 'features') and hasattr(d, 'mean_from_features')
                and hasattr(learners, 'dopt')):
            raise ValueError('D actor and optimizer required')
        t = learners.t
        if not all(hasattr(t, name) for name in ('online','target','optimizer')):
            raise ValueError('T online, target and optimizer required')
        self.L = learners
        self.sigma = float(getattr(learners.cfg,'sigma',.4) if sigma is None else sigma)
        if not math.isfinite(self.sigma) or self.sigma <= 0:
            raise ValueError('Positive Gaussian D exploration variance required')
        if not (0 < gamma <= 1 and t_warmup_periods >= 0
                and t_update_interval > 0 and d_update_interval > 0
                and t_batch > 0 and t_replay_capacity >= t_batch):
            raise ValueError('Invalid gradient update cadence')
        self.gamma, self.t_warmup = float(gamma), int(t_warmup_periods)
        self.t_interval,self.d_interval = int(t_update_interval),int(d_update_interval)
        self.t_batch = int(t_batch)
        self.t_replay = deque(maxlen=int(t_replay_capacity))
        self.max_importance_log_ratio = float(max_importance_log_ratio)
        if not (0. <= t_epsilon_end <= t_epsilon_start <= 1.
                and t_epsilon_decay_periods > 0):
            raise ValueError('Invalid T exploration probabilities')
        self.t_epsilon_start=float(t_epsilon_start)
        self.t_epsilon_end=float(t_epsilon_end)
        self.t_epsilon_decay_periods=int(t_epsilon_decay_periods)
        self.np_rng = np.random.default_rng(seed)
        self.torch_rng = torch.Generator(device='cpu').manual_seed(int(seed))
        self.d_proposals = {}
        self.executions = {}
        self.rewards = {}
        self.successors = {}
        self.t_admitted = set()
        self.d_last_closed_block = -1
        self.d_baseline = None
        self.t_gradients = 0
        self.d_gradients = 0
        self.d_skipped_stale = 0
        self.last_physical_period = -1
        self._next_decision = 1  # period zero is an actual bootstrap, not T's choice
        self.last_metrics = []

    def t_exploration(self,period):
        # Ordinary epsilon-greedy exploration; NOT a mandatory redeployment.
        progress=min(1., max(0.,float(period))/self.t_epsilon_decay_periods)
        return self.t_epsilon_start+(self.t_epsilon_end-self.t_epsilon_start)*progress

    @torch.no_grad()
    def propose(self, env, period, *, decoder=None, decode_key=None):
        """Sample a complete 28x32 latent matrix without using future demand.

        The decoder maintains real placement coverage and RAM/SSD feasibility.
        A sampled latent is stored independently of whether T later executes it.
        """
        p = int(period)
        if p <= 0 or p in self.d_proposals or p in self.executions:
            raise ValueError('Expected one new nonbootstrap D proposal')
        d = self.L.d
        features = d.features(env).detach().cpu().to(torch.float32)
        mean = d.mean_from_features(features).detach().cpu().flatten()
        if mean.numel() != env.K*env.N or not torch.isfinite(mean).all():
            raise ValueError('D must output finite complete placement scores')
        latent = mean + self.sigma * torch.randn(mean.shape,generator=self.torch_rng)
        if decoder is None:
            from edge_joint.adaptive_training import decode_placement
            matrix = decode_placement(self.L.cfg,env,latent.numpy(),int(decode_key or p)).matrix
        else:
            matrix = decoder(env,latent.numpy())
        matrix = np.asarray(matrix,dtype=bool)
        if (matrix.shape != (env.K,env.N) or not matrix.any(axis=1).all()
                or np.any(matrix.T @ env.spec > env.capacity+1e-8)):
            raise ValueError('D sampled an illegal physical matrix')
        from hashlib import sha256
        identity = sha256(matrix.tobytes()).hexdigest()
        behavior = torch.distributions.Normal(mean,self.sigma).log_prob(latent).sum()
        self.d_proposals[p] = DeploymentExperience(p,features,latent,
                         float(behavior),identity)
        return matrix

    def observe_decision(self, period, action, observation, proposal_identity, old_layout_identity):
        p=int(period)
        if p != self._next_decision or action not in ('KEEP','REDEPLOY'):
            raise ValueError('Missing/out-of-order/invalid factual T decision')
        x = np.asarray(observation,dtype=np.float32)
        if x.shape != (74,) or not np.isfinite(x).all():
            raise ValueError('T requires actual finite 74-dimensional observation')
        proposal = self.d_proposals.pop(p,None)
        if proposal is not None and proposal.proposal_identity!=proposal_identity:
            raise RuntimeError('D latent does not decode to executed proposal identity')
        if action == 'REDEPLOY' and proposal_identity!=old_layout_identity:
            if proposal is None:
                raise RuntimeError('Executed new D action lacks its sampled latent')
            self.d_proposals[p]=proposal  # only executed, physically different D action
        self.executions[p]=(tuple(map(float,x)),int(action=='REDEPLOY'))
        if hasattr(self.L.t, 'decisions'):
            self.L.t.decisions += 1
        # A true 168-period learner horizon is NOT a reset of the running sim.
        preceding=p-1
        if preceding in self.executions and preceding%168 != 167:
            self.successors[preceding]=tuple(map(float,x))
        self._next_decision+=1

    def settle(self, credits):
        """Accept only real P4 rewards; no policy update before reward release."""
        pending=[]
        for row in credits:
            p=int(row['period'])
            if p in self.rewards or p in pending:
                raise RuntimeError('Duplicate P4 physical cohort credit')
            if row.get('score_type') not in ('FULL_PHYSICAL_ARRIVAL_PERIOD',
                                               'FULL_PHYSICAL_STREAMED_ARRIVAL_PERIOD'):
                raise ValueError('Reject synthetic or partial P4 credit')
            reward=float(row['reward_raw'])
            if not math.isfinite(reward):
                raise ValueError('Nonfinite P4 physical reward')
            if p == 0 and row['action'] != 'BOOTSTRAP':
                raise RuntimeError('Initial physical score must belong to BOOTSTRAP')
            if p and p not in self.executions:
                raise RuntimeError('Physical reward lacks a registered T action')
            if p and (row['action']=='REDEPLOY') != bool(self.executions[p][1]):
                raise RuntimeError('Executed action and physically settled action disagree')
            if p in self.d_proposals and p and row['action']!='REDEPLOY':
                raise RuntimeError('D assigned positive execution credit to a KEEP proposal')
            pending.append(p)
        # Commit only after validation of the entire physical batch.
        for row in credits:
            self.rewards[int(row['period'])]=float(row['reward_raw'])
        return [int(row['period']) for row in credits]

    def _admit_t_transitions(self, last_period):
        fresh=[]
        for p in sorted(self.executions):
            if p in self.t_admitted or p > last_period or p not in self.rewards:
                continue
            terminal = p % 168 == 167
            if not terminal and p not in self.successors:
                continue
            obs, action = self.executions[p]
            next_obs = tuple([0.]*74) if terminal else self.successors.pop(p)
            exp=TimingExperience(p,obs,action,self.rewards[p],next_obs,terminal)
            self.t_replay.append(exp)
            self.t_admitted.add(p)
            fresh.append(p)
        return fresh

    def _update_t(self):
        if torch.is_inference_mode_enabled():
            raise RuntimeError('Cannot perform T gradient updates inside inference_mode')
        t=self.L.t
        if len(self.t_replay)<self.t_batch:
            return None
        indices=self.np_rng.integers(len(self.t_replay),size=self.t_batch)
        batch=[self.t_replay[int(i)] for i in indices]
        x=torch.as_tensor(np.array([e.observation for e in batch]),dtype=torch.float32)
        nx=torch.as_tensor(np.array([e.next_observation for e in batch]),dtype=torch.float32)
        a=torch.as_tensor([e.action for e in batch],dtype=torch.long)
        rew=torch.as_tensor([e.reward_raw for e in batch],dtype=torch.float32)
        done=torch.as_tensor([e.terminal for e in batch],dtype=torch.bool)
        with torch.no_grad():
            online_next=t.online(nx)
            best=online_next.argmax(dim=1)
            target_next=t.target(nx).gather(1,best[:,None]).squeeze(1)
            target=rew + self.gamma*(~done).to(rew.dtype)*target_next
        q=t.online(x).gather(1,a[:,None]).squeeze(1)
        loss=F.smooth_l1_loss(q,target)
        if not torch.isfinite(loss):
            raise FloatingPointError('T training loss nonfinite')
        t.optimizer.zero_grad()
        loss.backward()
        grad=torch.nn.utils.clip_grad_norm_(t.online.parameters(),5.,error_if_nonfinite=True)
        t.optimizer.step()
        self.t_gradients+=1
        if hasattr(t,'updates'):
            t.updates+=1
        if self.t_gradients%64==0:
            t.target.load_state_dict(t.online.state_dict())
        return dict(T_updates=self.t_gradients,loss=float(loss.detach()),
                    grad_norm=float(grad),raw_reward_mean=float(rew.mean()),
                    batch_true_terminal=int(done.sum()))

    def _update_d_block(self, block, end_period):
        if torch.is_inference_mode_enabled():
            raise RuntimeError('Cannot perform D gradient updates inside inference_mode')
        begin=1+block*self.d_interval
        end=begin+self.d_interval
        if end-1>end_period or any(p not in self.rewards for p in range(begin,end)):
            return None
        actor=self.L.d
        losses=[]
        discarded=[]
        returns=[]
        for p in range(begin,end):
            sample=self.d_proposals.pop(p,None)
            if sample is None:
                continue
            # The true realized return includes physical holding and switching
            # costs and all intervening S/T choices. No counterfactual is invented.
            value=sum(self.gamma**(j-p)*self.rewards[j] for j in range(p,end))
            returns.append(value)
            mean=actor.mean_from_features(sample.features).flatten()
            logp=torch.distributions.Normal(mean,self.sigma).log_prob(sample.latent).sum()
            ratio=float((logp.detach()-sample.behavior_log_probability))
            if not math.isfinite(ratio) or abs(ratio)>self.max_importance_log_ratio:
                self.d_skipped_stale+=1
                discarded.append(p)
                continue
            importance=math.exp(ratio)
            # A previously established baseline is independent of the sampled
            # action. NoReward formula is changed and no negative spike removed.
            reference = self.d_baseline if self.d_baseline is not None else 0.0
            adv = value-reference
            losses.append(-importance*(adv)*(logp/mean.numel()))
        log=None
        if losses:
            loss=torch.stack(losses).mean()
            if not torch.isfinite(loss):
                raise FloatingPointError('D policy-gradient loss nonfinite')
            self.L.dopt.zero_grad()
            loss.backward()
            grad=torch.nn.utils.clip_grad_norm_(actor.parameters(),5.,error_if_nonfinite=True)
            self.L.dopt.step()
            self.d_gradients+=1
            log=dict(D_updates=self.d_gradients,physical_block=[begin,end-1],
                     used_executed_candidates=len(losses),stale_skipped=discarded,
                     gradient_norm=float(grad),loss=float(loss.detach()))
        if returns:
            value=float(np.mean(returns))
            self.d_baseline=value if self.d_baseline is None else .95*self.d_baseline+.05*value
        self.d_last_closed_block=block
        return log or dict(D_updates=self.d_gradients,physical_block=[begin,end-1],
                           used_executed_candidates=0,stale_skipped=discarded,
                           reason='No physically executed D candidate with valid credit')

    def finish_period(self, period):
        p=int(period)
        if p!=self.last_physical_period+1:
            raise RuntimeError('Physical macro periods must be strictly consecutive')
        self.last_physical_period=p
        fresh=self._admit_t_transitions(p)
        report=dict(physical_period=p,real_t_transitions=fresh,
                    current_t_replay=len(self.t_replay),T_update=None,D_updates=[])
        if p>=self.t_warmup and (p+1)%self.t_interval==0:
            report['T_update']=self._update_t()
        block=self.d_last_closed_block+1
        while p>=1+(block+1)*self.d_interval-1:
            outcome=self._update_d_block(block,p)
            if outcome is None:
                break
            report['D_updates'].append(outcome)
            block+=1
        # All published values below are true exact physical rewards; no
        # selection, smoothing or reconstruction of unseen periods.
        self.last_metrics.append(report)
        if len(self.last_metrics)>64:
            self.last_metrics.pop(0)
        # Bound old T/D bookkeeping while leaving P4's source-of-truth ledger
        # and the fixed-size native replay untouched. Never evict an unsettled
        # or untrained D period. The P4 provenance layer rejects duplicates.
        d_closed_through=(self.d_last_closed_block+1)*self.d_interval
        cutoff=min(max(0,p-512),d_closed_through)
        for q in list(self.executions):
            if q < cutoff and q in self.t_admitted and q in self.rewards:
                self.executions.pop(q)
                self.t_admitted.discard(q)
                self.rewards.pop(q)
        # BOOTSTRAP has no D/T gradient and is kept only for source P4.
        if p >= 512:
            self.rewards.pop(0,None)
        return report