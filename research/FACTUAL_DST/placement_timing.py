"""Factual multi-step timing and accepted-layout holding-interval credit.

The physical cohort and its fees are identified by its original window index.
Settlement may arrive after the next action; weights never train on unsettled rows.
"""
from collections import deque
from copy import deepcopy
from dataclasses import dataclass
import math

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from edge_joint.joint_branches import _SampledDeployment
from edge_joint.joint_feedback import deployment_log_probability
from scripts import exp088_run as timing


@dataclass
class Proposal:
    base: torch.Tensor | None
    latent: torch.Tensor | None
    behavior_mean: torch.Tensor | None
    matrix: np.ndarray


class TimingQ(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = nn.Sequential(nn.Linear(74, 48), nn.ReLU(), nn.Linear(48, 32), nn.ReLU())
        self.value = nn.Linear(32, 1)
        self.advantages = nn.Linear(32, 2)
        # The common, state-independent action tie initially selects KEEP.
        nn.init.zeros_(self.advantages.weight)
        nn.init.zeros_(self.advantages.bias)

    def forward(self, obs):
        hidden = self.encoder(obs)
        adv = self.advantages(hidden)
        return self.value(hidden) + adv - adv.mean(dim=-1, keepdim=True)


class FactualDT:
    """Record true option lifetimes and train from chronological, settled windows."""
    def __init__(self, learner, seed, gamma=1.0):
        if not 0 < gamma <= 1:
            raise ValueError("Invalid macro-window discount")
        self.learner = learner
        self.gamma = gamma
        self.rng = np.random.default_rng(np.random.SeedSequence([seed, 351]))
        self.timing_rng = np.random.default_rng(np.random.SeedSequence([seed, 352]))
        self.replay_rng = np.random.default_rng(np.random.SeedSequence([seed, 353]))
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(int(seed) + 354)
            self.online = TimingQ()
            self.d_value = nn.Sequential(nn.Linear(79, 32), nn.ReLU(), nn.Linear(32, 1))
        self.target = deepcopy(self.online).requires_grad_(False)
        self.d_value_target = deepcopy(self.d_value).requires_grad_(False)
        self.t_opt = torch.optim.Adam(self.online.parameters(), lr=3e-4)
        self.v_opt = torch.optim.Adam(self.d_value.parameters(), lr=3e-4)
        self.replay = deque(maxlen=2048)
        self.t_updates = self.d_updates = self.t_decisions = 0
        self.admitted_t = self.admitted_d = self.credited_windows = 0
        self.per_window_reference = None
        self.start_episode()

    def start_episode(self, horizon=168):
        if getattr(self, "periods", {}) and not self.finished:
            raise ValueError("Complete and settle the current trajectory before starting another")
        self.horizon = horizon
        self.periods = {}
        self.options = deque()
        self.last_active = None
        self.option = None
        self.next_t = 1
        self.finished = False

    @torch.no_grad()
    def prepare(self, env, sim, ctx, period, case, model, explore=True):
        if not explore or (period - 1) % 8 != 6:
            prepared = timing.observation(env, sim, ctx, period, case, model)
            base = self.learner.d.features(env).detach().cpu() if explore else None
            return prepared, Proposal(base, None, None, prepared["candidate"].copy())
        sample = _SampledDeployment(self.learner.d, self.learner.cfg.sigma, self.rng)
        cfg, _, scheduler, gate = model
        prepared = timing.observation(env, sim, ctx, period, case, (cfg, sample, scheduler, gate))
        base = sample.features.detach().cpu()
        mean = self.learner.d.mean_from_features(base).detach().cpu()
        proposal = Proposal(base, sample.latent.detach().cpu(), mean, prepared["candidate"].copy())
        return prepared, proposal

    @torch.no_grad()
    def act(self, obs, explore=True):
        q = self.online(torch.as_tensor(obs, dtype=torch.float32))
        if not explore:
            return int(q.argmax())
        epsilon = .20 - .15 * min(1., self.t_decisions / 1002.)
        self.t_decisions += 1
        if self.timing_rng.random() < epsilon:
            return int(self.timing_rng.integers(2))
        return int(q.argmax())

    def _d_obs(self, base, period):
        by_cell = base.reshape(-1, base.shape[-1])
        remaining = base.new_tensor([(self.horizon - period + 1) / self.horizon])
        return torch.cat((by_cell.mean(0), by_cell.std(0, unbiased=False), remaining))

    @torch.no_grad()
    def record(self, period, obs, action, proposal, active_matrix, *, forced=False, credit_d=True):
        if period != len(self.periods) + 1 or not 1 <= period <= self.horizon or action not in (0, 1):
            raise ValueError("Out-of-order or invalid factual action")
        active = np.asarray(active_matrix, dtype=bool)
        if self.last_active is None and action != 1:
            raise ValueError("The first window requires installation")
        expected = proposal.matrix if action else self.last_active
        if not np.array_equal(expected, active):
            raise AssertionError("Executed placement differs from the physical action")
        x = None if obs is None else torch.as_tensor(obs, dtype=torch.float32).clone()
        if period > 1 and (x is None or x.shape != (74,)):
            raise ValueError("Timing observation must contain 74 native features")
        greedy = None if x is None else int(self.online(x).argmax())
        self.periods[period] = dict(obs=x, action=int(action), greedy=greedy, forced=bool(forced or period == 1))
        changed = self.last_active is None or not np.array_equal(self.last_active, active)
        if changed:
            if not action:
                raise AssertionError("A rejected proposal changed the active matrix")
            if proposal.base is None and self.option is not None:
                raise ValueError("D training needs a sampled proposal and its collection features")
            opening = None if proposal.base is None else self._d_obs(proposal.base, period)
            if self.option is not None:
                self.option.update(last=period - 1, successor=opening)
                self.options.append(self.option)
            self.option = (dict(first=period, proposal=proposal, observation=opening)
                           if credit_d and proposal.latent is not None else None)
        self.last_active = active.copy()

    def settle(self, period, raw_reward, next_obs, terminal=False):
        if period not in self.periods or not math.isfinite(float(raw_reward)):
            raise ValueError("Missing factual decision or invalid physical reward")
        item = self.periods[period]
        if "reward" in item:
            raise ValueError("Cannot settle a physical window twice")
        if bool(terminal) != (period == self.horizon):
            raise ValueError("Only the last physical window can be terminal")
        if terminal:
            nx = None
        else:
            nx = torch.as_tensor(next_obs, dtype=torch.float32).clone()
            if nx.shape != (74,):
                raise ValueError("Missing actual nonterminal successor")
        item.update(reward=float(raw_reward), next_obs=nx, terminal=bool(terminal))
        if terminal:
            if self.option is not None:
                self.option.update(last=period, successor=None)
                self.options.append(self.option)
                self.option = None
            self.finished = True

    def _timing_transition(self, start):
        first = self.periods[start]
        total = 0.
        for count in range(8):
            period = start + count
            row = self.periods.get(period)
            # Watkins truncation before an exploratory deviation; the preceding
            # observed successor is bootstrapped with double Q at that state.
            if count and row is not None and (row['forced'] or row['action'] != row['greedy']):
                break
            if row is None or 'reward' not in row:
                return None
            total += (self.gamma ** count) * row['reward']
            last = row
            n = count + 1
            if row['terminal']:
                break
        return (first['obs'], first['action'], total,
                last['next_obs'], n, self.horizon - start + 1)

    def _reference(self, periods):
        if self.gamma == 1:
            return self.per_window_reference * periods
        return self.per_window_reference * (1. - self.gamma ** periods) / (1. - self.gamma)

    def _admit_timing(self):
        new = []
        while self.next_t in self.periods:
            index = self.next_t
            row = self.periods[index]
            if not row['forced']:
                sample = self._timing_transition(index)
                if sample is None:
                    break
                self.replay.append(sample)
                new.append(sample)
            self.next_t += 1
        self.admitted_t += len(new)
        return new

    def _timing_update(self, fresh):
        if not fresh:
            return {}
        states = torch.stack([s[0] for s in fresh])
        with torch.no_grad():
            before = self.online(states)
        for step in range(min(16, 2 * len(fresh))):
            if step == 0:
                batch = fresh
            else:
                indices = self.replay_rng.choice(len(self.replay), size=min(64, len(self.replay)), replace=False)
                batch = [self.replay[int(i)] for i in indices]
            obs = torch.stack([s[0] for s in batch])
            actions = torch.tensor([s[1] for s in batch])
            horizon = torch.tensor([s[5] for s in batch], dtype=torch.float32)
            rewards = torch.tensor([s[2] for s in batch], dtype=torch.float32)
            span = torch.tensor([s[4] for s in batch], dtype=torch.float32)
            # Subtract a common known horizon-dependent value from both Q outputs.
            # Adding it back gives precisely the original multi-step raw return.
            target = rewards - self._reference(horizon)
            indices = [i for i, s in enumerate(batch) if s[3] is not None]
            with torch.no_grad():
                if indices:
                    nx = torch.stack([batch[i][3] for i in indices])
                    best = self.online(nx).argmax(1, keepdim=True)
                    continuation = self.target(nx).gather(1, best).flatten()
                    reference = self._reference(horizon[indices] - span[indices])
                    target[indices] += (self.gamma ** span[indices]) * (reference + continuation)
            values = self.online(obs).gather(1, actions[:, None]).flatten()
            loss = F.smooth_l1_loss(values, target)
            self.t_opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(self.online.parameters(), 5., error_if_nonfinite=True)
            self.t_opt.step()
            self.t_updates += 1
            if self.t_updates % 64 == 0:
                self.target.load_state_dict(self.online.state_dict())
        with torch.no_grad():
            after = self.online(states)
            gap_change = (after[:, 1] - after[:, 0]) - (before[:, 1] - before[:, 0])
        return dict(t_gap_rms=float(gap_change.square().mean().sqrt()),
                    t_choices_changed=int((before.argmax(1) != after.argmax(1)).sum()),
                    t_mean_steps=float(np.mean([s[4] for s in fresh])))

    def _placement_update(self):
        ready = []
        while self.options:
            opt = self.options[0]
            if any('reward' not in self.periods[i] for i in range(opt['first'], opt['last'] + 1)):
                break
            ready.append(self.options.popleft())
        if not ready:
            return dict(d_new=0, d_windows=0)
        actor_losses, value_losses, spans, weights, advances = [], [], [], [], []
        for opt in ready:
            first, last = opt['first'], opt['last']
            n = last - first + 1
            spans.append(n)
            reward = sum(self.gamma ** k * self.periods[first+k]['reward'] for k in range(n))
            raw_target = reward
            if opt['successor'] is not None:
                with torch.no_grad():
                    value = self.d_value_target(opt['successor']).item() + self._reference(self.horizon - last)
                raw_target += self.gamma ** n * value
            current = self.d_value(opt['observation']).squeeze()
            target = current.new_tensor(raw_target - self._reference(self.horizon - first + 1))
            advantage = (target - current).detach()
            value_losses.append(F.smooth_l1_loss(current, target))
            p = opt['proposal']
            mean = self.learner.d.mean_from_features(p.base).reshape(1, -1)
            latent = p.latent.reshape_as(mean)
            sigma = self.learner.cfg.sigma
            now = deployment_log_probability(mean, latent, sigma)
            old = deployment_log_probability(p.behavior_mean.reshape_as(mean), latent, sigma)
            # Truncated importance sampling accounts for D/S updates during a hold.
            weight = torch.exp((now.detach() - old).clamp(max=0.))
            actor_losses.append(-(weight * advantage * now).mean())
            weights.append(weight.item())
            advances.append(advantage.item())
        self.learner.dopt.zero_grad(set_to_none=True)
        torch.stack(actor_losses).mean().backward()
        norm = nn.utils.clip_grad_norm_(self.learner.d.parameters(), 5., error_if_nonfinite=True)
        self.learner.dopt.step()
        self.learner.d_updates += 1
        self.v_opt.zero_grad(set_to_none=True)
        torch.stack(value_losses).mean().backward()
        nn.utils.clip_grad_norm_(self.d_value.parameters(), 5., error_if_nonfinite=True)
        self.v_opt.step()
        self.d_updates += 1
        self.d_value_target.load_state_dict(self.d_value.state_dict())
        self.admitted_d += len(ready)
        self.credited_windows += sum(spans)
        return dict(d_new=len(ready), d_windows=sum(spans), d_spans=spans,
                    d_grad_norm=float(norm), d_mean_weight=float(np.mean(weights)),
                    d_mean_advantage=float(np.mean(advances)))

    def update(self):
        settled = [r['reward'] for r in self.periods.values() if 'reward' in r]
        if not settled:
            return dict(t_new=0, d_new=0, d_windows=0)
        if self.per_window_reference is None:
            self.per_window_reference = float(np.mean(settled))
        fresh = self._admit_timing()
        return dict(t_new=len(fresh), t_updates=self.t_updates + min(16, 2*len(fresh)),
                    **self._timing_update(fresh), **self._placement_update())

    def state_dict(self):
        return dict(version=1, gamma=self.gamma, online=self.online.state_dict(), target=self.target.state_dict(),
                    t_opt=self.t_opt.state_dict(), d_value=self.d_value.state_dict(),
                    d_value_target=self.d_value_target.state_dict(), v_opt=self.v_opt.state_dict(),
                    t_updates=self.t_updates, d_updates=self.d_updates, t_decisions=self.t_decisions,
                    admitted_t=self.admitted_t, admitted_d=self.admitted_d, credited_windows=self.credited_windows,
                    reference=self.per_window_reference, rng=self.rng.bit_generator.state,
                    timing_rng=self.timing_rng.bit_generator.state, replay_rng=self.replay_rng.bit_generator.state,
                    replay=list(self.replay), horizon=self.horizon, periods=self.periods, options=list(self.options),
                    option=self.option, last_active=self.last_active, next_t=self.next_t, finished=self.finished)

    def load_state_dict(self, state):
        if state['version'] != 1 or state['gamma'] != self.gamma:
            raise ValueError("Factual timing configuration differs from the checkpoint")
        for key in ('online','target','t_opt','d_value','d_value_target','v_opt'):
            getattr(self, key).load_state_dict(state[key])
        for key in ('t_updates','d_updates','t_decisions','admitted_t','admitted_d','credited_windows',
                    'horizon','periods','option','last_active','next_t','finished'):
            setattr(self, key, deepcopy(state[key]))
        self.per_window_reference = state['reference']
        self.replay = deque(state['replay'], maxlen=2048)
        self.options = deque(state['options'])
        for key in ('rng','timing_rng','replay_rng'):
            getattr(self, key).bit_generator.state = state[key]
