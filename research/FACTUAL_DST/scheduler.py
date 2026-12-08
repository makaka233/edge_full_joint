"""Learn a masked dueling Double DQN from the global order of real dispatches."""
from bisect import bisect_left
from collections import deque
from contextlib import contextmanager
from copy import deepcopy
import math

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from edge_d.world import stable_seed
from research.S_LEARNED.fit import group_loss, pack
from research.S_LEARNED.joint import BATCH, OutcomeScheduler
from research.S_LEARNED.ranker import FEATURE_NAMES, LearnedRanker


REPLAY_SIZE = 8192
TARGET_INTERVAL = 64
PROTOCOL = 'factual_dispatch_ddqn_v1'


class DuelingDispatch(LearnedRanker):
    """The warmup cost sets the initial action order; the learned residual uses raw reward units."""

    def __init__(self, seed, cold_start):
        super().__init__(seed, cold_start=cold_start)
        dim = len(FEATURE_NAMES)
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(stable_seed('factual-dispatch', seed))
            self.advantage = nn.Sequential(nn.Linear(dim, 24), nn.Tanh(), nn.Linear(24, 1, bias=False))
            self.value = nn.Sequential(nn.Linear(dim, 24), nn.Tanh(), nn.Linear(24, 1))
            # Exact behavior equivalence at installation, including greedy ties.
            nn.init.zeros_(self.advantage[-1].weight)
            nn.init.zeros_(self.value[-1].weight)
            nn.init.zeros_(self.value[-1].bias)
        self.register_buffer('cost_to_reward', torch.tensor(1.))

    def q(self, x, mask):
        state = torch.asinh(x)
        legal = mask.unsqueeze(-1)
        count = legal.sum(dim=1).clamp_min(1)
        pooled = (state * legal).sum(dim=1) / count
        base = self.forward(x).detach()
        advantages = -self.cost_to_reward * base + self.advantage(state).squeeze(-1)
        center = (advantages * mask).sum(dim=1, keepdim=True) / count
        return self.value(pooled) + advantages - center

    def freeze(self):
        super().freeze()
        self._gain_weights = tuple(t.detach().cpu().numpy().copy() for t in
                                   (self.advantage[0].weight.T, self.advantage[0].bias,
                                    self.advantage[-1].weight[0]))
        self._cost_scale = float(self.cost_to_reward)
        self._has_gain = bool(np.any(self._gain_weights[-1]))
        return self

    def costs(self, x):
        warm = super().costs(x)
        if not self._has_gain:
            return warm
        w, bias, out = self._gain_weights
        gain = np.tanh(np.arcsinh(x) @ w + bias) @ out
        return warm - gain / self._cost_scale


class EventLedger:
    """Buffer successive real dispatches until settlement makes their interval charges final.

    Each actual request pays its whole penalized latency once, at completion or
    its own scoring deadline. The opening pays the window's native fees once.
    An event transition receives the charges until the next global dispatch.
    Charges preceding the first ever decision are a common initial endowment.
    """

    def __init__(self, name):
        self.name = name
        self.period = self.settled = 0
        self.events = []
        self.total = self.emitted = self.initial = 0.

    def record(self, when, state, mask, action):
        if self.events and when < self.events[-1][0]:
            raise ValueError('Nonmonotonic real dispatch clock')
        self.events.append([when, state, mask, int(action), 0.])

    def settle(self, row, requests, env, replay):
        period = int(row['period'])
        if period != self.settled + 1 or period > self.period:
            raise ValueError('Out-of-order scheduling credit')
        deadline = row['end'] + env.tail
        if not math.isclose(float(row['score_deadline']), deadline) or len(requests) != row['requests']:
            raise ValueError('Fact cohort or deadline differs from the physical ledger')
        terminal = bool(row.get('terminated', False))
        if terminal != (period == 168):
            raise ValueError('The scheduling episode terminates only at physical period 168')
        delay_weight = env.cost['delay_weight']
        fee = float(row['holding_cost'] + row['switch_cost'])
        times = [e[0] for e in self.events]
        score = -fee

        def charge(when, value):
            # A completion can immediately trigger a new stage at the same time.
            # The earlier dispatch had already occurred when that cost was earned.
            i = bisect_left(times, when) - 1
            if i < 0:
                if self.emitted != 0.:
                    raise ValueError('Credit arrived after its dispatch was emitted')
                if not self.events:
                    self.initial += value
                    return
                i = 0
            self.events[i][4] += value

        charge(row['start'], -fee)
        for request in requests:
            if not row['start'] <= request.arrival.time < row['end']:
                raise ValueError('Cross-cohort scheduling fact')
            finished = request.finish is not None and request.finish <= deadline
            when = request.finish if finished else deadline
            end = when if finished else deadline + env.failure_penalty
            reward = -delay_weight * (end - request.arrival.time) / len(requests)
            charge(when, reward)
            score += reward
        if not math.isclose(score, row['reward_raw'], rel_tol=1e-9, abs_tol=1e-8):
            raise ValueError(f'Reconstructed {score}, physical window {row["reward_raw"]}')
        self.total += score
        self.settled = period
        if self.events and self.initial:
            self.events[0][4] += self.initial
            self.initial = 0.

        # A future cohort can earn credit from the next window opening onward.
        # Keep its predecessor even when there is a gap with no dispatches.
        flush = len(times) if terminal else max(0, bisect_left(times, row['end']) - 1)
        for i in range(flush):
            _, x, mask, action, reward = self.events[i]
            done = terminal and i == len(times) - 1
            nx, nm = (x, mask) if done else self.events[i + 1][1:3]
            replay.append((x, mask, action, reward, nx, nm, done))
            self.emitted += reward
        del self.events[:flush]
        pending = sum(e[4] for e in self.events) + self.initial
        if not math.isclose(self.emitted + pending, self.total, rel_tol=1e-9, abs_tol=1e-7):
            raise ValueError('Event accounting lost or duplicated native reward')
        return dict(period=period, raw=float(row['reward_raw']), event_reward=score,
                    event_transitions=flush, emitted_reward=self.emitted, open_reward=pending,
                    cumulative_raw=self.total, terminal=terminal)


class FactualScheduler(OutcomeScheduler):
    def __init__(self, base):
        # The original optimizer accumulators, replay and intervention RNG carry
        # through the identical cold-start prefix.
        self.__dict__.update(base.__dict__)
        self.observe_dispatch = self.observe_cold_dispatch
        self.online = DuelingDispatch(base.seed, base.cold_start)
        self.online.load_state_dict(base.online.state_dict(), strict=False)
        self.online.cold_sampling = base.online.cold_sampling
        self.online.cold_temperature = base.online.cold_temperature
        self.online.freeze()
        self.target = deepcopy(self.online).requires_grad_(False)
        base_params = [*self.online.linear.parameters(), *self.online.encoder.parameters(), *self.online.output.parameters()]
        self.optimizer = torch.optim.AdamW(base_params, lr=.003, weight_decay=.0005)
        self.optimizer.load_state_dict(base.optimizer.state_dict())
        self.td_parameters = [*self.online.advantage.parameters(), *self.online.value.parameters()]
        self.td_optimizer = torch.optim.Adam(self.td_parameters, lr=3e-4)
        self.td_rng = np.random.default_rng(stable_seed('factual-dispatch-replay', self.seed))
        self.td_replay = deque(maxlen=REPLAY_SIZE)
        self.td_steps = self.aux_steps = self.settled_windows = self.fact_events = 0
        self.calibrated = False
        self.stream = self.capture_period = self.dispatch_time = None

    @contextmanager
    def capture(self, case_id, period):
        if self.capture_period is not None:
            raise ValueError('Nested factual execution')
        if self.stream is None:
            if period != 1:
                raise ValueError('Start scheduling credit at the real initial window')
            self.stream = EventLedger(case_id)
        if self.stream.name != case_id or period != self.stream.period + 1:
            raise ValueError('Nonconsecutive factual window')
        self.stream.period = self.capture_period = period
        try:
            yield
        finally:
            self.capture_period = self.dispatch_time = None

    def observe_cold_dispatch(self, sim, request, observation, mask):
        state = super().observe_cold_dispatch(sim, request, observation, mask)
        if self.capture_period is not None:
            self.dispatch_time = sim.now
        return state

    def scheduler(self, rng, epsilon=0.):
        native = super().scheduler(rng, epsilon)
        def select(obs, mask):
            action = native(obs, mask)
            if self.capture_period is not None:
                if self.dispatch_time is None:
                    raise ValueError('Missing observation for factual action')
                x = np.ascontiguousarray(obs[:, 24:24 + len(FEATURE_NAMES)], dtype=np.float32)
                self.stream.record(self.dispatch_time, x, mask.copy(), action)
                self.dispatch_time = None
            return action
        return select

    def settle(self, case_id, row, requests, env):
        if self.stream is None or self.stream.name != case_id or self.capture_period is not None:
            raise ValueError('Factual settlement references the wrong stream')
        if not self.calibrated and requests:
            # Short supervised targets are 10 times aggregate seconds. Resolve
            # their initial Q units using one observed cohort's raw delay price.
            factor = env.cost['delay_weight'] / (10 * len(requests))
            for network in (self.online, self.target):
                network.cost_to_reward.fill_(factor)
                network.freeze()
            self.calibrated = True
        receipt = self.stream.settle(row, requests, env, self.td_replay)
        self.settled_windows += 1
        self.fact_events += receipt['event_transitions']
        if receipt['terminal']:
            self.stream = None
        return receipt

    def discard_open_stream(self, case_id):
        if self.stream is None:
            return dict(unsettled_capture_periods=0, unclosed_events=0, open_reward=0.)
        if self.stream.name != case_id or self.capture_period is not None:
            raise ValueError('Incorrect stream truncation')
        audit = dict(unsettled_capture_periods=self.stream.period - self.stream.settled,
                     unclosed_events=len(self.stream.events), open_reward=self.stream.total-self.stream.emitted)
        self.stream = None
        return audit

    @torch.enable_grad()
    def update_from_interventions(self):
        use_td = self.calibrated and len(self.td_replay) >= BATCH and self.updates % 8 < 6
        if use_td:
            batch = [self.td_replay[i] for i in self.td_rng.integers(len(self.td_replay), size=BATCH)]
            x, mask, action, reward, nx, nm, done = (torch.from_numpy(np.stack(col)) for col in zip(*batch))
            with torch.no_grad():
                next_action = self.online.q(nx, nm).masked_fill(~nm, -torch.inf).argmax(1, keepdim=True)
                continuation = self.target.q(nx, nm).gather(1, next_action).squeeze(1)
                target = reward.float() + (~done) * continuation
            prediction = self.online.q(x, mask).gather(1, action.unsqueeze(1)).squeeze(1)
            loss = F.smooth_l1_loss(prediction, target)
            optimizer, parameters = self.td_optimizer, self.td_parameters
            self.td_steps += 1
        else:
            indices = self.rng.integers(len(self.history), size=BATCH)
            x, y, mask = pack([self.history[i] for i in indices])
            loss = group_loss(self.online(x), y, mask)
            optimizer = self.optimizer
            parameters = optimizer.param_groups[0]['params']
            self.aux_steps += 1
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        norm = nn.utils.clip_grad_norm_(parameters, 5., error_if_nonfinite=True)
        optimizer.step()
        self.online.freeze()
        if self.td_steps == 0 or (use_td and self.td_steps % TARGET_INTERVAL == 0):
            self.target.load_state_dict(self.online.state_dict())
            self.target.freeze()
        self.updates += 1
        self.update_temperature()
        return dict(s_loss=float(loss.detach()), s_grad_norm=float(norm), factual_td=float(use_td),
                    factual_transitions=float(self.fact_events), td_replay_size=float(len(self.td_replay)))

    def state_dict(self, *, include_history=True):
        state = super().state_dict(include_history=include_history)
        # A recording in progress is an environment cursor, not model state.
        state['factual_dispatch'] = PROTOCOL
        state.update(td_optimizer=self.td_optimizer.state_dict(), td_rng=deepcopy(self.td_rng.bit_generator.state),
                     td_replay=list(self.td_replay) if include_history else [],
                     td_steps=self.td_steps, aux_steps=self.aux_steps, calibrated=self.calibrated,
                     settled_windows=self.settled_windows, fact_events=self.fact_events)
        return state

    def load_state_dict(self, state):
        if state.get('factual_dispatch') != PROTOCOL:
            raise ValueError('Incompatible factual scheduler protocol')
        super().load_state_dict(state)
        self.td_optimizer.load_state_dict(state['td_optimizer'])
        self.td_rng.bit_generator.state = deepcopy(state['td_rng'])
        self.td_replay = deque(state['td_replay'], maxlen=REPLAY_SIZE)
        for k in ('td_steps', 'aux_steps', 'calibrated', 'settled_windows', 'fact_events'):
            setattr(self, k, state[k])
        self.stream = self.capture_period = self.dispatch_time = None


def install(learner):
    if isinstance(learner.s, FactualScheduler):
        return learner.s
    if not isinstance(learner.s, OutcomeScheduler) or not learner.s.cold_start:
        raise ValueError('Use the registered cold-start scheduling prefix')
    learner.s = FactualScheduler(learner.s)
    return learner.s
