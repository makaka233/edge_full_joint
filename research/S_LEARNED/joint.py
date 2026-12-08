"""Online stage scheduling with measured costs from same-policy physical interventions."""
from collections import deque
from copy import deepcopy
from dataclasses import replace

import numpy as np
import torch

from edge_d.world import stable_seed
from .collect import measure_policy_cohort, SECONDS_PER_SEGMENT
from .fit import group_loss, pack
from .ranker import candidate_features, FEATURE_NAMES, LearnedRanker, request_gumbels


HISTORY_LIMIT = 2048
COHORTS_PER_WINDOW = 4
STATES_PER_COHORT = 3
ACTIONS_PER_STATE = 5
BATCH = 64
COLD_TEMPERATURE = .5
COLD_GROUPS = 192
COLD_UPDATES = 128


class OutcomeScheduler:
    """Select legal hosts by a learned cost, fit on one-dispatch system delay differences."""

    def __init__(self, seed, config, *, cold_start=False, cold_sampling="resident-count"):
        self.seed, self.config = int(seed), config
        self.cold_start = bool(cold_start)
        if cold_sampling not in ("uniform", "resident-count"):
            raise ValueError("Unknown cold dispatch sampler")
        self.cold_sampling = cold_sampling if self.cold_start else "uniform"
        self.features = 24 + len(FEATURE_NAMES) + int(self.cold_start)
        self.online = LearnedRanker(self.seed, cold_start=self.cold_start).freeze()
        self.online.cold_sampling = self.cold_sampling
        # The native snapshot/hashing contract has two S networks. The target is an
        # exact reporting mirror; labels are measured delays and never bootstrap.
        self.target = deepcopy(self.online).requires_grad_(False)
        self.optimizer = torch.optim.AdamW(self.online.parameters(), lr=.003, weight_decay=.0005)
        self.rng = np.random.default_rng(stable_seed('S_LEARNED', self.seed, 'online_interventions'))
        self.history = deque(maxlen=HISTORY_LIMIT)
        self.version = self.updates = self.actions = 0
        self.groups_measured = self.actions_measured = 0
        if self.cold_start:
            self.observe_dispatch = self.observe_cold_dispatch
        self.update_temperature()

    def update_temperature(self):
        evidence = min(self.groups_measured / COLD_GROUPS, self.updates / COLD_UPDATES, 1.)
        self.online.cold_temperature = COLD_TEMPERATURE * (1-evidence) if self.cold_start else 0.
        self.target.cold_temperature = self.online.cold_temperature

    @staticmethod
    def observe_dispatch(sim, request, observation, mask):
        return np.column_stack((observation, candidate_features(sim, request, observation, mask)))

    def observe_cold_dispatch(self, sim, request, observation, mask):
        noise = (request_gumbels(self.seed, sim, request, len(mask)) if self.online.cold_temperature
                 else np.zeros(len(mask), dtype=np.float32))
        # Sampling noise travels with this dispatch, outside the neural input.
        return np.column_stack((observation, candidate_features(sim, request, observation, mask), noise))

    def scheduler(self, rng, epsilon=0.):
        def select(obs, mask):
            if obs.shape != (len(mask), self.features):
                raise ValueError('Outcome scheduler needs native and candidate measurements')
            legal = np.flatnonzero(mask)
            if not legal.size:
                raise ValueError('No deployed host for the requested stage')
            self.actions += 1
            if rng.random() < epsilon and not (self.cold_start and self.updates == 0):
                return int(rng.choice(legal))
            features = obs[legal, 24:24+len(FEATURE_NAMES)]
            noise = obs[legal, -1] if self.online.cold_temperature else None
            costs = self.online.sampled_costs(features, noise)
            return int(legal[np.argmin(costs)])
        return select

    def collect_window(self, env, matrix, arrivals, start):
        """Probe the just-revealed 24 s demand using independent, initially empty 2 s cohorts."""
        offsets = self.rng.choice(12, COHORTS_PER_WINDOW, replace=False)
        groups = []
        for offset in sorted(offsets):
            lo = start + float(offset) * SECONDS_PER_SEGMENT
            part = [replace(a, time=a.time-lo) for a in arrivals if lo <= a.time < lo+SECONDS_PER_SEGMENT]
            groups.extend(measure_policy_cohort(env, matrix, part, self.rng, self.online,
                                                samples=STATES_PER_COHORT, alternatives=ACTIONS_PER_STATE))
        self.history.extend(groups)
        probes = sum(len(y) for _, y in groups)
        self.groups_measured += len(groups)
        self.actions_measured += probes
        self.update_temperature()
        return dict(cohorts=len(offsets), seconds_per_cohort=SECONDS_PER_SEGMENT,
                    starts=[float(x)*SECONDS_PER_SEGMENT for x in sorted(offsets)], groups=len(groups),
                    actions=probes, history_groups=len(self.history), total_groups=self.groups_measured,
                    total_actions=self.actions_measured)

    @torch.enable_grad()
    def update_from_interventions(self):
        if not self.history:
            raise ValueError('Collect at least one measured comparison before an S update')
        indices = self.rng.integers(len(self.history), size=BATCH)
        x, y, mask = pack([self.history[i] for i in indices])
        loss = group_loss(self.online(x), y, mask)
        self.optimizer.zero_grad(set_to_none=True)
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(self.online.parameters(), 5., error_if_nonfinite=True)
        self.optimizer.step()
        self.online.freeze()
        self.target.load_state_dict(self.online.state_dict())
        self.updates += 1
        self.update_temperature()
        return dict(s_loss=loss.detach().item(), s_grad_norm=norm.item())

    def specification(self):
        spec = dict(version=1, seed=self.seed, features=list(FEATURE_NAMES), history_limit=HISTORY_LIMIT,
                    cohorts=COHORTS_PER_WINDOW, samples=STATES_PER_COHORT, alternatives=ACTIONS_PER_STATE)
        if self.cold_start:
            spec.update(cold_start=True, initial_temperature=COLD_TEMPERATURE,
                        cold_groups=COLD_GROUPS, cold_updates=COLD_UPDATES, cold_sampling=self.cold_sampling)
        return spec

    def state_dict(self, *, include_history=True):
        return dict(outcome_ranker=self.specification(), online=self.online.state_dict(),
                    target=self.target.state_dict(), optimizer=self.optimizer.state_dict(), version=self.version,
                    updates=self.updates, actions=self.actions, rng=deepcopy(self.rng.bit_generator.state),
                    history=list(self.history) if include_history else [], groups_measured=self.groups_measured,
                    actions_measured=self.actions_measured)

    def load_state_dict(self, state):
        saved = dict(state['outcome_ranker'])
        if saved.get("cold_start"):
            saved.setdefault("cold_sampling", "uniform")
        if self.specification() != saved or len(state['history']) > HISTORY_LIMIT:
            raise ValueError('Incompatible online outcome scheduler checkpoint')
        self.online.load_state_dict(state['online'])
        self.online.freeze()
        self.target.load_state_dict(state['target'])
        self.target.freeze()
        self.optimizer.load_state_dict(state['optimizer'])
        self.history = deque(state['history'], maxlen=HISTORY_LIMIT)
        self.rng.bit_generator.state = deepcopy(state['rng'])
        for key in ('version', 'updates', 'actions', 'groups_measured', 'actions_measured'):
            setattr(self, key, state[key])
        self.update_temperature()


def enable_outcome(learner, *, cold_start=False, cold_sampling="resident-count", restoring=False):
    """Enable independent learned dispatch for a fresh staged joint learner."""
    if isinstance(learner.s, OutcomeScheduler):
        if learner.s.cold_start == cold_start and (not cold_start or learner.s.cold_sampling == cold_sampling):
            return learner.s
    if learner.arm != 'multi' or (not restoring and (learner.s.actions or learner.s.updates or len(learner.sreplay))):
        raise ValueError('Enable the outcome scheduler on a fresh staged learner')
    learner.s = OutcomeScheduler(learner.seed, learner.s.config, cold_start=cold_start, cold_sampling=cold_sampling)
    return learner.s
