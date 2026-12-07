"""Paired physical KEEP/REDEPLOY outcomes for a sampled D proposal."""
from copy import deepcopy
from dataclasses import replace

import numpy as np
import torch

from edge_joint import matched_service
from edge_joint.adaptive_training import matrix_hex, request_metrics
from scripts import exp088_run as timing
from scripts.exp027_cases import fork


def _model(learners):
    return replace(learners.cfg, freeze_ds=True), learners.d, learners.s, learners.gate


def _timing_state(prepared, period):
    return torch.tensor([*prepared["x"], (169 - period) / 167], dtype=torch.float32)


class _SampledDeployment:
    """Use the original observation builder on exactly the latent being credited."""

    def __init__(self, actor, sigma, rng):
        self.actor = actor
        self.plan_feature_dim = actor.plan_feature_dim
        self.sigma = sigma
        self.rng = rng

    def __call__(self, env):
        self.features = self.actor.features(env).detach().clone()
        mean = self.actor.mean_from_features(self.features).detach()
        noise = torch.as_tensor(self.rng.normal(size=mean.shape), dtype=mean.dtype)
        self.latent = mean + self.sigma * noise
        return self.latent


def _summary(row):
    fields = ("period", "requests", "completed", "censored", "drops", "e2e_completed",
              "e2e_penalized", "reward_raw", "holding_cost", "switch_cost", "p99",
              "backlog_in", "backlog_out", "s_decisions", "trace_sha256", "active_matrix")
    return {key: row[key] for key in fields}


def _branch(env, sim, ctx, model, case, period, hold, prepared, action):
    prior = [r for r in sim.requests if (period - 2) * 24 <= r.arrival.time < (period - 1) * 24]
    initial_deployment = sim.deployment.copy()
    expected = prepared["candidate"] if action else initial_deployment
    rows = []
    cohorts = []
    last = period + hold - 1
    for current in range(period, last + 1):
        sim, row, cohort = timing.step(env, sim, ctx, current, case, model,
                                       prepared, action if current == period else 0,
                                       finalize=current == last)
        if not np.array_equal(sim.deployment, expected):
            raise AssertionError("The active deployment changed during the registered hold")
        if rows:
            timing.settle(env, rows[-1], cohorts[-1])
        rows.append(row)
        cohorts.append(cohort)
        if current < last:
            prepared = timing.observation(env, sim, ctx, current + 1, case, model)
        if current == period:
            # Only the preceding cohort has reached its scoring deadline at this time.
            prior_metrics = request_metrics(prior, (period - 1) * 24 + env.tail, env.failure_penalty)
            next_obs = _timing_state(prepared, current + 1)
            first_cost = row["holding_cost"] + row["switch_cost"]
    return dict(rows=[_summary(r) for r in rows], terminal_backlog=sim.active_requests,
                first_cost=first_cost, first_released_p=sum(prior_metrics["penalized_delays"]),
                first_released_n=prior_metrics["requests"], next_obs=next_obs,
                opening_cohort_delay_cost=rows[0]["prior_delay_cost"],
                reward_sum=sum(r["reward_raw"] for r in rows))


@torch.no_grad()
def sampled_successor(learners, env, sim, ctx, period, case, rng):
    """Generate the same sampled proposal as a measured pair without advancing physics."""
    branch_env, branch_sim = fork(env, sim)
    sample = _SampledDeployment(learners.d, learners.cfg.sigma, rng)
    model = (replace(learners.cfg, freeze_ds=True), sample, learners.s, learners.gate)
    return timing.observation(branch_env, branch_sim, deepcopy(ctx), period, case, model)


@torch.no_grad()
def measure_pair(learners, env, sim, ctx, period, case, rng, hold=2):
    """Clone a real predecision state. The two branches have identical arrivals and S.

    The forced initial installation is excluded. The first step is always continuous.
    The short hold closes with its normal eight-second scoring tail, with no arrivals.
    next_obs uses the deterministic D policy used for execution in the original T loop.
    """
    if not (2 <= period <= 167 and hold >= 2 and period + hold - 1 <= 168):
        raise ValueError("Expected two or more windows within the original 168-period horizon")
    if sim is None or sim.now != (period - 1) * 24:
        raise ValueError("Expected the physical opening before the timing decision")
    case = dict(case)
    case.setdefault("index", 0)
    model = _model(learners)
    previous_actions = learners.s.actions
    old_matrix = matrix_hex(sim.deployment)
    results = []
    try:
        for action in (0, 1):
            branch_env, branch_sim = fork(env, sim)
            # Forks collect no replay. The online simulator's dispatch tags are
            # metadata for replay insertion and cannot be used after collection stops.
            branch_sim.dispatch_tags = None
            branch_ctx = deepcopy(ctx)
            if not action:
                sample = _SampledDeployment(learners.d, learners.cfg.sigma, rng)
                frozen = (model[0], sample, model[2], model[3])
                opening = timing.observation(branch_env, branch_sim, branch_ctx, period, case, frozen)
            else:
                # Synchronize the same pre-decision environment fields as timing.observation.
                branch_env.w.t = (period - 1) * 24
                branch_env.old = branch_sim.deployment.copy()
                branch_sim.refresh_pressure()
            results.append(_branch(branch_env, branch_sim, branch_ctx, model, case, period,
                                   hold, opening, action))
    finally:
        learners.s.actions = previous_actions

    native, proposed = results
    a, b = [[(r["requests"], r["trace_sha256"]) for r in arm["rows"]] for arm in results]
    if a != b or native["first_released_n"] != proposed["first_released_n"]:
        raise AssertionError("Exogenous arrivals differed between physical branches")
    if old_matrix != matrix_hex(sim.deployment):
        raise AssertionError("Paired branches changed the factual opening")
    result = dict(prepared=opening, features=sample.features, latent=sample.latent, obs=_timing_state(opening, period),
                  rewards=torch.tensor([arm["reward_sum"] for arm in results], dtype=torch.float32),
                  old_matrix=old_matrix, proposed_matrix=matrix_hex(opening["candidate"]),
                  next_obs=torch.stack([arm.pop("next_obs") for arm in results]),
                  arms=results, physical_gs=2 * hold)
    for field in ("first_cost", "first_released_p", "first_released_n", "opening_cohort_delay_cost"):
        result[field] = torch.tensor([arm[field] for arm in results], dtype=torch.float64)
    return result


@torch.no_grad()
def pair_from_case(learners, case, candidate, seed, hold=2):
    """Create the original deterministic bootstrap and then compare at the second period."""
    case = dict(case)
    case.setdefault("index", 0)
    env = matched_service._world(case, candidate)
    model = _model(learners)
    ctx = timing.context()
    previous_actions = learners.s.actions
    try:
        bootstrap = timing.observation(env, None, ctx, 1, case, model)
        sim, first, _ = timing.step(env, None, ctx, 1, case, model, bootstrap, 1)
        result = measure_pair(learners, env, sim, ctx, 2, case, np.random.default_rng(seed), hold)
    finally:
        learners.s.actions = previous_actions
    result["physical_gs"] += 1
    result["prefix_trace_sha256"] = first["trace_sha256"]
    return result
