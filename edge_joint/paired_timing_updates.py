"""Native finite-horizon timing transitions and matched physical branch feedback."""

import numpy as np
import torch
from torch.nn import functional as F

from .joint_feedback import deployment_log_probability, paired_value_targets
from .versioned_timing import SystemTransition, VersionedTransition
from . import system_timing


def transition(learner, case, period, prepared, action, obs, next_obs, row, released, sim_now):
    """Settle one real timing decision and preserve the native delayed cohort order."""
    agent = learner.t
    if period == 1:
        return None
    if not 2 <= period <= 168 or action not in (0, 1):
        raise ValueError("Invalid timing period or action")
    expected = [period - 1, period] if period == 168 else [period - 1]
    if [v["period"] for v in released] != expected:
        raise ValueError("Wrong cohort release order for the timing transition")
    if any(sim_now < v["score_deadline"] for v in released):
        raise ValueError("Timing credit was requested before its physical deadline")
    audit = prepared["audit"]
    penalized_delay_sum = sum(sum(v["penalized_delays"]) for v in released)
    count = sum(v["requests"] for v in released)
    terminal = period == 168
    opening = np.asarray(obs).tolist()
    successor = [0.] * len(opening) if terminal else np.asarray(next_obs).tolist()
    if len(opening) != 74 or len(successor) != 74:
        raise ValueError("Expected native 74-feature timing observations")
    cls = VersionedTransition
    extra = {}
    if hasattr(agent, "system_credit"):
        cls = SystemTransition
        extra["released_severity"] = sum(system_timing.severity(v["reward_raw"]) for v in released)
    item = cls(
        obs=opening, action=int(action), next_obs=successor,
        terminated=terminal, period=period, h=169-period,
        cost=row["holding_cost"] + row["switch_cost"], released_P=penalized_delay_sum,
        released_N=count, released_legacy_delay_cost=sum(v["delay_cost"] for v in released),
        world=case["id"], source="factual", age=audit["deployment_age_seconds"]/3600,
        command_age=audit["command_age_seconds"]/3600, collection_step=agent.decisions,
        observation_available_micro=(period-1)*24, credit_available_micro=sim_now,
        ds_version=agent.current_version, **extra,
    )
    agent.add([item])
    agent.factual_clock += 1
    return item


def check_pair_version(agent, pair):
    if not agent.current_version or pair["ds_version"] != agent.current_version:
        raise ValueError("The physical pair does not belong to the active D/S behavior version")


def branch_values(agent, pair):
    """One ordinary timing window and the actual branch successor; both nonterminal."""
    check_pair_version(agent, pair)
    if agent.arm != "B":
        raise ValueError("Expected the native normalized cost and delay timing utility")
    device = next(agent.online.parameters()).device
    def tensor(x):
        return torch.as_tensor(x, dtype=torch.float32, device=device)
    obs = tensor(pair["obs"])
    nxt = tensor(pair["next_obs"])
    if obs.shape != (74,) or nxt.shape != (2, 74):
        raise ValueError("Expected one 74-feature opening and two branch-specific successors")
    if (nxt[:, -1] <= 0).any() or not torch.allclose(nxt[:, -1], (obs[-1] - 1/167).expand(2)):
        raise ValueError("Paired Bellman credit requires the next nonterminal period in both branches")
    cost, released_p = tensor(pair["first_cost"]), tensor(pair["first_released_p"])
    if cost.shape != (2,) or released_p.shape != (2,):
        raise ValueError("Expected two independently settled first-window costs and delays")
    with torch.no_grad():
        utility = -cost / agent.scales["C0"] - agent.lam * released_p / agent.scales["P0"]
        centered = utility - agent.b
        targets = paired_value_targets(
            centered.unsqueeze(0), centered.new_ones(1),
            agent.online(nxt).unsqueeze(0), agent.target(nxt).unsqueeze(0)
        )[0]
    predicted = agent.online(obs.unsqueeze(0))[0]
    return predicted, targets


def paired_timing_loss(agent, pair, *, both_actions):
    if hasattr(agent, "system_credit"):
        check_pair_version(agent, pair)
        return system_timing.paired_loss(agent, pair)
    predicted, targets = branch_values(agent, pair)
    target_gap = targets[1] - targets[0]
    predicted_gap = predicted[1] - predicted[0]
    loss = (F.smooth_l1_loss(predicted, targets) if both_actions
            else F.smooth_l1_loss(predicted_gap, target_gap))
    log = dict(paired_bellman_loss=float(loss.detach()), paired_target_gap=float(target_gap),
               paired_predicted_gap=float(predicted_gap.detach()), paired_target_values=targets.tolist())
    return loss, log


def update_block(learner, pair, eligible_new, *, match_warmup=False):
    """Run one eight-period boundary. Warm-up counts are explicit in each returned log."""
    agent = learner.t
    if eligible_new < 0:
        raise ValueError("Negative factual transition count")
    if pair is not None:
        check_pair_version(agent, pair)
    if not eligible_new:
        return []
    if agent.sampling_mode != "current_version" or not agent.eligible():
        raise ValueError("Missing factual experience for the current D/S behavior version")
    if len(agent.replay) < 64:
        if pair is None:
            if not match_warmup:
                return []
            log = agent.update()
            log["source"] = "matched_factual_warmup"
            return [log]
        loss, log = paired_timing_loss(agent, pair, both_actions=True)
        agent.optimizer.zero_grad()
        loss.backward()
        grad = torch.nn.utils.clip_grad_norm_(agent.online.parameters(),5.,error_if_nonfinite=True)
        agent.optimizer.step()
        agent.updates += 1
        if agent.updates % 64 == 0:
            agent.target.load_state_dict(agent.online.state_dict())
            agent.regular_syncs += 1
        log.update(source="paired_warmup", update=agent.updates, ds_version=agent.current_version,
                   factual_clock=agent.factual_clock, loss=float(loss.detach()), gradient=float(grad),
                   regular_syncs=agent.regular_syncs, boundary_syncs=agent.boundary_syncs)
        agent.logs.append(log)
        return [log]
    steps = min(16, 2 * eligible_new)
    logs = []
    if pair is not None:
        if hasattr(agent, "auxiliary_objective"):
            raise RuntimeError("A separate timing objective is already active")
        # Existing DDQN owns the factual batch, optimizer step, clipping and target sync.
        agent.auxiliary_objective = lambda: paired_timing_loss(agent, pair, both_actions=False)
        try:
            log = agent.update()
        finally:
            del agent.auxiliary_objective
        log["source"] = "factual_with_paired_gap"
        logs.append(log)
    logs.extend(agent.update() for _ in range(steps-len(logs)))
    return logs


def deployment_objective(learner, pair):
    """Credit a sampled proposal by its expected two-window raw-reward improvement."""
    if pair is None:
        return None
    check_pair_version(learner.t, pair)
    rewards = np.asarray(pair["reward_sums"], dtype=float)
    probability = float(pair["adoption_probability"])
    windows = pair.get("windows", 2)
    if (rewards.shape != (2,) or not np.isfinite(rewards).all()
            or not 0. <= probability <= 1. or not isinstance(windows, int) or windows < 1):
        raise ValueError("Invalid physical reward pair, adoption probability or horizon")
    advantage = probability * float(rewards[1] - rewards[0]) / windows
    if hasattr(learner.t, "system_credit"):
        means = system_timing.branch_means(pair, learner.t.system_credit["mode"])
        advantage = probability * (means[1] - means[0])
    base = torch.as_tensor(pair["base"], dtype=torch.float32).detach().clone()
    latent = torch.as_tensor(pair["latent"], dtype=torch.float32).detach().clone().unsqueeze(0)
    sigma = learner.cfg.sigma
    version = learner.t.current_version

    def objective(d):
        if learner.t.current_version != version:
            raise ValueError("Paired D credit expired when the execution version changed")
        device = next(d.parameters()).device
        mean = d.mean_from_features(base.to(device)).unsqueeze(0)
        return -(deployment_log_probability(mean, latent.to(device), sigma) * advantage).mean()

    return objective
