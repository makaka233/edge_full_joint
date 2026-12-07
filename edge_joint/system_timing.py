"""Learn T's action contrast on matched two-window branches of the system reward."""
import math
from copy import deepcopy

import torch
from torch import nn
from torch.nn import functional as F


# This is the project's registered severe raw-reward threshold.
SEVERE_REWARD = -20.0
BOUNDED_QUEUE = "q/(1+q)"


def severity(reward):
    return max(0., SEVERE_REWARD - float(reward))


def branch_means(pair, mode):
    """Use the settled incoming cohorts and physical fees already charged on each arm."""
    means = []
    for arm in pair["arms"]:
        rewards = [float(row["reward_raw"]) for row in arm["rows"]]
        if len(rewards) != 2 or not all(map(math.isfinite, rewards)):
            raise ValueError("System timing requires two settled raw rewards on each arm")
        penalty = sum(map(severity, rewards)) if mode == "risk" else 0.
        means.append((sum(rewards) - penalty) / len(rewards))
    if len(means) != 2 or mode not in ("reward", "risk"):
        raise ValueError("Expected KEEP and REDEPLOY in a registered system timing mode")
    return means


class SystemTimingNetwork(nn.Module):
    """A state critic and a separate linear contrast in physical layout differences.

    Opposite gap signs remain possible. There is no intercept, so equal layouts
    with zero switch cost make identical predictions. Nothing reads the future.
    """
    def __init__(self, source, scale, delay_weight, bounded_queue=False):
        super().__init__()
        self.encoder = source.encoder
        self.value = source.value
        self.register_buffer("reward_scale", torch.tensor(float(scale)))
        self.register_buffer("delay_price", torch.tensor(float(delay_weight)))
        self.correction = nn.Parameter(torch.zeros(9))
        if bounded_queue:
            self.enable_bounded_queue()

    def enable_bounded_queue(self):
        # Storing the inference setting as a buffer also changes the network
        # fingerprint and travels with a normal frozen checkpoint.
        if not hasattr(self, 'bounded_queue'):
            self.register_buffer('bounded_queue', self.reward_scale.new_tensor(True, dtype=torch.bool))

    def action_gap(self, obs):
        if hasattr(self, "paired_layout_scales"):
            from .paired_layout_timing import gap
            return gap(self, obs)
        if obs.shape[-1] != 74:
            raise ValueError("Expected the native 74-feature timing input")
        cols = [0, 8, 9, 10, 11, 15, 19, 26, 29, 39]
        coded = obs[..., cols]
        rate, switch, hold_old, hold_new, pending, so, sn, no, nn_, path = (
            coded.sign() * coded.abs().expm1()).unbind(-1)
        # Mean system reward over a two-window hold. A switch is paid once.
        switch_gain = -switch / 2
        holding_gain = hold_old - hold_new
        route_gain = -self.delay_price * (28 / 10) * path
        stage_overload = self.delay_price * 12 * (torch.relu(so-1) - torch.relu(sn-1))
        node_overload = self.delay_price * 12 * (torch.relu(no-1) - torch.relu(nn_-1))
        # Below saturation the queue can still grow during transients.
        # Coefficients start at zero and learn only from matched outcomes.
        stage_pressure = self.delay_price * (so - sn)
        node_pressure = self.delay_price * (no - nn_)
        queue_seconds = pending / rate.clamp_min(1.)
        if hasattr(self, 'bounded_queue'):
            queue_seconds = queue_seconds / (1 + queue_seconds)
        terms = torch.stack((switch_gain, holding_gain, route_gain, stage_overload,
                             node_overload, stage_pressure, node_pressure,
                             queue_seconds * stage_pressure, queue_seconds * node_pressure), dim=-1)
        # Initialize with the dominant layout bottleneck; separate learned
        # stage/node terms can disagree when the two resources move oppositely.
        def overload(stage, node):
            return torch.relu(torch.maximum(stage, node) - 1)
        wait_gain = self.delay_price * 12 * (overload(so, no) - overload(sn, nn_))
        initial = switch_gain + holding_gain + route_gain + wait_gain
        return (initial + terms @ self.correction) / self.reward_scale

    def forward(self, obs, *, factual=False):
        gap = self.action_gap(obs)
        if factual:
            gap = gap.detach()
        return self.value(self.encoder(obs)) + torch.stack((-gap / 2, gap / 2), dim=-1)


def configure_system_timing(agent, mode, delay_weight, *, restoring=False, bounded_queue=None):
    if mode not in ("reward", "risk") or not math.isfinite(delay_weight) or delay_weight <= 0:
        raise ValueError("Invalid utility calibration or system timing mode")
    scale = float(agent.scales["A0"]) / 168
    if not math.isfinite(scale) or scale <= 0 or agent.scales.get("unsealed"):
        raise ValueError("The source training prefix must calibrate the raw system reward")
    spec = dict(mode=mode, delay_weight=delay_weight, reward_scale=scale, threshold=SEVERE_REWARD)
    if isinstance(agent.online, SystemTimingNetwork):
        existing = dict(agent.system_credit)
        transform = existing.pop('queue_transform', None)
        if existing != spec or transform not in (None, BOUNDED_QUEUE):
            raise ValueError("System timing checkpoint uses another calibration or unknown queue transform")
        if bounded_queue is None:
            return
        if bounded_queue and transform is None:
            agent.online.enable_bounded_queue()
            agent.target.enable_bounded_queue()
            agent.system_credit = {**spec, 'queue_transform': BOUNDED_QUEUE}
            return
        if bool(transform) != bounded_queue:
            raise ValueError("Cannot silently revert a learned bounded timing architecture")
        return
    if (not restoring and (agent.updates or agent.decisions or len(agent.replay))) or getattr(agent, "timing_prior_spec", None):
        raise ValueError("Configure the system timing architecture on a fresh timing learner")
    if bounded_queue:
        spec['queue_transform'] = BOUNDED_QUEUE
    agent.online = SystemTimingNetwork(agent.online, scale, delay_weight, bool(bounded_queue))
    agent.target = deepcopy(agent.online).requires_grad_(False)
    agent.optimizer = torch.optim.Adam([
        {"params": [*agent.online.encoder.parameters(), *agent.online.value.parameters()]},
        {"params": [agent.online.correction], "lr": .03},
    ], lr=3e-4)
    agent.system_credit = spec


def paired_loss(agent, pair):
    means = branch_means(pair, agent.system_credit["mode"])
    obs = torch.as_tensor(pair["obs"], dtype=torch.float32, device=agent.online.reward_scale.device)
    gap = agent.online.action_gap(obs)
    target = gap.new_tensor((means[1] - means[0]) / agent.system_credit["reward_scale"])
    loss = F.smooth_l1_loss(gap, target)
    return loss, dict(paired_system_loss=float(loss.detach()), mean_branch_utility=means,
                      paired_target_gap=float(target), paired_predicted_gap=float(gap.detach()),
                      system_credit_mode=agent.system_credit["mode"])

def pair_priority(features):
    """Select training measurements from information already available to T."""
    import numpy as np
    cols = np.asarray(features)[[0, 11, 15, 19, 26, 29]]
    rate, pending, so, sn, no, nn_ = np.sign(cols) * np.expm1(np.abs(cols))
    if (so >= 1.) != (sn >= 1.) or (no >= 1.) != (nn_ >= 1.):
        return "capacity_crossing"
    # Little's law: use a queue exceeding twice the 400 ms workload target.
    if pending > .8 * max(rate, 1.):
        return "queued_load"
    return None
