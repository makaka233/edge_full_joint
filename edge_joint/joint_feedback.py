"""Credit for a sampled deployment proposal and the timing decision that uses it.

The two columns in every paired tensor are KEEP, REDEPLOY, in that order.
Both branches start from a cloned predecision physical state, share all
exogenous requests and the scheduling policy, and have the same horizon.
The caller owns physical forks, versioning, optimization and native losses.
"""
from dataclasses import dataclass

import torch
from torch.nn import functional as F


def deployment_log_probability(mean, sampled_latent, sigma):
    """Joint log probability of an actual on-policy Gaussian draw, per proposal."""
    if mean.ndim != 2 or mean.shape != sampled_latent.shape:
        raise ValueError("Expected a batch of matching latent means and draws")
    return torch.distributions.Normal(mean, sigma).log_prob(
        sampled_latent.detach()
    ).sum(dim=1)


@torch.no_grad()
def redeploy_probability(timing_q_at_collection, epsilon):
    """Recover the actual epsilon-greedy gate probability; ties select KEEP."""
    if timing_q_at_collection.ndim != 2 or timing_q_at_collection.shape[1] != 2:
        raise ValueError("Expected timing action values of shape [batch, 2]")
    if not torch.isfinite(timing_q_at_collection).all():
        raise ValueError("Nonfinite timing action values")
    epsilon = torch.as_tensor(
        epsilon, device=timing_q_at_collection.device, dtype=timing_q_at_collection.dtype
    )
    if epsilon.ndim and epsilon.shape != timing_q_at_collection.shape[:1]:
        raise ValueError("Expected one exploration rate per decision or a scalar")
    if not torch.isfinite(epsilon).all() or ((epsilon < 0) | (epsilon > 1)).any():
        raise ValueError("Exploration rates must be in [0, 1]")
    greedy_redeploy = timing_q_at_collection[:, 1] > timing_q_at_collection[:, 0]
    return epsilon / 2 + (1 - epsilon) * greedy_redeploy


@torch.no_grad()
def paired_value_targets(utility_sum, bootstrap_discount, next_online_q, next_target_q):
    """Common-horizon returns followed by the existing Double DQN bootstrap.

    utility_sum includes the same settled cohort and cost accounting used
    by T. Use zero discount at the real terminal state. The T head predicts
    centered Q values: centering shifts both targets by the same constant
    over equal physical horizons and cancels in their difference.
    """
    if utility_sum.ndim != 2 or utility_sum.shape[1] != 2:
        raise ValueError("Expected one utility for each branch in each pair")
    expected_shape = (*utility_sum.shape, 2)
    if next_online_q.shape != expected_shape or next_target_q.shape != expected_shape:
        raise ValueError("Expected next Q of shape [batch, branch, timing action]")
    if not torch.isfinite(utility_sum).all():
        raise ValueError("Nonfinite paired utility")
    if bootstrap_discount.shape != utility_sum.shape[:1]:
        raise ValueError("Each pair requires a common bootstrap discount")
    if not torch.isfinite(bootstrap_discount).all() or (
        (bootstrap_discount < 0) | (bootstrap_discount > 1)
    ).any():
        raise ValueError("Bootstrap discount must be in [0, 1]")
    result = utility_sum.clone()
    active = bootstrap_discount > 0
    if active.any():
        online, target = next_online_q[active], next_target_q[active]
        if not torch.isfinite(online).all() or not torch.isfinite(target).all():
            raise ValueError("Nonfinite nonterminal successor values")
        actions = online.argmax(dim=2, keepdim=True)
        value = target.gather(2, actions).squeeze(2)
        result[active] += bootstrap_discount[active, None] * value
    return result


@dataclass
class PairedFeedback:
    deployment_loss: torch.Tensor
    timing_loss: torch.Tensor
    target_gap: torch.Tensor
    deployment_advantage: torch.Tensor


def feedback_terms(timing_q, d_logp, branch_targets, behavior_redeploy_probability):
    """Build D and T loss terms before their existing optimizer steps.

    With the current timing and continuation policies held fixed, the proposal
    objective is E_z[V_KEEP + p(z) * (V_REDEPLOY(z) - V_KEEP)]. Conditional
    on the physical opening, V_KEEP is independent of z. Hence the score
    update uses p(z) times the paired utility difference. Using the behavior
    probability integrates out the binary gate draw; no inverse probability
    weights are needed. The same target difference supervises T's action
    value difference. Inputs exclude forced initial installation decisions.
    """
    if timing_q.ndim != 2 or timing_q.shape[1] != 2 or timing_q.shape[0] == 0:
        raise ValueError("Expected a nonempty batch of timing action values")
    if branch_targets.shape != timing_q.shape:
        raise ValueError("Expected [KEEP, REDEPLOY] targets per proposal")
    if d_logp.shape != timing_q.shape[:1] or behavior_redeploy_probability.shape != d_logp.shape:
        raise ValueError("Expected one log probability and adoption probability per proposal")
    if not all(torch.isfinite(value).all() for value in (
        timing_q, d_logp, branch_targets, behavior_redeploy_probability
    )):
        raise ValueError("Nonfinite paired feedback")
    if ((behavior_redeploy_probability < 0) | (behavior_redeploy_probability > 1)).any():
        raise ValueError("Adoption probability must be in [0, 1]")
    target_gap = (branch_targets[:, 1] - branch_targets[:, 0]).detach()
    advantage = behavior_redeploy_probability.detach() * target_gap
    prediction = timing_q[:, 1] - timing_q[:, 0]
    return PairedFeedback(
        deployment_loss=-(d_logp * advantage).mean(),
        timing_loss=F.smooth_l1_loss(prediction, target_gap),
        target_gap=target_gap,
        deployment_advantage=advantage,
    )
