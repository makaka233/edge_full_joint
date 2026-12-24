"""Real-cost pair regression for the frozen-policy REBUILD163 update.

The target is a change in the log probability ratio, not an importance-weighted
policy gradient.  Old probabilities and both measured continuation costs are
constants.  Each cost must include the complete declared remaining task.

DEFAULT_ETA is 147873600 / (122.25 * 7200), in inverse reference seconds.  It
turns a 0.1 s improvement affecting one nominal period into a 0.1 log-ratio
target without dropping costs in the other 167 periods.  It is a declared KL
regularization scale, NOT a bound on the fitted policy's KL or its improvement.
In particular, a failure contrast can produce a very large regression target.
"""

import math

import torch


DEFAULT_ETA = 168.0


def _eta(value):
    value = float(value)
    if not math.isfinite(value) or value <= 0:
        raise ValueError("eta must be finite and strictly positive")
    return value


def _log_prob(value, name):
    if not isinstance(value, torch.Tensor) or not value.is_floating_point():
        raise TypeError(f"{name} must be a floating-point tensor")
    if not value.numel() or not torch.isfinite(value).all().item():
        raise ValueError(f"{name} must be nonempty and finite")
    # Keep tiny differences between full-horizon costs before scaling them.
    # This cast remains differentiable back to the actor's original dtype.
    return value.to(dtype=torch.float64)


def _constant(value, reference, name):
    value = torch.as_tensor(value, dtype=torch.float64,
                            device=reference.device).detach()
    if value.ndim == 0:
        value = value.expand_as(reference)
    elif value.shape != reference.shape:
        raise ValueError(f"{name} must be scalar or have shape {reference.shape}")
    if not torch.isfinite(value).all().item():
        raise ValueError(f"{name} must be finite")
    return value


def _cost_difference(cost_a, cost_b, reference):
    return (_constant(cost_a, reference, "cost_a")
            - _constant(cost_b, reference, "cost_b"))


def paired_log_ratio_residual(new_logp_a, new_logp_b, old_logp_a, old_logp_b,
                              cost_a, cost_b, *, eta=DEFAULT_ETA):
    """Return (new_a-new_b)-(old_a-old_b)+eta*(G_a-G_b).

    New log probabilities must have the same nonempty shape and device.  Each
    frozen input can be scalar or have that exact shape; cross-batch broadcasting
    is rejected.  There is no clipping, sign conversion, cost normalization or
    importance weighting.  Inputs named cost may already include a frozen risk
    multiplier and a common-prefix subtraction applied to BOTH branches.

    The float64 result preserves autograd only through the new probabilities.
    The caller controls any explicit prefix-sampling weights and reduction.
    """
    scale = _eta(eta)
    a = _log_prob(new_logp_a, "new_logp_a")
    b = _log_prob(new_logp_b, "new_logp_b")
    if a.shape != b.shape or a.device != b.device:
        raise ValueError("new log probabilities must have identical shape and device")
    old_a = _constant(old_logp_a, a, "old_logp_a")
    old_b = _constant(old_logp_b, a, "old_logp_b")
    difference = _cost_difference(cost_a, cost_b, a)
    residual = (a-b) - (old_a-old_b) + scale*difference
    if not torch.isfinite(residual).all().item():
        raise ArithmeticError("nonfinite pair residual; target was not clipped")
    return residual


def paired_log_ratio_loss(new_logp_a, new_logp_b, old_logp_a, old_logp_b,
                          cost_a, cost_b, *, eta=DEFAULT_ETA, reduction="mean"):
    """Square the real-cost log-ratio residual with an explicit reduction.

    This is regression toward a KL-regularized policy-improvement target, not
    an unbiased estimate of the original policy gradient.  A finite neural fit
    does not inherit the exact pointwise policy-improvement theorem.
    """
    if reduction not in ("none", "mean", "sum"):
        raise ValueError("reduction must be 'none', 'mean', or 'sum'")
    residual = paired_log_ratio_residual(
        new_logp_a, new_logp_b, old_logp_a, old_logp_b,
        cost_a, cost_b, eta=eta)
    squared = residual.square()
    if not torch.isfinite(squared).all().item():
        raise ArithmeticError("nonfinite squared pair loss; target was not clipped")
    if reduction == "none":
        return squared
    loss = squared.mean() if reduction == "mean" else squared.sum()
    if not torch.isfinite(loss).item():
        raise ArithmeticError("nonfinite reduced pair loss; target was not clipped")
    return loss


@torch.no_grad()
def paired_credit_diagnostics(residual, cost_a, cost_b, *, eta=DEFAULT_ETA,
                              risk_a=None, risk_b=None):
    """Expose target scales, including risk contrasts, without changing them.

    Risk flags refer to the two probe trajectories, not to the deployed policy's
    failure-rate population.  Empty groups have None maxima, never a fabricated
    zero.  These are pair diagnostics, not independent-episode sample counts.
    """
    residual = _log_prob(residual, "residual").detach()
    difference = _cost_difference(cost_a, cost_b, residual)
    target = _eta(eta)*difference
    squared = residual.square()
    if not torch.isfinite(target).all().item() or not torch.isfinite(squared).all().item():
        raise ArithmeticError("nonfinite pair diagnostics; target was not clipped")
    out = {
        "pairs": residual.numel(),
        "cost_difference_mean": difference.mean().item(),
        "cost_difference_abs_max": difference.abs().max().item(),
        "target_log_ratio_abs_max": target.abs().max().item(),
        "residual_abs_max": residual.abs().max().item(),
        "loss_mean": squared.mean().item(),
    }
    if (risk_a is None) != (risk_b is None):
        raise ValueError("provide both risk flags or neither")
    if risk_a is None:
        return out
    flags = []
    for name, raw in (("risk_a", risk_a), ("risk_b", risk_b)):
        flag = _constant(raw, residual, name)
        if not ((flag == 0) | (flag == 1)).all().item():
            raise ValueError(f"{name} must contain only boolean or 0/1 indicators")
        flags.append(flag.bool())
    failed_a, failed_b = flags
    for name, mask in (("normal", ~(failed_a | failed_b)),
                       ("risk", failed_a | failed_b),
                       ("mixed_risk", failed_a ^ failed_b)):
        count = int(mask.sum().item())
        out[name+"_pairs"] = count
        out[name+"_target_abs_max"] = target[mask].abs().max().item() if count else None
        out[name+"_residual_abs_max"] = residual[mask].abs().max().item() if count else None
    return out
