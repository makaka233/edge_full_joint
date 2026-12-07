"""Layout statistics available to the native timing policy before taking its action."""
import numpy as np
import torch

RIDGE = 1.0

FEATURES = ("stage_median", "stage_p90", "stage_p99", "stage_maximum",
            "node_mean", "node_p90", "node_maximum", "mean_route_gain", "replica_log_ratio")


def terms(obs):
    """Old minus proposed log pressures, route saving, and change in log replica count."""
    if obs.shape[-1] != 74:
        raise ValueError("Expected the native 74-feature timing input")
    route_change = obs[..., 39]
    route_gain = -route_change.sign() * route_change.abs().expm1()
    return torch.cat((obs[..., 12:16] - obs[..., 16:20],
                      obs[..., 24:27] - obs[..., 27:30],
                      route_gain.unsqueeze(-1),
                      (obs[..., 46] - obs[..., 45]).unsqueeze(-1)), -1)


def gap(net, obs):
    fees = torch.expm1(obs[..., 8:11])
    switch, hold_old, hold_new = fees.unbind(-1)
    predicted_delay_gain = (terms(obs) / net.paired_layout_scales) @ net.correction
    return (predicted_delay_gain + hold_old - hold_new - switch / 2) / net.reward_scale


def enable(net, scales):
    reference = net.correction
    value = torch.as_tensor(scales, device=reference.device, dtype=reference.dtype)
    if value.shape != (len(FEATURES),) or not torch.isfinite(value).all() or (value <= 0).any():
        raise ValueError("Invalid paired calibration scales")
    if hasattr(net, "paired_layout_scales"):
        net.paired_layout_scales.copy_(value)
    else:
        net.register_buffer("paired_layout_scales", value.clone())

def fit(rows):
    """Fit the reward gain after deducting the observed fee difference."""
    x = np.stack([r["features"] for r in rows])
    y = np.asarray([r["measured"] - r["fee_gain"] for r in rows])
    scales = np.sqrt(np.mean(x * x, axis=0))
    scales = np.where(scales > np.finfo(float).eps, scales, 1.)
    x = x / scales
    coefficients = np.linalg.solve(x.T @ x + RIDGE * np.eye(x.shape[1]), x.T @ y)
    return scales, coefficients


@torch.no_grad()
def install(agent, scales, coefficients):
    """Put both Q networks on the fitted feature scale without changing their value encoders."""
    coeff = torch.as_tensor(coefficients, dtype=agent.online.correction.dtype,
                            device=agent.online.correction.device)
    if coeff.shape != (len(FEATURES),) or not torch.isfinite(coeff).all():
        raise ValueError("Invalid timing coefficients")
    if not hasattr(agent, "system_credit"):
        raise ValueError("Expected a system-reward timing learner")
    for net in (agent.online, agent.target):
        enable(net, scales)
        net.correction.copy_(coeff)
    agent.optimizer.state.pop(agent.online.correction, None)
