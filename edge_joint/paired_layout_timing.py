"""Layout statistics available to the native timing policy before taking its action."""
import torch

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
