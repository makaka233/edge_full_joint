"""Optional two-action initialization using existing causal T input features.

The prior is fixed after calibration. The original two trainable advantage
outputs learn a residual. No optimizer, network parameter name or action mask
is changed. Call attach_timing_prior after creating/restoring a learner.
"""
from types import MethodType
import math
import torch


def prior_gap(inputs, scale):
    """Approximate one-window Q(REDEPLOY)-Q(KEEP) in T's utility units."""
    if inputs.shape[-1] != 74:
        raise ValueError("Expected EXP116 timing input of width 74")
    cols = (0, 8, 9, 10, 15, 19, 26, 29, 39)
    coded = inputs[..., list(cols)]
    raw = coded.sign() * coded.abs().expm1()
    rate, switch, h_old, h_new, s_old, s_new, n_old, n_new, path_diff = raw.unbind(-1)
    window = scale["window_seconds"]
    old = torch.maximum(s_old, n_old)
    new = torch.maximum(s_new, n_new)
    delta_wait = (window / 2) * (torch.relu(new - 1) - torch.relu(old - 1))
    delta_path = (28 / 10) * path_diff
    cost = switch + h_new - h_old
    delay_sum = rate * window * (delta_wait + delta_path)
    return -cost / scale["C0"] - scale["lambda"] * delay_sum / scale["P0"]


def _calibration(agent, window_seconds):
    scales = agent.scales
    if scales.get("unsealed") or int(scales.get("source_steps", 0)) <= 0:
        raise ValueError("The timing prior requires costs and delays calibrated on training data")
    if any(not math.isfinite(float(scales[k])) or float(scales[k]) <= 0 for k in ("C0", "P0")):
        raise ValueError("Invalid timing utility calibration")
    if not math.isfinite(window_seconds) or window_seconds <= 0:
        raise ValueError("Invalid representative physical window")
    return dict(name="exp116_cpu_cost_one_window_v1", C0=float(scales["C0"]),
                P0=float(scales["P0"]), source_steps=int(scales["source_steps"]),
                window_seconds=float(window_seconds), **{"lambda": float(agent.lam)})


def attach_timing_prior(agent, *, initialize=None, window_seconds=24.0):
    """Attach from scratch or after L.restore(state); reattachment is idempotent.

    On a fresh T, initialize the action residual gap to zero. On a restored
    trained T containing timing_prior_spec, keep the learned gap intact.
    Scale, formula identity and original strength are checkpointed in T meta.
    """
    spec = _calibration(agent, window_seconds)
    saved = getattr(agent, "timing_prior_spec", None)
    if saved is not None:
        # The initialization remains fixed if the native T learner later adapts
        # its multiplier. Changes in utility then act through its learned Q.
        spec["lambda"] = saved["lambda"]
        if saved != spec:
            raise ValueError("Current prior does not match the restored checkpoint specification")
    if getattr(agent, "_timing_prior_hooks", None):
        return spec
    if initialize is None:
        initialize = saved is None
    if initialize and (saved is not None or agent.updates or agent.optimizer.state):
        raise ValueError("Residual initialization is only valid on a fresh timing learner")
    if not initialize and saved is None:
        raise ValueError("Cannot restore an unregistered prior")

    def add_prior(module, args, output):
        if not getattr(agent, "timing_prior_enabled", True):
            return output
        gap = prior_gap(args[0], spec)
        return output + torch.stack((-gap * .5, gap * .5), dim=-1)

    if initialize:
        with torch.no_grad():
            for net in (agent.online, agent.target):
                # The common component cancels in dueling Q; shared value and
                # encoder retain the exact random initialization.
                for tensor in (net.advantage.weight, net.advantage.bias):
                    common = tensor.mean(dim=0, keepdim=True)
                    tensor.copy_(common.expand_as(tensor))

    agent.timing_prior_spec = spec
    agent.timing_prior_enabled = getattr(agent, "timing_prior_enabled", True)
    agent._timing_prior_hooks = tuple(net.register_forward_hook(add_prior)
                                      for net in (agent.online, agent.target))
    original_state = agent.state

    def state_with_prior(self):
        result = original_state()
        result["meta"]["timing_prior_spec"] = dict(self.timing_prior_spec)
        result["meta"]["timing_prior_enabled"] = self.timing_prior_enabled
        return result

    agent.state = MethodType(state_with_prior, agent)
    return spec

def set_timing_prior_enabled(agent, enabled):
    """Toggle the fixed term for an ablation while preserving learned weights."""
    if not getattr(agent, "_timing_prior_hooks", None):
        raise ValueError("First attach or restore the optional prior")
    agent.timing_prior_enabled = bool(enabled)
