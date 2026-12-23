"""Actor-critic on parallel draws. The last action waits for its next physical outcome."""
from dataclasses import dataclass

import numpy as np
import torch
from torch.nn import functional as F

from agents.deployment.distribution import sample
from training.deployment_feedback import PERIODS

AREA_LIMIT = 4_436_208_000.


def feedback(delta, area, period, stopped):
    """Positive costs. Completed trajectories sum to true residence / AREA_LIMIT."""
    if not (0 <= delta <= area <= AREA_LIMIT*(1+1e-8) and 1 <= period <= PERIODS):
        raise ValueError("invalid residence increment or period")
    missing = (PERIODS+1-period)/PERIODS
    penalty = 1-area/AREA_LIMIT+missing if stopped else 0.
    return delta/AREA_LIMIT, penalty


@torch.no_grad()
def advantages(rewards, values, terminal, bootstrap, gamma, trace):
    """All inputs use time first. A terminal cuts both bootstrap and GAE."""
    if values.shape != rewards.shape or values.shape != terminal.shape or values.shape[1:] != bootstrap.shape:
        raise ValueError("incompatible transition axes")
    out = torch.empty_like(values)
    residual = torch.zeros_like(bootstrap)
    future = bootstrap
    for t in reversed(range(len(values))):
        discount = gamma * (~terminal[t]).float()
        delta = rewards[t] + discount*future - values[t]
        residual = delta + discount*trace*residual
        out[t] = residual
        future = values[t]
    return out


def forecast_loss(decisions):
    """Train only on the executed matrices, from the pre-action forecasts."""
    targets = [target for d in decisions for target in d.targets]
    truth = [torch.from_numpy(np.stack(a)).float() for a in zip(*targets)]
    losses, metrics = [], {}
    for name, actual in zip(("dispatch", "entries", "shared"), truth, strict=True):
        predicted = torch.cat([getattr(d.forecast, name) for d in decisions])
        if predicted.shape != actual.shape:
            raise ValueError("misaligned traffic targets")
        if name == "shared":
            for resource, sl in (("cpu", slice(0, 32)), ("link", slice(32, None))):
                residual = predicted[:, sl]-actual[:, sl]
                losses.append(residual.square().mean())
                metrics[resource+"_shared_mae"] = float(residual.detach().abs().mean())
        else:
            error = predicted.log1p()-actual.log1p()
            losses.append((error.square().sum(-1)/(1+(actual > 0).sum(-1))).mean())
            metrics[name+"_mae"] = float((predicted.detach()-actual).abs().mean())
    return sum(losses), metrics


@dataclass
class Pending:
    states: list
    choices: list
    rows: list
    logp: torch.Tensor


def restore_pending(model, pending, first):
    """Differentiate the previous draw once under current parameters, never resimulate it."""
    for row, after in zip(pending.rows, first, strict=True):
        same = row["seed"] == after["seed"]
        if same == row["terminal"] or after["period"] != (row["period"]+1 if same else 1):
            raise ArithmeticError("broken episode boundary")
    actions, prior = sample(model, pending.states, replay=pending.choices)
    for row, a in zip(pending.rows, actions, strict=True):
        if np.packbits(a.action).tobytes().hex() != row["packed"]:
            raise ArithmeticError("decision trace changed")
    ratio = (prior.logp.detach()-pending.logp).double()
    if not torch.isfinite(ratio).all():
        raise ArithmeticError("invalid importance ratio")
    return prior, ratio


def objective(decisions, rows, bootstrap, trace, previous_ratio, final):
    v = torch.stack([d.value for d in decisions])
    costs = torch.tensor([[r["costs"] for r in step] for step in rows])
    done = torch.tensor([[r["terminal"] for r in step] for step in rows])
    risk = torch.tensor([[float(r["risk"]) for r in step] for step in rows])
    adv = advantages(costs, v[..., :2], done[..., None].expand_as(costs),
                     bootstrap[..., :2], 1., trace)
    target = (adv+v[..., :2].detach())
    end = len(rows) if final else len(rows)-1
    if end < 1:
        raise ValueError("empty credit window")
    # A fixed scalar for the entire actor preserves relative linear residence
    # differences. Never normalize per trajectory, resource or decision.
    weights = torch.ones_like(risk[:end])
    if previous_ratio is not None:
        weights[0] = previous_ratio.clamp_max(0).exp().float()
    # Coverage conflicts need a variable number of parallel draws. Padded
    # entries never contribute to either the policy or the critic loss.
    lp = torch.nn.utils.rnn.pad_sequence([torch.cat(d.scores, 1).T for d in decisions[:end]],
                                        batch_first=True).transpose(1, 2)
    prefix = torch.nn.utils.rnn.pad_sequence(
        [torch.cat(d.baselines, 1).transpose(0, 1) for d in decisions[:end]],
        batch_first=True).transpose(1, 2)
    advantage = (target[:end, :, None]-prefix[..., :2].detach()).sum(-1)
    policy = ((lp*advantage).sum(-1)*weights).mean()
    def critic_loss(pred, y, stop):
        return (F.mse_loss(pred[..., :2], y.expand_as(pred[..., :2]))
                + F.binary_cross_entropy_with_logits(pred[..., 2], stop.expand_as(pred[..., 2])))
    active = lp.detach() < 0
    critic = critic_loss(v[:end], target[:end], risk[:end])
    if active.any():
        critic = critic + critic_loss(prefix[active],
                                      target[:end, :, None].expand_as(prefix[..., :2])[active],
                                      risk[:end, :, None].expand_as(lp)[active])
    diagnostics = dict(credited=int(weights.numel()), advantage_std=advantage.std(unbiased=False).item(),
                       risk_brier=float((v[:end, :, 2].detach().sigmoid()-risk[:end]).square().mean()),
                       deferred_weight=None if previous_ratio is None else weights[0].mean().item())
    return policy, critic, diagnostics


def update(model, optimizer, transitions, next_states, config, pending=None, final=False):
    decisions, steps = map(list, zip(*transitions))
    with torch.no_grad():
        _, bootstrap = model(next_states)
    optimizer.zero_grad(set_to_none=True)
    observed, report = forecast_loss(decisions)
    deferred = None if final else Pending(decisions[-1].states, decisions[-1].choices,
                                           steps[-1], decisions[-1].logp.detach())
    data = [row for step in steps for row in step]
    ratio = None
    if pending is not None:
        prior, ratio = restore_pending(model, pending, steps[0])
        decisions.insert(0, prior)
        steps.insert(0, pending.rows)
    policy, critic, stats = objective(decisions, steps, bootstrap, config["gae_lambda"], ratio, final)
    loss = policy + config["value_weight"]*critic + observed
    if not torch.isfinite(loss):
        raise ArithmeticError("nonfinite loss")
    loss.backward()
    groups = {}
    for name in ("quantity", "location", "cover", "interactions", "network", "chain",
                 "temporal", "critic", "prefix", "traffic"):
        grads = [p.grad.square().sum() for p in getattr(model, name).parameters() if p.grad is not None]
        groups[name] = float(sum(grads)**.5)
    normal = [p for k, p in model.named_parameters()
              if not k.startswith(("traffic.", "prefix.", "critic."))]
    def clip(params):
        return float(torch.nn.utils.clip_grad_norm_(params, config["max_grad_norm"], error_if_nonfinite=True))
    norm = clip(normal)
    clip([*model.critic.parameters(), *model.prefix.parameters()])
    clip(model.traffic.parameters())
    optimizer.step()
    if not all(torch.isfinite(p).all() for p in model.parameters()):
        raise ArithmeticError("nonfinite weights")
    metrics = dict(**stats, traffic=report, traffic_loss=observed.item(),
                   reward=sum(r["reward"] for r in data)/len(data),
                   value_loss=critic.item(), grad=norm, grad_by_head=groups,
                   risk=sum(r["risk"] for r in data), settled=sum(r["settled"] for r in data),
                   copies=sum(sum(r["copies"]) for r in data)/len(data),
                   single=sum(r["copies"].count(1) for r in data)/len(data),
                   missing=sum(r["missing"] for r in data)/len(data),
                   conflicts=sum(r["conflicts"] for r in data),
                   residence_s=sum(r["delta"] for r in data), arrivals=sum(r["arrivals"] for r in data))
    return metrics, deferred
