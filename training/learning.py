"""Synchronous on-policy actor-critic with truncated generalized advantage estimation."""
import math

import numpy as np
import torch
from torch.nn import functional as F

from training.deployment_feedback import NOMINAL


def reward(delta, stopped):
    """One period's new residence, including settlement for the final action."""
    if not math.isfinite(delta) or delta < 0:
        raise ValueError("invalid residence increment")
    return 0. if stopped else 1./(1. + delta/NOMINAL)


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


def objective(decisions, rewards, terminal, bootstrap, config):
    values = torch.stack([d.value for d in decisions])
    adv = advantages(rewards, values, terminal, bootstrap,
                     config["gamma"], config["gae_lambda"])
    returns = adv + values.detach()
    policy = -(torch.stack([d.logp for d in decisions])*adv).mean()
    critic = F.smooth_l1_loss(values, returns)
    return policy + config["value_weight"]*critic, adv, critic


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


def update(model, optimizer, transitions, next_states, config):
    decisions, measurements = zip(*transitions)
    rewards = torch.tensor([[s["reward"] for s in step] for step in measurements])
    done = torch.tensor([[s["terminal"] for s in step] for step in measurements])
    with torch.no_grad():
        _, bootstrap = model(next_states)
    optimizer.zero_grad(set_to_none=True)
    loss, advantage, critic = objective(decisions, rewards, done, bootstrap, config)
    auxiliary = {}
    if model.flow_enabled:
        observed, report = forecast_loss(decisions)
        loss = loss + observed
        auxiliary.update(traffic=report, traffic_loss=observed.detach().item())
        for decision, window, estimates in zip(decisions, measurements, advantage, strict=True):
            for item, value, estimate in zip(window, decision.value.detach().tolist(),
                                             estimates.tolist(), strict=True):
                item.update(value=value, advantage=estimate, value_target=value+estimate)
    if not torch.isfinite(loss):
        raise ArithmeticError("nonfinite loss")
    loss.backward()
    groups = {}
    heads = ["anchor", "quantity", "location", "network", "chain", "temporal", "critic"]
    for name in heads + (["control", "traffic"] if model.flow_enabled else []):
        grads = [p.grad.detach().square().sum() for p in getattr(model, name).parameters()
                 if p.grad is not None]
        groups[name] = math.sqrt(float(sum(grads)))
    policy = [p for k, p in model.named_parameters() if not k.startswith("traffic.")]
    norm = torch.nn.utils.clip_grad_norm_(policy, config["max_grad_norm"], error_if_nonfinite=True)
    if model.flow_enabled:
        torch.nn.utils.clip_grad_norm_(model.traffic.parameters(), config["max_grad_norm"],
                                      error_if_nonfinite=True)
    optimizer.step()
    data = [row for step in measurements for row in step]
    return dict(**auxiliary, reward=float(rewards.mean()), value_loss=critic.item(), grad=float(norm),
                grad_by_head=groups, advantage_std=advantage.std(unbiased=False).item(),
                risk=sum(r["risk"] for r in data), settled=sum(r["settled"] for r in data),
                copies=sum(sum(r["copies"]) for r in data)/len(data),
                residence_s=sum(r["delta"] for r in data),
                arrivals=sum(r["arrivals"] for r in data))
