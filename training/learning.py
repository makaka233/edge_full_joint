"""Graph actor-critic with online eligibility traces across optimizer boundaries."""
import math

import numpy as np
import torch
from torch.nn import functional as F

AREA_LIMIT = 4_436_208_000.0  # native RiskClock, request-seconds


def reward(delta, stopped):
    """One period's new residence, including settlement for the final action."""
    if not math.isfinite(delta) or delta < 0:
        raise ValueError("invalid residence increment")
    # Undiscounted episode sum: -observed residence / B - 1{risk}.
    # Every settled episode stays above -1. No counterfactual completion time.
    return -delta/AREA_LIMIT - float(bool(stopped))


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
    baseline = torch.stack([d.baselines for d in decisions])
    local = returns[...,None,None] - baseline.detach()
    coverage = torch.stack([d.coverage for d in decisions])
    rows = torch.stack([torch.stack([d.counts,d.locations],-1) for d in decisions])
    policy = -(coverage*adv + (rows*local).sum((-1,-2))).mean()
    critic = F.mse_loss(values, returns) + F.mse_loss(baseline,returns[...,None,None].expand_as(baseline))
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
                # Preserve gradients on the worst observed resource even when
                # the other 103 links have very little traffic.
                hot = actual[:,sl].argmax(1,keepdim=True)
                peak_error = residual.gather(1,hot)
                losses.append(peak_error.square().mean())
                metrics[resource+"_peak_mae"] = float(peak_error.detach().abs().mean())
                metrics[resource+"_shared_mae"] = float(residual.detach().abs().mean())
        else:
            error = predicted.log1p()-actual.log1p()
            losses.append((error.square().sum(-1)/(1+(actual > 0).sum(-1))).mean())
            metrics[name+"_mae"] = float((predicted.detach()-actual).abs().mean())
    return sum(losses), metrics


class Eligibility:
    """Actor score traces for continuing lanes, stored without autograd graphs.

    The previous update already used its own bootstrap. Add only the lambda
    correction, never replay the original reward or a replacement episode.
    """
    def __init__(self, model):
        self.params = tuple(p for k,p in model.named_parameters()
                            if not k.startswith(('critic.', 'traffic.', 'number_value.', 'location_value.')))
        self.traces = {}

    def accumulate(self, decisions, steps, adv, bootstrap, decay, final=False):
        targets = adv[0]+decisions[0].value.detach()
        count = len(self.traces)
        corrections = []
        for i,(seed,period,old,trace) in self.traces.items():
            first = steps[0][i]
            if (first["seed"],first["period"]) != (seed,period+1):
                raise ArithmeticError("credit crossed an episode reset")
            change = decay*(float(targets[i])-old)
            corrections.append((change,trace))
            first["previous_advantage_delta"] = change

        following = {}
        if not final:
            scores = torch.stack([d.logp for d in decisions])
            for lane,r in enumerate(steps[-1]):
                if r["terminal"]:
                    continue
                start = max([0]+[t+1 for t,step in enumerate(steps) if step[lane]["terminal"]])
                length = len(steps)-start
                powers = scores.new_tensor([decay**j for j in reversed(range(length))])
                logp = (scores[start:,lane]*powers).sum()/scores.numel()
                grads = torch.autograd.grad(logp,self.params,retain_graph=True,allow_unused=True)
                if not start and lane in self.traces:
                    previous = self.traces[lane][3]
                    grads = tuple(g + h*decay**length if h is not None else g
                                  for g,h in zip(grads,previous,strict=True))
                following[lane]=(r["seed"],r["period"],float(bootstrap[lane]),grads)
        self.traces = following
        return corrections, count

    def apply(self, corrections):
        for change,trace in corrections:
            for p,g in zip(self.params,trace,strict=True):
                if g is not None:
                    p.grad.add_(g,alpha=-change)


def update(model, optimizer, transitions, next_states, config, *, eligibility=None, final=False, next_clock=None):
    decisions, measurements = zip(*transitions)
    rewards = torch.tensor([[s["reward"] for s in step] for step in measurements])
    done = torch.tensor([[s["terminal"] for s in step] for step in measurements])
    with torch.no_grad():
        _, bootstrap = model(next_states,next_clock)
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
    if eligibility is not None:
        corrections, count = eligibility.accumulate(decisions,measurements,advantage,bootstrap,
                                                    config["gamma"]*config["gae_lambda"],final)
        auxiliary.update(cross_batch=count,mean_abs_correction=sum(abs(c) for c,_ in corrections)/max(count,1))
    loss.backward()
    if eligibility is not None:
        eligibility.apply(corrections)
    groups = {}
    heads = ["anchor", "quantity", "location", "network", "chain", "temporal", "critic", "mix", "query", "attend", "global_attention"]
    for name in heads + (["control", "traffic"] if model.flow_enabled else []):
        grads = [p.grad.detach().square().sum() for p in getattr(model, name).parameters()
                 if p.grad is not None]
        groups[name] = math.sqrt(float(sum(grads)))
    baseline_names = ("critic.", "number_value.", "location_value.")
    policy = [p for k,p in model.named_parameters() if not k.startswith(("traffic.",*baseline_names))]
    baseline = [p for k,p in model.named_parameters() if k.startswith(baseline_names)]
    auxiliary["critic_grad"] = float(torch.nn.utils.clip_grad_norm_(
        baseline,config["max_grad_norm"],error_if_nonfinite=True))
    norm = torch.nn.utils.clip_grad_norm_(policy, config["max_grad_norm"], error_if_nonfinite=True)
    if model.flow_enabled:
        torch.nn.utils.clip_grad_norm_(model.traffic.parameters(), config["max_grad_norm"],
                                      error_if_nonfinite=True)
    optimizer.step()
    if not all(torch.isfinite(p).all() for p in model.parameters()):
        raise ArithmeticError("invalid updated parameters")
    data = [row for step in measurements for row in step]
    copies = np.array([r["copies"] for r in data])
    available = np.array([r["support"] for r in data])
    auxiliary.update(single=float((copies==1).sum(1).mean()),
                         forced_single=float((available==1).sum(1).mean()),
                         support_mean=float(available.sum(1).mean()),
                         under_one=sum(not r["risk"] and r["delta"]<r["arrivals"] for r in data))
    return dict(**auxiliary, decisions=len(data),reward=float(rewards.mean()), value_loss=critic.item(), grad=float(norm),
                grad_by_head=groups, advantage_std=advantage.std(unbiased=False).item(),
                risk=sum(r["risk"] for r in data), settled=sum(r["settled"] for r in data),
                copies=sum(sum(r["copies"]) for r in data)/len(data),
                residence_s=sum(r["delta"] for r in data),
                arrivals=sum(r["arrivals"] for r in data))
