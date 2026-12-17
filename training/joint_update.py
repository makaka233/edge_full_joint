"""Two-week ratio objectives for Agent-D. No rollout or policy changes during replay."""
import math

import torch

from agents.deployment.observation import encode, resources
from agents.deployment.policy import Decision, feedback_probabilities, path_log_prob
from .a2c import cost_targets


def pooled_reference(lanes):
    if not all(l.report.done and l.report.pending == 0 for l in lanes):
        raise ValueError("reference requires settled lanes")
    count = sum(l.report.arrived for l in lanes)
    if count <= 0:
        raise ValueError("undefined reference")
    return math.fsum(l.report.delay for l in lanes) / count


def coefficients(lanes, reference, scale):
    if reference is not None:
        return [(reference, 1.)] * len(lanes)
    if len(lanes) < 2:
        raise ValueError("the first group requires independent lanes")
    result = []
    for i in range(len(lanes)):
        others = lanes[:i] + lanes[i+1:]
        weight = sum(l.report.arrived for l in others) / len(others) / scale
        result.append((pooled_reference(others), weight))
    return result


@torch.no_grad()
def make_batch(model, lanes, reference, scale, horizon):
    """Equations (17)-(21). First-group values only exist after settlement."""
    examples, bootstrap = [], []
    factors = coefficients(lanes, reference, scale)
    for lane, (lam, weight) in zip(lanes, factors):
        if lane.report.done:
            v = 0.
        else:
            remaining = 1. - lane.report.time / (horizon * 7200)
            if remaining <= 0 or lane.boundary is None:
                raise ValueError("cannot truncate unsettled tail")
            _, value = model(encode(*lane.boundary), resources(lane.frame), remaining, lam)
            v = value.item()
        bootstrap.append(v)
        costs = [s["cost"] - lam*s["arrivals"]/scale for s in lane.steps]
        for step, target in zip(lane.steps, cost_targets(costs, v)):
            if step["tail"] or step["reference"] != reference:
                raise ValueError("unexpected action or reference")
            examples.append((step, lam, weight, target))
    return examples, bootstrap, factors


def accumulate(model, examples, critic_weight, block):
    """Use the full fixed action count for every block, then clip and step only once."""
    count = len(examples)
    actor_total = critic_total = 0.
    saturated = free = 0
    values, targets, advantages = [], [], []
    for start in range(0, count, block):
        actor_terms, critic_terms = [], []
        for step, lam, weight, target in examples[start:start+block]:
            frame = resources(step["frame"])
            scores, v = model(encode(*step["observation"]), frame, step["remaining"], lam)
            decision = Decision(**step["decision"])
            lp = path_log_prob(scores, decision, frame.feedback_cpu)
            if lp.item() != step["log_prob"] or (step["value"] is not None and
                                                  v.item() != step["value"]):
                raise RuntimeError("joint on-policy replay mismatch")
            with torch.no_grad():
                q, _ = feedback_probabilities(scores, decision, frame.feedback_cpu)
                free += q.numel()
                saturated += ((q == 0) | (q == 1)).sum().item()
            error = v.double() - target
            advantage = weight * error.detach()
            actor_terms.append(-advantage * lp)
            critic_terms.append(.5 * error.square())
            values.append(v.item())
            targets.append(target)
            advantages.append(advantage.item())
        actor = torch.stack(actor_terms).sum() / count
        critic = torch.stack(critic_terms).sum() / count
        loss = actor + critic_weight * critic
        if not torch.isfinite(loss):
            raise ArithmeticError("non-finite joint loss")
        loss.backward()
        actor_total += actor.item()
        critic_total += critic.item()
    return dict(steps=count, actor_loss=actor_total, critic_loss=critic_total,
                estimates=values, targets=targets, free=free, saturated=saturated,
                advantage_rms=math.sqrt(math.fsum(x*x for x in advantages)/count))


def update_joint(model, optimizer, lanes, cfg, reference):
    batch, bootstrap, factors = make_batch(model, lanes, reference, cfg["cost_scale"],
                                           cfg["window_periods"])
    if len(batch) != cfg["regular_decisions"]:
        raise RuntimeError("wrong number of scored decisions")
    optimizer.zero_grad(set_to_none=True)
    metrics = accumulate(model, batch, cfg["critic_weight"], cfg["block_size"])
    norm = torch.nn.utils.clip_grad_norm_(model.parameters(), cfg["max_grad_norm"],
                                         error_if_nonfinite=True)
    optimizer.step()
    return dict(metrics, bootstrap=bootstrap, reference=reference, coefficients=factors,
                gradient_norm=norm.item())
