"""One synchronized update from contiguous on-policy segments."""
import torch

from agents.deployment.observation import encode
from agents.deployment.policy import Decision, path_log_prob


def cost_targets(costs, bootstrap):
    """Gamma=1. Only a truly settled window has zero continuation."""
    result = []
    total = bootstrap
    for cost in reversed(costs):
        total = cost + total
        result.append(total)
    return result[::-1]


def ratio_targets(segments, scale):
    """Leave out the entire current lane, including its tail, from coefficients.

    Each recorded cost is a raw area increment divided by scale. Both
    coefficients use totals, whereas the return uses only future increments.
    """
    if len(segments) < 2 or scale <= 0:
        raise ValueError("expected at least two independent lanes and a positive scale")
    totals = []
    for steps, boundary in segments:
        if boundary is not None or not steps or not steps[-1]["report"]["done"]:
            raise ValueError("ratio training needs complete on-policy windows")
        report = steps[-1]["report"]
        if report["pending"] or report["arrived"] <= 0:
            raise ValueError("invalid settled cohort")
        totals.append((report["delay"]/scale, report["arrived"]/scale))
    targets = []
    for i, (steps, _) in enumerate(segments):
        others = totals[:i]+totals[i+1:]
        delay = sum(d for d, _ in others)/len(others)
        count = sum(n for _, n in others)/len(others)
        costs = [count*s["cost"]-delay*(s["arrivals"]/scale) for s in steps]
        targets.extend(cost_targets(costs, 0.))
    return targets


def peer_advantage(residuals, lengths):
    """Subtract the other lanes' mean at the same decision index.

    A settled lane contributes zero at all later indices. Keep the denominator
    fixed, including when only one lane still has an action.
    """
    if len(lengths) < 2 or min(lengths) < 1:
        raise ValueError("peer correction requires independent nonempty lanes")
    rows = residuals.detach().split(lengths)
    padded = torch.nn.utils.rnn.pad_sequence(rows, batch_first=True)
    others = (padded.double().sum(0) - padded.double()) / (len(rows) - 1)
    return torch.cat([row - mean[:len(row)].to(row) for row, mean in zip(rows, others)])


def losses(values, targets, log_probs, lengths=None, normalizer=None):
    advantage = (values - targets).detach()
    if lengths is None:
        # For complete ratio trajectories the number of tail decisions is
        # random. Normalize by the fixed count of regular decisions only.
        actor = -(advantage * log_probs).sum() / (normalizer or len(values))
    else:
        # Fixed number of regular decisions avoids weighting batches by tail length.
        actor = -(peer_advantage(advantage, lengths) * log_probs).sum() / normalizer
    critic = 0.5 * (values - targets).square().mean()
    return actor, critic


def update(model, optimizer, segments, config):
    targets, values, log_probs, bootstraps = [], [], [], []
    ratio = config.get("ratio_mc", False)
    if ratio:
        if config.get("peer_baseline"):
            raise ValueError("peer residuals are not independent for ratio targets")
        targets = ratio_targets(segments, config["cost_scale"])
    for steps, boundary in segments:
        with torch.no_grad():
            bootstrap = 0. if boundary is None else model(encode(*boundary))[1].item()
        bootstraps.append(bootstrap)
        if not ratio:
            targets.extend(cost_targets([s["cost"] for s in steps], bootstrap))
        for step in steps:
            scores, value = model(encode(*step["observation"]), step.get("remaining", 1.))
            log_prob = path_log_prob(scores, Decision(**step["decision"]), model.feedback_cpu)
            if value.item() != step["value"] or log_prob.item() != step["log_prob"]:
                raise RuntimeError("on-policy replay mismatch")
            values.append(value)
            log_probs.append(log_prob)

    values = torch.stack(values)
    targets = values.new_tensor(targets)
    lengths = [len(steps) for steps, _ in segments] if config.get("peer_baseline") else None
    actor, critic = losses(values, targets, torch.stack(log_probs), lengths,
                           config.get("regular_decisions"))
    loss = actor + config["critic_weight"] * critic
    if not torch.isfinite(loss):
        raise ArithmeticError("non-finite training loss")
    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    before = {k: p.detach().clone() for k, p in model.named_parameters()}
    gradients = torch.cat([p.grad.flatten() for p in model.parameters()])
    if not torch.isfinite(gradients).all():
        raise ArithmeticError("non-finite gradient")
    if "max_grad_norm" in config:
        torch.nn.utils.clip_grad_norm_(model.parameters(), config["max_grad_norm"],
                                       error_if_nonfinite=True)
    optimizer.step()
    change = {}
    for name, param in model.named_parameters():
        delta = (param.detach() - before[name]).abs().max().item()
        if not torch.isfinite(param).all():
            raise ArithmeticError(f"non-finite parameter: {name}")
        group = name.split(".")[0]
        change[group] = max(change.get(group, 0.), delta)
    return dict(steps=len(values), bootstrap=bootstraps, actor_loss=actor.item(),
                targets=targets.tolist(), estimates=values.detach().tolist(),
                critic_loss=critic.item(), loss=loss.item(), gradient_norm=gradients.norm().item(),
                max_abs_changes=change, average_cost_target=targets.mean().item())
