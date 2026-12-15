"""One synchronized update from two contiguous on-policy segments."""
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


def losses(values, targets, log_probs):
    advantage = (values - targets).detach()
    actor = -(advantage * log_probs).mean()
    critic = 0.5 * (values - targets).square().mean()
    return actor, critic


def update(model, optimizer, segments, config):
    targets, values, log_probs, bootstraps = [], [], [], []
    for steps, boundary in segments:
        with torch.no_grad():
            bootstrap = 0. if boundary is None else model(encode(*boundary))[1].item()
        bootstraps.append(bootstrap)
        targets.extend(cost_targets([s["cost"] for s in steps], bootstrap))
        for step in steps:
            scores, value = model(encode(*step["observation"]))
            log_prob = path_log_prob(scores, Decision(**step["decision"]))
            if value.item() != step["value"] or log_prob.item() != step["log_prob"]:
                raise RuntimeError("on-policy replay mismatch")
            values.append(value)
            log_probs.append(log_prob)

    values = torch.stack(values)
    targets = values.new_tensor(targets)
    actor, critic = losses(values, targets, torch.stack(log_probs))
    loss = actor + config["critic_weight"] * critic
    if not torch.isfinite(loss):
        raise ArithmeticError("non-finite training loss")
    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    before = {k: p.detach().clone() for k, p in model.named_parameters()}
    gradients = torch.cat([p.grad.flatten() for p in model.parameters()])
    if not torch.isfinite(gradients).all():
        raise ArithmeticError("non-finite gradient")
    optimizer.step()
    change = {}
    for name, param in model.named_parameters():
        delta = (param.detach() - before[name]).abs().max().item()
        if not torch.isfinite(param).all():
            raise ArithmeticError(f"non-finite parameter: {name}")
        group = name.split(".")[0]
        change[group] = max(change.get(group, 0.), delta)
    return dict(steps=len(values), bootstrap=bootstraps, actor_loss=actor.item(),
                critic_loss=critic.item(), loss=loss.item(), gradient_norm=gradients.norm().item(),
                max_abs_changes=change, average_cost_target=targets.mean().item())
