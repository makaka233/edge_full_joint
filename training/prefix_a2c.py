"""Synchronous short-segment updates on the actual feasible deployment paths."""
from time import perf_counter

import numpy as np
import torch

from agents.deployment.observation import encode, resources
from .path_update import norm, path_ratio


def references(history, totals):
    """Pairs are unscaled area in request-seconds and accepted request count."""
    def pooled(rows):
        area, count = map(sum, zip(*rows))
        if count <= 0 or area < 0 or not np.isfinite(area):
            raise ValueError("undefined reference delay")
        return area/count

    if history:
        return np.full(len(totals), pooled(history))
    return np.array([pooled(totals[:i]+totals[i+1:]) for i in range(len(totals))])


def cost_gae(cost, values, bootstrap, mix):
    """All inputs are from the frozen collection policy. Time runs along axis 1."""
    successor = torch.cat((values[:, 1:], bootstrap[:, None]), dim=1)
    residual = cost + successor - values
    z = residual.clone()
    for t in range(z.shape[1]-2, -1, -1):
        z[:, t] += mix*z[:, t+1]
    return -z, values+z


@torch.no_grad()
def targets(model, lanes, cfg, history):
    size = cfg["steps_per_env"]
    scale = cfg["cost_scale"]
    blocks = [l.steps[-size:] for l in lanes]
    terminal = all(l.report.done for l in lanes)
    if (any(len(b) != size for b in blocks)
            or any(l.report.done != terminal for l in lanes)
            or any(s["tail"] for b in blocks for s in b)):
        raise ValueError("incomplete collection or unexpected tail action")
    area = np.array([[s["cost"]*scale for s in b] for b in blocks])
    counts = np.array([[s["arrivals"] for s in b] for b in blocks], dtype=np.int64)
    totals = list(zip(area.sum(1).tolist(), counts.sum(1).tolist()))
    ref = references(history, totals)
    features = np.array([[np.append(s["global_h"], [s["remaining"], rho]) for s in b]
                         for b, rho in zip(blocks, ref)])
    x = torch.tensor(features, dtype=torch.float32)
    values = model.critic(x).squeeze(-1).double()
    bootstrap = torch.zeros_like(values[:, 0])
    if not terminal:
        # Do not draw a new deployment or consume any random numbers here.
        end = []
        for lane, rho in zip(lanes, ref):
            h = model.graph_features(encode(*lane.boundary), resources(lane.frame))[4]
            remaining = 1-lane.report.time/(7200*cfg["window_periods"])
            if not 0 < remaining < 1:
                raise ValueError("invalid nonterminal boundary")
            end.append(torch.cat((h, h.new_tensor([remaining, rho]))))
        bootstrap = model.critic(torch.stack(end)).flatten().double()
    cost = torch.from_numpy((area-ref[:, None]*counts)/scale)
    advantage, target = cost_gae(cost, values, bootstrap, cfg["gae_lambda"])
    if not torch.isfinite(target).all() or not torch.isfinite(advantage).all():
        raise FloatingPointError("invalid GAE target")
    stats = dict(reference_s=ref.tolist(), history_size=len(history), terminal=terminal,
                 area_s=float(area.sum()), arrived=int(counts.sum()),
                 boundary_values=bootstrap.tolist(), values=values.tolist(),
                 advantages=advantage.tolist(), rewards=(-cost).tolist(),
                 mean_reward=float(-cost.mean()), advantage_std=float(advantage.std()),
                 old_rmse=float(advantage.square().mean().sqrt()),
                 zero_rmse=float(target.square().mean().sqrt()))
    steps = [s for block in blocks for s in block]
    return steps, x, target, advantage.flatten(), stats


def update_segment(model, opts, lanes, cfg, history, index):
    start = perf_counter()
    steps, x, target, advantage, stats = targets(model, lanes, cfg, history)
    if any(s["policy_version"] != index-1 for s in steps):
        raise ValueError("segment contains stale actions")
    n, block = len(steps), cfg["block_size"]
    actor, critic = [opt.param_groups[0]["params"] for opt in opts]
    heads = [*model.continue_head[-1].parameters(), model.stage_head[-1].weight]
    upstream = [p for p in actor if all(p is not h for h in heads)]
    for opt in opts:
        opt.zero_grad(set_to_none=True)
    error = 0.
    for first in range(0, n, block):
        part = steps[first:first+block]
        # Subtracting the recorded log probability is a constant shift of the A2C loss.
        delta = torch.stack([path_ratio(model, s) for s in part])
        if not torch.isfinite(delta).all() or delta.abs().max().item() > 2e-5:
            raise RuntimeError("path replay failed before A2C update")
        error = max(error, delta.abs().max().item())
        loss = -(delta*advantage[first:first+len(part)]).sum()/n
        loss.backward()
    prediction = model.critic(x).squeeze(-1).double()
    value_loss = .5*(prediction-target).square().mean()
    value_loss.backward()
    stats.update(index=index, n=n, replay_error=error, critic_loss=value_loss.item(),
                 stage_grad=norm(model.stage_head[-1].parameters()),
                 continue_grad=norm(model.continue_head[-1].parameters()),
                 upstream_grad=norm(upstream))
    for key, opt, params in zip(("actor", "critic"), opts, (actor, critic)):
        grad = torch.nn.utils.clip_grad_norm_(params, cfg["max_grad_norm"],
                                              error_if_nonfinite=True)
        before = torch.nn.utils.parameters_to_vector(params).detach()
        opt.step()
        change = torch.nn.utils.parameters_to_vector(params).detach()-before
        if not torch.isfinite(change).all():
            raise FloatingPointError("non-finite weights")
        stats[key+"_grad"] = grad.item()
        stats[key+"_change"] = change.norm().item()
    history.append((stats["area_s"], stats["arrived"]))
    del history[:-cfg["reference_segments"]]
    stats["seconds"] = perf_counter()-start
    print(f"update={index} actor={stats['actor_grad']:.6g} critic={stats['critic_grad']:.6g} "
          f"reward={stats['mean_reward']:.6g} advantage_sd={stats['advantage_std']:.6g}",
          flush=True)
    return stats
