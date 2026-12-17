"""Frozen two-week returns and one stratified PPO pass over full layout paths."""
import numpy as np
import torch

from agents.deployment.observation import encode, resources
from .joint_update import coefficients, pooled_reference


def optimizers(model, cfg):
    actor = [p for name, p in model.named_parameters() if not name.startswith("critic.")]
    return (torch.optim.Adam(actor, lr=cfg["learning_rate"]),
            torch.optim.Adam(model.critic.parameters(), lr=cfg["critic_lr"]))


def batches(lanes, periods, stream):
    ids = np.stack([stream.permutation(periods) + i*periods for i in range(lanes)])
    return [part.flatten() for part in np.split(ids, 4, axis=1)]


@torch.no_grad()
def targets(model, lanes, scale, periods):
    features, targets, weights, factors = [], [], [], coefficients(lanes, None, scale)
    for lane, (reference, weight) in zip(lanes, factors):
        if len(lane.steps) != periods or lane.report.arrived != lane.report.completed:
            raise ValueError("incomplete group")
        increments = np.array([s["cost"] - reference*s["arrivals"]/scale for s in lane.steps])
        np.testing.assert_allclose(sum(s["cost"] for s in lane.steps)*scale,
                                   lane.report.delay, rtol=1e-11)
        if sum(s["arrivals"] for s in lane.steps) != lane.report.arrived:
            raise ValueError("incorrect acceptance count")
        returns = increments[::-1].cumsum()[::-1]
        for s, value in zip(lane.steps, returns):
            features.append(np.append(s["global_h"], [s["remaining"], reference]))
            targets.append(value)
            weights.append(weight)
    x = torch.tensor(np.asarray(features), dtype=torch.float32)
    cost = torch.tensor(targets, dtype=torch.float64)
    old = model.critic(x).flatten().double()
    advantage = (old-cost)*torch.tensor(weights, dtype=torch.float64)
    stats = dict(mean_ms=1000*pooled_reference(lanes), factors=factors,
                 mean_episode_reward=float(-cost[::periods].mean()),
                 episode_rewards=(-cost[::periods]).tolist(),
                 old_rmse=float((old-cost).square().mean().sqrt()),
                 zero_rmse=float(cost.square().mean().sqrt()),
                 advantage_std=float(advantage.std()),
                 max_log_replay_error=max(s["replay_error"] for l in lanes for s in l.steps))
    return x, cost, advantage, stats


def path_ratio(model, step):
    path = step["decision"]
    ctx = model.prepare(encode(*step["observation"]), resources(step["frame"]), path["order"])
    delta = model.replay(ctx, path).sum() - step["log_prob"]
    return delta


def surrogate(ratio, advantage, clip):
    return -torch.minimum(ratio * advantage, ratio.clamp(1-clip, 1+clip) * advantage)


def ratio_stats(delta, adv, clip):
    r = np.exp(delta)
    return dict(n=len(r), log_ratio=np.quantile(delta, [0, .05, .5, .95, 1]).tolist(),
                outside=float((np.abs(r-1) > clip).mean()),
                clipped=float((((r > 1+clip) & (adv > 0)) |
                               ((r < 1-clip) & (adv < 0))).mean()))


def norm(params):
    return float(sum(p.grad.square().sum() for p in params if p.grad is not None)**.5)


def update_group(model, opts, lanes, cfg, stream):
    periods, clip = cfg["window_periods"], cfg["clip"]
    x, cost, advantage, stats = targets(model, lanes, cfg["cost_scale"], periods)
    steps = [s for lane in lanes for s in lane.steps]
    actor, critic = [opt.param_groups[0]["params"] for opt in opts]
    heads = [*model.continue_head[-1].parameters(), *model.stage_head[-1].parameters()]
    upstream = [p for p in actor if all(p is not h for h in heads)]
    stats["updates"] = []
    for batch, ids in enumerate(batches(len(lanes), periods, stream)):
        for opt in opts:
            opt.zero_grad(set_to_none=True)
        logs, size = [], cfg["block_size"]
        for start in range(0, len(ids), size):
            part = ids[start:start+size]
            delta = torch.stack([path_ratio(model, steps[k]) for k in part])
            ratio = delta.exp()
            if not torch.isfinite(ratio).all() or (ratio <= 0).any():
                raise FloatingPointError("path probability ratio")
            if not batch and delta.abs().max().item() > 2e-5:
                raise RuntimeError("old-policy path could not be reproduced")
            loss = surrogate(ratio, advantage[part], clip).sum()/len(ids)
            loss.backward()
            logs.extend(delta.detach().tolist())
        prediction = model.critic(x[ids]).flatten().double()
        value_loss = .5 * (prediction-cost[ids]).square().mean()
        value_loss.backward()
        logs = np.asarray(logs)
        adv = advantage[ids].numpy()
        stats_batch = ratio_stats(logs, adv, clip)
        lengths = np.array([len(steps[k]["decision"]["actions"]) for k in ids])
        stats_batch["length_quartiles"] = [
            dict(length=[int(lengths[idx].min()), int(lengths[idx].max())],
                 **ratio_stats(logs[idx], adv[idx], clip))
            for idx in np.array_split(lengths.argsort(kind="stable"), 4) if len(idx)]
        stats_batch.update(head_grad=norm(heads), upstream_grad=norm(upstream),
                           critic_loss=value_loss.item())
        for key, opt, params in zip(("actor", "critic"), opts, (actor, critic)):
            grad = torch.nn.utils.clip_grad_norm_(params, cfg["max_grad_norm"],
                                                  error_if_nonfinite=True)
            before = torch.nn.utils.parameters_to_vector(params).detach()
            opt.step()
            change = torch.nn.utils.parameters_to_vector(params).detach() - before
            if not torch.isfinite(change).all():
                raise FloatingPointError("non-finite weights")
            stats_batch[key+"_grad"] = grad.item()
            stats_batch[key+"_change"] = change.norm().item()
        stats["updates"].append(stats_batch)
        print(f"batch={batch+1} actor={stats_batch['actor_grad']:.6g} "
              f"critic={stats_batch['critic_grad']:.6g} clipped={stats_batch['clipped']:.3%}",
              flush=True)
    return stats
