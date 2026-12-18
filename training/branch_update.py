"""REBUILD47. Four-period scores, independent prediction and analytic correction."""
from time import perf_counter

import numpy as np
import torch

from agents.deployment.observation import encode, resources
from agents.deployment.prefix import END, branches
from agents.deployment.inference import live_check
from .path_update import norm
from .prefix_a2c import references


def segment_returns(blocks, history):
    area = np.array([[s["cost"] * 147873600 for s in b] for b in blocks])
    n = np.array([[s["arrivals"] for s in b] for b in blocks])
    rho = references(history, list(zip(area.sum(1).tolist(), n.sum(1).tolist())))
    rewards = (rho[:, None]*n - area) / 880200
    y = rewards[:, ::-1].cumsum(1)[:, ::-1]
    if y.shape != (8, 4) or not np.isfinite(y).all():
        raise ValueError("invalid returns")
    return area, n, rho, rewards, y


def validate_path(path, check):
    """Independently reconstruct the exact masks from the stored actions."""
    order, actions = path["order"], path["actions"]
    if sorted(order) != list(range(32)) or not 32 <= len(actions) <= 256:
        raise ValueError("invalid node order or path length")
    x = np.zeros((22, 32), np.uint8)
    covered = np.zeros(22, bool)
    missing = list(check.total)
    k = 0
    for rank, j in enumerate(order):
        room = check.capacities[j]
        future = tuple(sorted(check.capacities[v] for v in order[rank+1:]))
        while True:
            allowed = branches(check, room, future, missing, covered, x[:, j])
            if k >= len(actions) or not np.array_equal(allowed, path["mask"][k]):
                raise ValueError("wrong prefix mask")
            a = int(actions[k])
            k += 1
            if not 0 <= a <= END or not allowed[a]:
                raise ValueError("illegal addition or END")
            if a == END:
                break
            x[a, j] = 1
            if not covered[a]:
                covered[a] = True
                missing[check.kind[a]] -= 1
            room = tuple(p-q for p, q in zip(room, check.needs[a]))
    if k != len(actions) or not np.array_equal(x, path["layout"]):
        raise ValueError("layout does not match sampled path")
    check.validate(x)


def replay(model, step):
    path = step["decision"]
    ctx = model.prepare(encode(*step["observation"]), resources(step["frame"]), path["order"])
    j, prefix, mask, rows, actions = model.replay_inputs(path)
    u, c = model.prefix_features(ctx, j, prefix, mask)
    lp = model.distribution(ctx, j, mask, u, c)
    return lp, (u, c, ctx.global_h, mask), actions, ctx


def score_terms(lp, actions, predictions, target, horizon):
    """Unscaled ascent objective and separate supervised error for one matrix."""
    rows = torch.arange(len(actions))
    stochastic = torch.isfinite(lp).sum(1) > 1
    value = predictions.detach() * horizon
    logp = lp[rows, actions]
    residual = (logp * (target - value[rows, actions]))[stochastic].sum()
    correction = (lp.exp() * value).sum(1)[stochastic].sum()
    errors = (predictions[rows, actions] - target/horizon)[stochastic]
    return residual, correction, errors.square().sum(), logp.sum()*target


def frozen_error(lp, step, *, recheck_row=None):
    old = torch.from_numpy(step["decision"]["log_probs"])
    mask = torch.from_numpy(step["decision"]["mask"])
    if not torch.equal(torch.isfinite(lp), mask) or not torch.equal(torch.isfinite(old), mask):
        raise ValueError("probabilities and mask disagree")
    actions = torch.as_tensor(step["decision"]["actions"]).long()
    # Sampling uses one prefix at a time. Batched GEMM can round a rare
    # unchosen branch differently. Never replace the differentiable logits.
    mismatch = mask & ~torch.isclose(lp, old, atol=2e-6, rtol=0)
    for row in mismatch.any(1).nonzero().flatten().tolist():
        if recheck_row is None or mismatch[row, actions[row]]:
            raise ValueError("branch probability replay mismatch")
        single = recheck_row(row)
        if (not torch.equal(torch.isfinite(single), mask[row]) or
                not torch.allclose(single[mask[row]], old[row, mask[row]], atol=2e-6, rtol=0)):
            raise ValueError("branch probability replay mismatch")
    error = abs(float(lp[torch.arange(len(actions)), actions].sum()) - step["log_prob"])
    if not error <= 2e-5:
        raise ValueError("path probability replay mismatch")
    return error


@torch.no_grad()
def path_kl(model, blocks):
    totals = []
    for block in blocks:
        for step in block:
            path = step["decision"]
            mask = torch.from_numpy(path["mask"])
            old = torch.from_numpy(path["log_probs"])[mask]
            new = replay(model, step)[0][mask]
            totals.append(float((old.exp()*(old-new)).sum()))
    return float(np.mean(totals))


def step_optimizer(name, opt, cfg, stats):
    params = opt.param_groups[0]["params"]
    size = torch.nn.utils.clip_grad_norm_(params, cfg["max_grad_norm"], error_if_nonfinite=True)
    before = torch.nn.utils.parameters_to_vector(params).detach()
    opt.step()
    delta = torch.nn.utils.parameters_to_vector(params).detach()-before
    if not torch.isfinite(delta).all():
        raise FloatingPointError("non-finite parameters")
    stats[name+"_grad"] = size.item()
    stats[name+"_change"] = delta.norm().item()


def update_branch(model, predictor, opts, lanes, cfg, history, index, catalog):
    start = perf_counter()
    blocks = [l.steps[-4:] for l in lanes]
    if any(s["policy_version"] != index-1 or s["tail"] for b in blocks for s in b):
        raise ValueError("off-policy sample or extra settlement action")
    area, counts, rho, rewards, y = segment_returns(blocks, history)
    stats = dict(index=index, n=32, terminal=all(l.report.done for l in lanes),
                 history_size=len(history), reference_s=rho.tolist(),
                 area_s=float(area.sum()), arrived=int(counts.sum()), mean_reward=float(rewards.mean()),
                 rewards=rewards.tolist(), returns=y.tolist())
    for opt in opts:
        opt.zero_grad(set_to_none=True)
    params = list(model.parameters())
    maximum = 0.
    residual = correction = squared = location = 0.
    forced = predicted = free = ends = 0
    end_mass = 0.
    raw_grad, corrected_grad = [], []
    for i, block in enumerate(blocks):
        # One lane is the four-matrix microbatch. No optimizer step between lanes.
        terms = []
        for t, step in enumerate(block):
            validate_path(step["decision"], live_check(catalog, step["frame"]))
            lp, inputs, actions, ctx = replay(model, step)
            maximum = max(maximum, frozen_error(lp.detach(), step))
            v = predictor(*inputs, rho[i], 4-t, step["remaining"])
            terms.append(score_terms(lp, actions, v, y[i, t], 4-t))
            mask = inputs[-1]
            optional = mask[:, END] & mask[:, :END].any(1)
            free += int(optional.sum())
            ends += int(((actions == END) & optional).sum())
            end_mass += float(lp.detach()[optional, END].exp().sum())
            forced += int((mask.sum(1) == 1).sum())
            predicted += int((mask.sum(1) > 1).sum())
            fits = (resources(step["frame"]).nodes[:, None, 1:] >= model.stages_base[:, 6:]).all(2)
            location += float(ctx.location_score.detach()[fits].square().mean())
        res, add, err, plain = map(sum, zip(*terms))
        residual += res.item()
        correction += add.item()
        squared += err.item()
        # Compare gradients on these same actions. Only the corrected estimator is applied.
        for dest, objective, retain in ((raw_grad, plain, True),
                                        (corrected_grad, res+add, False)):
            g = torch.autograd.grad(-objective/(32*168), params, retain_graph=retain)
            dest.append(torch.nn.utils.parameters_to_vector(g).detach())
            if dest is corrected_grad:
                for param, grad in zip(params, g):
                    param.grad = grad if param.grad is None else param.grad + grad
        (err/(32*256)).backward()

    raw, corrected = torch.stack(raw_grad), torch.stack(corrected_grad)
    stats.update(replay_error=maximum, free_rows=free, forced_rows=forced, prediction_rows=predicted,
                 mean_end_prob=end_mass/max(free, 1), end_rate=ends/max(free, 1),
                 location_rms=(location/32)**.5, prediction_rmse=(squared/max(predicted, 1))**.5,
                 predictor_loss=squared/(32*256), residual_term=residual/(32*168),
                 correction_term=correction/(32*168),
                 plain_lane_variance=raw.var(0).sum().item(),
                 corrected_lane_variance=corrected.var(0).sum().item(),
                 lane_cosine=torch.cosine_similarity(raw, corrected, dim=1).tolist(),
                 graph_grad=norm(model.graph.parameters()), priority_grad=norm(model.demand.parameters()),
                 match_grad=norm(model.placement.parameters()), prefix_grad=norm(model.adjustment.parameters()))
    for opt in opts:
        if not all(p.grad is not None and torch.isfinite(p.grad).all()
                   for p in opt.param_groups[0]["params"]):
            raise FloatingPointError("missing or non-finite gradient")
    for key, opt in zip(("actor", "predictor"), opts, strict=True):
        step_optimizer(key, opt, cfg, stats)
    stats["path_kl"] = path_kl(model, blocks)
    stats["seconds"] = perf_counter()-start
    history.append((stats["area_s"], stats["arrived"]))
    del history[:-42]
    print(f"update={index} actor={stats['actor_grad']:.6g} predictor={stats['predictor_grad']:.6g} "
          f"kl={stats['path_kl']:.6g} reward={stats['mean_reward']:.6g}", flush=True)
    return stats
