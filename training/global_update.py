"""Single-pass global policy gradients with independent robust updates."""
from time import perf_counter

import numpy as np
import torch
from torch.nn.utils import parameters_to_vector

from agents.deployment.global_graph import ConditionalActor, PeriodCost, replay
from agents.deployment.global_mask import GlobalMask, ROWS, HOSTS

SCALE = 880200.


def targets(block, j, successor):
    """Return one/two observed costs and censor flags. Never read across resets."""
    s = block[j]
    y = [(s["cost"], s["missing"])]
    if s["period"] == 168:
        return y
    if s["failed"]:
        y.append((s["cost"], True))
    elif j + 1 < len(block):
        nxt = block[j+1]
        if nxt["seed"] != s["seed"] or nxt["period"] != s["period"] + 1:
            raise RuntimeError("non-contiguous cost window")
        y.append((s["cost"] + nxt["cost"], nxt["missing"]))
    else:
        if successor is None:
            raise RuntimeError("missing boundary estimate")
        y.append((s["cost"] + successor, False))
    return y


def feedback(prediction, labels):
    costs = prediction.new_tensor([value for value, _ in labels])
    partial = torch.tensor([flag for _, flag in labels])
    diff = prediction[:, :len(labels)] - costs
    error = torch.where(partial, diff.clamp_max(0), diff)
    return error[:, -1].detach(), .5 * error.square().mean()


def robust(rows):
    """Lane clipping, then an alignment check BEFORE Adam. Use FP64 for norms."""
    rows = rows.double()
    if not torch.isfinite(rows).all():
        raise FloatingPointError("nonfinite lane gradient")
    lengths = rows.norm(dim=1)
    g = rows.mean(0)
    cap = lengths.max()
    if (lengths > 0).sum() >= 4 and 4*cap > lengths.sum():
        # For m=1,2,3 saturated contributors solve (4-m)t=sum(other lengths).
        ranked = lengths.sort(descending=True).values
        for m in range(1, 4):
            cap = ranked[m:].sum() / (4-m)
            if cap >= ranked[m]:
                break
    weights = (cap / lengths.clamp_min(1e-100)).clamp_max(1)
    adjusted = (weights[:, None] * rows).mean(0)
    dot = adjusted @ g
    fallback = bool(dot <= 0)
    if fallback:
        result = g * (weights @ lengths) / lengths.sum().clamp_min(1e-100)
    else:
        result = adjusted * (g.norm()/adjusted.norm()).clamp_max(1)
    return result, dict(raw_norm=g.norm().item(), norm=result.norm().item(),
                        lane_norms=lengths.tolist(), weights=weights.tolist(),
                        fallback=fallback, alignment=float(result @ g))


@torch.no_grad()
def successor_cost(critic, catalog, step):
    if step["failed"] or step["period"] == 168:
        return None
    obs, frame = step["successor"]
    mask, _ = GlobalMask(catalog, frame)(np.zeros((ROWS, HOSTS), np.uint8))
    empty = torch.zeros(1, ROWS, HOSTS)
    values = critic(critic.prepare(obs, frame), empty, torch.from_numpy(mask[None]),
                    (168-step["period"])/168)
    return float(values[0, 0])


def flat_grad(net):
    return torch.cat([p.grad.detach().flatten() for p in net.parameters()])


def norm_of(module):
    return float(flat_grad(module).norm())


def apply_update(net, opt, rows, bound):
    params = list(net.parameters())
    matrix = torch.stack(rows)
    vector, stats = robust(matrix)
    opt.zero_grad(set_to_none=True)
    if stats["norm"] == 0:
        stats.update(skipped=True, displacement=0.)
        return stats
    pos = 0
    for p in params:
        p.grad = vector[pos:pos+p.numel()].view_as(p).to(p.dtype)
        pos += p.numel()
    if isinstance(net, ConditionalActor):
        heads = {"stage": net.stage_score, "host": net.host_score, "stop": net.stop}
    elif hasattr(net, "score"):
        heads = {"score": net.score, "stop": net.stop}
    else:
        heads = {"cost": net.value}
    stats["head_norms"] = {key: norm_of(head) for key, head in heads.items()}
    stats["graph_norm"] = norm_of(net.graph)
    torch.nn.utils.clip_grad_norm_(params, bound, error_if_nonfinite=True)
    before = parameters_to_vector(params).detach()
    opt.step()
    change = parameters_to_vector(params).detach() - before
    if not torch.isfinite(change).all():
        raise FloatingPointError("invalid Adam update")
    stats.update(skipped=False, displacement=float(change.norm()),
                 lane_support=(-matrix @ change).tolist(), adam_support=float(-vector @ change.double()))
    return stats


def policy_metrics(blocks):
    """Graph-weighted means. Missing choice sets never masquerade as uniform."""
    policies = [s["path"]["stats"]["policy"] for block in blocks for s in block]
    result = {}
    for phase in ("before", "covered"):
        for factor in ("stage", "host"):
            rows = [p[phase][factor] for p in policies if p[phase][factor]["choices"]]
            result[f"{phase}_{factor}"] = dict(
                graphs=len(rows), choices=sum(r["choices"] for r in rows),
                tv=float(np.mean([r["tv"] for r in rows])) if rows else None,
                gap=float(np.mean([r["gap"] for r in rows])) if rows else None)
    result["mean_free_gib"] = np.mean([p["free_gib"] for p in policies], axis=0).tolist()
    result["mean_stage_counts"] = np.mean([p["stage_counts"] for p in policies], axis=0).tolist()
    return result


def update(actor, critic, opts, catalog, blocks, version, bound):
    start = perf_counter()
    if len(blocks) != 8 or any(len(b) != 4 for b in blocks):
        raise RuntimeError("partial training batch")
    actor_rows, critic_rows, records = [], [], []
    single = isinstance(critic, PeriodCost)
    if single != isinstance(actor, ConditionalActor):
        raise ValueError("incompatible actor and critic")
    for i, block in enumerate(blocks):
        actor.zero_grad(set_to_none=True)
        critic.zero_grad(set_to_none=True)
        boot = None if single else successor_cost(critic, catalog, block[-1])
        for j, s in enumerate(block):
            if s["version"] != version:
                raise RuntimeError("policy version mismatch")
            labels = [(s["cost"], s["missing"])] if single else targets(block, j, boot)
            obs, frame = s["observation"], s["frame"]
            x, mask, lp, error = replay(actor, catalog, obs, frame, s["path"])
            pred = critic(critic.prepare(obs, frame), x, mask, (169-s["period"])/168)
            advantage, loss = feedback(pred, labels)
            # Adam minimizes. Sum score terms over the path, not per prefix.
            (-lp.dot(advantage.double()) / 4).backward()
            (loss / 4).backward()
            records.append(dict(lane=i, seed=s["seed"], period=s["period"], targets=labels,
                                boot=boot if j == 3 else None, replay_error=float(error),
                                empty_costs=pred[0].detach().tolist(), loss=loss.item(),
                                advantage=advantage.mean().item(),
                                zero_fraction=(advantage == 0).float().mean().item()))
            if single:
                cover = s["path"]["stats"]["coverage"]
                records[-1].update(coverage_cost=pred[cover, 0].item(),
                                   terminal_cost=pred[-1, 0].item(),
                                   pre_coverage_advantage=advantage[:cover].mean().item(),
                                   covered_advantage=advantage[cover:].mean().item())
        actor_rows.append(flat_grad(actor))
        critic_rows.append(flat_grad(critic))
    a = apply_update(actor, opts[0], actor_rows, bound)
    c = apply_update(critic, opts[1], critic_rows, bound)
    extra = {"policy": policy_metrics(blocks)} if single else {}
    return dict(actor=a, critic=c, samples=records, update_s=perf_counter()-start, **extra,
                mean_reward=-float(np.mean([s["cost"] for block in blocks for s in block])),
                mean_replicas=float(np.mean([s["path"]["layout"].sum() for block in blocks for s in block])),
                failures=sum(int(s["failed"]) for block in blocks for s in block))
