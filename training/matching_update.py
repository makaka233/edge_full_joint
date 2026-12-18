"""REBUILD48 four-period updates. Traces contain unscaled, detached ascent scores."""
from time import perf_counter

import numpy as np
import torch

from agents.deployment.inference import live_check
from agents.deployment.observation import encode, resources
from .branch_update import frozen_error, replay, segment_returns, step_optimizer, validate_path
from .path_update import norm

PERIOD_SCALE = 880200
BLOCK = 4


def weighted_targets(rewards, decay):
    """For each t, sum only actual rewards up to this segment's end."""
    h = rewards.shape[1]
    delta = np.arange(h)[None, :] - np.arange(h)[:, None]
    weights = np.triu(decay ** np.maximum(delta, 0))
    return rewards @ weights.T, weights.sum(1)


def trace_step(previous, weighted_score, rho, counts, areas, decay):
    """previous=(E,F) before the segment. The first new feedback has lag one."""
    e, f = previous.unbind()
    h = len(counts)
    factors = decay ** np.arange(1, h + 1) / PERIOD_SCALE
    history = f * float(factors @ counts) - e * float(factors @ areas)
    next_pair = previous * decay**h + torch.stack((weighted_score, rho * weighted_score))
    return history, next_pair


def empty_traces(actor):
    return torch.zeros(8, 2, sum(p.numel() for p in actor.parameters()), dtype=torch.float64)


def restore_traces(traces, saved, actor):
    names = [name for name, _ in actor.named_parameters()]
    stored = saved["traces"]
    if (saved["trace_order"] != names or stored.shape != traces.shape or
            stored.dtype != traces.dtype or not torch.isfinite(stored).all() or
            stored.requires_grad or (saved["updates"] % 42 == 0 and stored.count_nonzero())):
        raise ValueError("invalid REBUILD48 trace checkpoint")
    traces.copy_(stored)


def kl_parts(old, new, mask):
    """KL of END/add and old add probability times conditional stage KL."""
    total = (old[mask].exp() * (old[mask] - new[mask])).sum()
    many = mask[:, :22].sum(1) > 1
    a, b = old[many, :22], new[many, :22]
    use = mask[many, :22]
    change = a.log_softmax(1)[use] - b.log_softmax(1)[use]
    conditional = (a[use].exp() * change).sum()
    return float(total - conditional), float(conditional)


def entry_odds(path):
    """Log odds for co-legal pairs on first visiting each host, in physical order."""
    starts = np.r_[0, 1 + np.flatnonzero(np.asarray(path["actions"]) == 22)[:-1]]
    rows = starts[np.argsort(path["order"])]
    a, b = np.triu_indices(22, 1)
    mask, lp = path["mask"][rows], path["log_probs"][rows]
    valid = mask[:, a] & mask[:, b]
    return np.subtract(lp[:, a], lp[:, b], out=np.zeros(valid.shape), where=valid), valid


def pair_variation(paths):
    """Pool squared differences only over pairs legal at both observed prefixes."""
    spatial = temporal = 0.
    hosts = times = 0
    for lane in paths:
        previous = None
        for path in lane:
            x, valid = entry_odds(path)
            n = valid.sum(0)
            # Sum over unordered host pairs without building a host x host tensor.
            spatial += (n * (x*x).sum(0) - x.sum(0)**2).sum()
            hosts += int((n*(n-1)//2).sum())
            if previous is not None:
                y, earlier = previous
                delta = (x-y)[valid & earlier]
                temporal += delta @ delta
                times += len(delta)
            previous = x, valid
    return dict(host_pairs=hosts, adjacent_pairs=times,
                host_logodds_rms=float(max(0., spatial)/hosts)**.5 if hosts else None,
                adjacent_logodds_rms=float(temporal/times)**.5 if times else None)


@torch.no_grad()
def measure_policy(actor, blocks, catalog):
    kl, entropy, tv, end = [], [], [], []
    counts, utilization = [], []
    for block in blocks:
        for step in block:
            path = step["decision"]
            counts.append(path["layout"].sum(1))
            capacities = step["frame"][32:96].reshape(2, 32).sum(1)
            utilization.append((counts[-1] @ catalog.stages[:, 6:]) / capacities)
            mask = torch.from_numpy(path["mask"])
            lp = torch.from_numpy(path["log_probs"])
            new = replay(actor, step)[0]
            kl.append(kl_parts(lp, new, mask))
            count = mask[:, :22].sum(1)
            free = mask[:, 22] & (count > 0)
            end.extend(lp[free, 22].exp().tolist())
            many = count > 1
            p = lp[many, :22].softmax(1)
            k = count[many, None].double()
            entropy.extend((torch.special.entr(p).sum(1) / k[:, 0].log()).tolist())
            tv.extend((.5 * (p - mask[many, :22] / k).abs().sum(1)).tolist())
    gate, stage = np.mean(kl, axis=0)
    variation = pair_variation([[s["decision"] for s in b] for b in blocks])
    return dict(**variation, replicas=float(np.mean(np.sum(counts, axis=1))),
                per_stage=np.mean(counts, axis=0).tolist(), ram_ssd=np.mean(utilization, axis=0).tolist(),
                quantity_kl=gate, match_kl=stage, path_kl=gate + stage,
                free_rows=len(end), mean_end_prob=float(np.mean(end)) if end else None,
                multi_rows=len(tv), conditional_entropy=float(np.mean(entropy)) if tv else None,
                conditional_tv=float(np.mean(tv)) if tv else None)


def flatten_grad(objective, params, retain=False):
    g = torch.autograd.grad(objective, params, retain_graph=retain)
    return torch.nn.utils.parameters_to_vector(g).detach().double()


@torch.no_grad()
def matching_error(actor, ctx, lp, step):
    """Recheck only mismatched rows with the original single-prefix readout."""
    def single(row):
        j, prefix, mask, _, _ = actor.replay_inputs(step["decision"])
        s = slice(row, row + 1)
        return actor.readout(ctx, j[s], prefix[s], mask[s])[0]

    return frozen_error(lp.detach(), step, recheck_row=single)


def lane_gradients(actor, critic, catalog, block, rho, targets, weight, decay):
    """Two full Actor VJPs, plus a head-only variance diagnostic. No optimizer step."""
    log_probs, predictions, errors = [], [], []
    for t, step in enumerate(block):
        frame = step["frame"]
        validate_path(step["decision"], live_check(catalog, frame))
        lp, _, actions, ctx = replay(actor, step)
        errors.append(matching_error(actor, ctx, lp, step))
        log_probs.append(lp[torch.arange(len(actions)), actions].sum())
        predictions.append(critic(encode(*step["observation"]), resources(frame),
                                  rho, BLOCK-t, step["remaining"]))
    values = torch.stack(predictions).double()
    logp = torch.stack(log_probs)
    expected = torch.as_tensor(targets)
    weights = torch.as_tensor(weight)
    advantage = expected - weights * values.detach()
    # Critic supervision is per matrix, never replicated per visited prefix.
    loss = (values - expected / weights).square().sum() / (8 * BLOCK)
    loss.backward()
    params = list(actor.parameters())
    raw = flatten_grad(logp @ expected, [actor.bilinear, *actor.quantity.parameters()], True)
    current = flatten_grad(logp @ advantage, params, True)
    powers = logp.new_tensor(decay ** np.arange(BLOCK-1, -1, -1))
    weighted_score = flatten_grad(logp @ powers, params)
    return (current, weighted_score, raw, values.detach().numpy(), advantage.numpy(),
            max(errors), loss.item())


def head_slices(actor):
    slices, pos = {}, 0
    for p in actor.parameters():
        slices[id(p)] = slice(pos, pos + p.numel())
        pos += p.numel()
    return [slices[id(p)] for p in [actor.bilinear, *actor.quantity.parameters()]]


def update_matching(actor, critic, opts, lanes, cfg, history, traces, index, catalog):
    start = perf_counter()
    blocks = [lane.steps[-BLOCK:] for lane in lanes]
    terminal = all(l.report.done for l in lanes)
    if (len(blocks) != 8 or any(len(b) != BLOCK for b in blocks)
            or any(s["policy_version"] != index - 1 or s["tail"] for b in blocks for s in b)
            or any(l.report.done != terminal for l in lanes)):
        raise ValueError("invalid REBUILD48 rollout")
    area, counts, rho, rewards, _ = segment_returns(blocks, history)
    decay = cfg["trace_decay"]
    targets, weight = weighted_targets(rewards, decay)
    for opt in opts:
        opt.zero_grad(set_to_none=True)
    values, advantages = np.empty_like(rewards), np.empty_like(rewards)
    gradients, carry, raw = [], [], []
    error = loss = 0.
    next_traces = torch.empty_like(traces)
    for i, block in enumerate(blocks):
        g, score, uncentered, values[i], advantages[i], err, mse = lane_gradients(
            actor, critic, catalog, block, rho[i], targets[i], weight, decay)
        held, next_traces[i] = trace_step(traces[i], score, rho[i], counts[i], area[i], decay)
        gradients.append(g)
        carry.append(held)
        raw.append(uncentered)
        error, loss = max(error, err), loss + mse

    # Preserve REBUILD47's constant outer scale. Adam minimizes the negative ascent.
    scale = 8 * BLOCK * cfg["window_periods"]
    current, held = torch.stack(gradients), torch.stack(carry)
    ascent = (current + held).sum(0) / scale
    if not torch.isfinite(next_traces).all():
        raise FloatingPointError("non-finite trace")
    offset = 0
    for p in actor.parameters():
        p.grad = -ascent[offset:offset+p.numel()].view_as(p).to(p.dtype)
        offset += p.numel()
    pieces = head_slices(actor)
    centered = torch.cat([current[:, s] for s in pieces], 1)
    diagnostics = dict(
        index=index, n=32, terminal=terminal, history_size=len(history),
        reference_s=rho.tolist(), area_s=float(area.sum()), arrived=int(counts.sum()),
        mean_reward=float(rewards.mean()), rewards=rewards.tolist(), returns=targets.tolist(),
        target_weight=weight.tolist(), values=values.tolist(), advantages=advantages.tolist(),
        advantage_std=float(advantages.std()), critic_loss=loss, critic_rmse=loss**.5,
        replay_error=error, graph_grad=norm(actor.graph.parameters()),
        quantity_grad=norm(actor.quantity.parameters()), match_grad=actor.bilinear.grad.norm().item(),
        current_grad=float(current.sum(0).norm()/scale), history_grad=float(held.sum(0).norm()/scale),
        trace_e=float(next_traces[:, 0].norm()), trace_f=float(next_traces[:, 1].norm()),
        raw_head_variance=float(torch.stack(raw).var(0).sum()/scale**2),
        centered_head_variance=float(centered.var(0).sum()/scale**2),
        simulation_lane_s=sum(s["simulation_s"] for b in blocks for s in b),
        policy_lane_s=sum(s["policy_s"] for b in blocks for s in b))
    for key, opt in zip(("actor", "critic"), opts, strict=True):
        if any(p.grad is None for p in opt.param_groups[0]["params"]):
            raise RuntimeError(f"missing {key} gradient")
        step_optimizer(key, opt, cfg, diagnostics)
        diagnostics[key + "_clipped"] = diagnostics[key + "_grad"] > cfg["max_grad_norm"]
    diagnostics.update(measure_policy(actor, blocks, catalog))
    if terminal:
        traces.zero_()
    else:
        traces.copy_(next_traces)
    history.append((diagnostics["area_s"], diagnostics["arrived"]))
    del history[:-cfg["reference_segments"]]
    diagnostics["seconds"] = perf_counter() - start
    print(f"update={index} reward={rewards.mean():.5f} match_kl={diagnostics['match_kl']:.6g} "
          f"critic_rmse={loss**.5:.5f} update_s={diagnostics['seconds']:.2f}", flush=True)
    return diagnostics
