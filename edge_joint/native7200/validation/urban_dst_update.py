"""One pre-registered short-return update, after GS9 of the ten-window check."""
from hashlib import sha256
from math import fsum, isfinite, sqrt

import numpy as np
import torch
from torch.nn import functional as F

from edge_d.graph_action import gaussian_log_density
from .environment_b_pair import require
from .urban_dst_timing import adjacent_backup, redeploy_probability


def _weights(net):
    return [p.detach().clone() for p in net.parameters()]


def _digest(tensors):
    h = sha256()
    for value in tensors:
        h.update(value.detach().contiguous().numpy().tobytes())
    return h.hexdigest()


def _change(net, before):
    after = _weights(net)
    delta = [a.double()-b.double() for a, b in zip(after, before)]
    return dict(before_sha256=_digest(before), after_sha256=_digest(after),
                delta_l2=sqrt(fsum(x.square().sum().item() for x in delta)),
                changed_parameters=sum(int(torch.count_nonzero(x)) for x in delta))


def _gradients(model, loss, targets, limit):
    require(torch.isfinite(loss).item(), "Nonfinite urban loss")
    loss.backward()
    params = list(model.parameters())
    require(all(p.grad is not None for p in params), "Detached parameter")
    digest = _digest(p.grad for p in params)
    norm = torch.nn.utils.clip_grad_norm_(params, limit, error_if_nonfinite=True)
    return dict(loss=loss.item(), grad_norm=norm.item(), grad_sha256=digest,
                clip_limit=limit, samples=len(targets), targets=targets)


def update_batch(hw, counts, utilization, decisions, candidates, installed, latents,
                 payments, d, timing, target, dopt, topt):
    """Rebuild live graphs with the original weights, never propose or sample again.

    t=0 is installation only. Eight D proposals take system credit including KEEP.
    Seven adjacent timing transitions have a real successor. The last one remains
    pending at this cut and the next D version cannot backfill a training label.
    """
    counts, utilization = np.asarray(counts), np.asarray(utilization)
    candidates, installed, latents = map(np.asarray, (candidates, installed, latents))
    require(len(decisions) == len(payments) == 9 and counts.shape == (9, 32, 10)
            and utilization.shape == (9, 168) and candidates.dtype == installed.dtype == bool
            and candidates.shape == installed.shape == latents.shape == (9, 28, 32)
            and latents.dtype == np.float64 and np.isfinite(latents).all(),
            "Expected the original GS1..9 batch")
    require(decisions[0]["command"] == "INITIAL" and decisions[0]["q"] is None
            and decisions[0]["p_redeploy"] is None and decisions[0]["age"] == 1
            and np.array_equal(candidates[0], installed[0]), "Invalid initial installation")
    d0, t0, target0 = map(_weights, (d, timing, target))
    require(_digest(t0) == _digest(target0) and not dopt.state and not topt.state,
            "Expected the first update and initial target copy")
    for model, opt in ((d, dopt), (timing, topt)):
        require({id(p) for p in model.parameters()} ==
                {id(p) for group in opt.param_groups for p in group['params']},
                "Optimizer does not cover this network")
    rows, logps, chosen, targets = [], [], [], []
    for i, (entry, pay) in enumerate(zip(decisions, payments)):
        require(entry["t"] == pay["t"] == i and not pay["final"]
                and entry["step"] == decisions[0]["step"] + i and isfinite(pay["reward"]),
                "Clock or payment mismatch")
        if not i:
            continue
        prev = decisions[i-1]
        command = entry["command"]
        take = int(command == "REDEPLOY")
        require(command in ("KEEP", "REDEPLOY") and np.array_equal(
            installed[i], candidates[i] if take else installed[i-1]), "Installation mismatch")
        require(entry["d_version"] == decisions[1]["d_version"]
                and entry["t_version"] == decisions[1]["t_version"]
                and entry["s_version"] in (prev["s_version"], prev["s_version"]+1),
                "Incompatible behavior versions")
        prefix = hw, counts[:i], utilization[:i], installed[i-1]
        mean = d(*prefix, entry["step"])
        require(_digest([mean]) == entry["mean_sha256"], "D score drift")
        logp = gaussian_log_density(mean, torch.tensor(latents[i]), .5)
        require(logp.item() == entry["log_density"], "D sample drift")
        logps.append(logp)

        args = *prefix, candidates[i], prev["age"], entry["step"]
        q = timing(*args, remaining=10-i)
        require(q.tolist() == list(entry["q"]) and
                redeploy_probability(q, .2) == entry["p_redeploy"], "T behavior drift")
        if i > 1:
            # Current observation is the prior decision's actual successor.
            with torch.no_grad():
                q_next = target(*args, remaining=10-i)
            y = adjacent_backup(payments[i-1]["reward"], prev["step"], prev["d_version"],
                                next_step=entry["step"], next_d_version=entry["d_version"],
                                next_target_q=q_next, p_redeploy=entry["p_redeploy"])
            require(y is not None, "No complete adjacent timing transition")
            targets.append(y)
            rows[-1].update(next_t=i, next_target_q=q_next.tolist(), t_target=y)
        if i < 8:
            chosen.append(q[take])
        rows.append(dict(t=i, command=command, reward=float(pay["reward"]),
                         d_version=int(entry["d_version"]), s_version=int(entry["s_version"]),
                         t_version=int(entry["t_version"]), log_density=logp.item(),
                         chosen_q=q[take].item(), next_t=None, t_target=None))

    # Settled system payments only. No T bootstrap, no independent quality label.
    returns = [fsum(r["reward"] for r in rows[j:]) for j in range(8)]
    for row, g in zip(rows, returns):
        row["d_return"] = g
    scores = torch.stack(logps)
    values = torch.stack(chosen)
    dloss = -(scores * scores.new_tensor(returns)).mean()
    tloss = F.smooth_l1_loss(values, values.new_tensor(targets))
    dopt.zero_grad(set_to_none=True)
    topt.zero_grad(set_to_none=True)
    dr = _gradients(d, dloss, returns, 1.)
    tr = _gradients(timing, tloss, targets, 5.)
    dopt.step()
    topt.step()
    dr.update(_change(d, d0), updates=1, baseline=0.)
    tr.update(_change(timing, t0), updates=1)
    # First step is not a 64-update synchronization boundary.
    frozen = _change(target, target0)
    require(frozen["delta_l2"] == 0 and all(0 < x["delta_l2"] < float("inf")
            for x in (dr, tr)), "Unexpected parameter change")
    return dict(d=dr, t=tr, target=frozen, rows=rows, pending_t=8)
