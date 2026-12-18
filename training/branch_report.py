"""Read-only paired REBUILD47 diagnostics. No sampling or simulator access."""
import numpy as np
import torch

from agents.deployment.branch import BranchAgentD
from agents.deployment.inference import load_weights
from .branch_update import replay
from .paired import compare, require
from .remote_report import behavior, pooled, summarize_group


def control_row(folder, catalog, fixed):
    row = summarize_group(folder/"group-001.json")
    seeds = [v["seed"] for v in row["trajectories"]]
    row["behavior"] = behavior(folder, catalog, seeds, fixed=fixed)
    return row


def compare_panel(rows):
    ref = None
    for row in rows.values():
        sig = [(l["seed"], l["policy_seed"], l["external_sha256"]) for l in row["trajectories"]]
        require(len(set(sig)) == len(sig) == 8, "incomplete evaluation")
        if ref is None:
            ref = sig
        require(sig == ref, "external streams do not match")
    best = [min(pair, key=lambda t: t["mean_ms"]) for pair in
            zip(rows["R0"]["trajectories"], rows["expanded"]["trajectories"], strict=True)]
    panel = dict(rows, hindsight=dict(mean_ms=pooled(best), trajectories=best))
    return dict(mean_ms={k: v["mean_ms"] for k,v in panel.items()},
                comparisons={key: compare(panel, "168", key)
                             for key in ("0", "84", "R0", "expanded", "hindsight", "hold")})


def split_direction(scores, area, counts):
    """Leave-one-out cross-products. Positive is locally favorable in this direction."""
    d, n = area.sum(1), counts.sum(1)
    peers = len(d)-1
    cross = ((d.sum()-d)[:, None]*counts - (n.sum()-n)[:, None]*area)/peers
    # Use a fixed scale, not the sample denominator.
    cross /= 147873600.**2
    tail = cross[:, ::-1].cumsum(1)[:, ::-1]
    segments = cross.reshape(len(d), -1, 4)
    within = segments[:, :, ::-1].cumsum(2)[:, :, ::-1].reshape(cross.shape)
    inside, full = [np.sum(scores*z, axis=1) for z in (within, tail)]
    return {key: dict(mean=float(x.mean()), lanes=x.tolist())
            for key, x in (("within", inside), ("outside", full-inside), ("full", full))}


def direction(root, catalog, routes, start, end, seeds):
    """Project true frozen-path scores on the predetermined next checkpoint displacement."""
    model = BranchAgentD(catalog, routes)
    train = root/"train-r1"
    load_weights(model, train/f"policy-{start:03}.pt")
    future = torch.load(train/f"policy-{end:03}.pt", map_location="cpu", weights_only=True)
    delta = [future[k]-v.detach() for k,v in model.named_parameters()]
    scores, area, counts = np.zeros((3, len(seeds), 168))
    for t in range(168):
        file = root/f"eval-{start:03}"/f"actions-{t+1:05}.pt"
        batch = torch.load(file, map_location="cpu", weights_only=False)
        for i, seed in enumerate(seeds):
            step = batch[seed]
            lp, _, actions, _ = replay(model, step)
            selected = lp[torch.arange(len(actions)), actions].sum()
            require(abs(selected.item()-step["log_prob"]) <= 2e-5, "frozen replay mismatch")
            gradients = torch.autograd.grad(selected, tuple(model.parameters()))
            scores[i,t] = sum((g*v).sum() for g,v in zip(gradients,delta,strict=True)).item()
            area[i,t] = step["cost"]*147873600
            counts[i,t] = step["arrivals"]
    return split_direction(scores, area, counts)
