"""Read only archived paths. No environment creation, policy sampling or fitting."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from agents.deployment.observation import resources
from training.environment import load_library, read_catalog
from training.rollout import PREFIX_ROOT as ROOT, atomic


def distribution(values):
    if len(values):
        return np.quantile(values, [0, .05, .5, .95, 1], axis=0).tolist()
    return None


def summarize_paths(archives):
    # Columns: rank, legal alternatives, END legal, action, q, normalized stage entropy.
    ranks, counts, stops, choices, probabilities, entropy = [], [], [], [], [], []
    for d in archives:
        actions = d["actions"]
        ends = actions == 22
        masks = d["mask"]
        p = np.exp(d["log_probs"])
        ranks.append(ends.cumsum()-ends)
        counts.append(masks[:, :22].sum(1))
        stops.append(masks[:, -1])
        choices.append(ends)
        q = p[:, :22].sum(1)
        probabilities.append(q)
        conditional = p[:, :22]/np.where(q > 0, q, 1)[:, None]
        h = -(conditional*np.log(np.where(conditional > 0, conditional, 1))).sum(1)
        entropy.append(h/np.log(np.maximum(2, counts[-1])))
    rank, n, stop, end, q, h = map(np.concatenate, (ranks, counts, stops, choices,
                                                     probabilities, entropy))
    stats = {}
    for lo, hi in [(0, 32), (0, 8), (8, 16), (16, 24), (24, 32)]:
        part = (rank >= lo) & (rank < hi)
        free = part & stop & (n > 0)
        p = q[free]
        multi = part & (n > 1)
        stats[f"{lo+1}-{hi}"] = dict(
            active_add=int((free & ~end).sum()), active_end=int((free & end).sum()),
            forced_add_one=int((part & ~stop & (n == 1)).sum()),
            forced_add_multiple=int((part & ~stop & (n > 1)).sum()),
            forced_end=int((part & (n == 0)).sum()),
            observed_continue=float((~end[free]).mean()) if len(p) else None,
            q=distribution(p), mean_q=float(p.mean()) if len(p) else None,
            binary_entropy=float((-p*np.log(p)-(1-p)*np.log1p(-p)).mean()) if len(p) else None,
            stage_entropy=distribution(h[multi]))
    return stats


def analyze(folder, group, cat):
    result = json.loads((folder/f"group-{group:03}.json").read_text("utf-8"))
    previous, paths, layouts, retained, unused = {}, [], [], [], []
    for t in range(168*(group-1)+1, 168*group+1):
        data = torch.load(folder/f"actions-{t:05}.pt", weights_only=False)
        for seed, action in data.items():
            d = action["decision"]
            matrix = d["layout"]
            if "actions" in d:
                paths.append(d)
            if seed in previous:
                old = previous[seed]
                retained.append(float((old*matrix).sum()/old.sum()))
            previous[seed] = matrix
            layouts.append(matrix)
            capacity = resources(action["frame"]).nodes[:, 1:].numpy()
            unused.append((capacity - matrix.T @ cat.stages[:, 6:]).sum(0))
    x = np.stack(layouts)
    succ = np.flatnonzero(cat.stages[:, 1] > 0)
    if len(x) != 1344 or np.min(unused) < 0 or not x.any(2).all():
        raise RuntimeError("incomplete or invalid archive")
    return dict(group=group, pooled_ms=result["mean_ms"], training=result["training"],
                quantiles=[0, .05, .5, .95, 1], replicas=distribution(x.sum((1, 2))),
                per_stage=distribution(x.sum(2)), empty=distribution((x.sum(1) == 0).sum(1)),
                adjacent_pairs=distribution((x[:, succ]*x[:, succ-1]).sum((1, 2))),
                retained=distribution(retained), free_gib=distribution(unused),
                positions=summarize_paths(paths) if paths else None)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("name", type=Path)
    parser.add_argument("group", type=int)
    args = parser.parse_args()
    if len(args.name.parts) != 1 or args.name.name == ".." or args.group < 1:
        parser.error("expected run name and positive group")
    catalog = read_catalog(load_library(ROOT/"engine.dll"))
    folder = ROOT/args.name
    summary = analyze(folder, args.group, catalog)
    atomic(folder/f"diagnostics-{args.group:03}.json", summary)
    print(summary["pooled_ms"], summary["replicas"], summary["positions"]["1-32"]
          if summary["positions"] else "fixed control")
