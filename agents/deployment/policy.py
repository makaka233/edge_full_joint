"""One-pass layout decoder. A branch is selectable iff it can be completed."""
from dataclasses import dataclass

import numpy as np
import torch
from torch.nn import functional as F


@dataclass
class Decision:
    layout: np.ndarray
    free: np.ndarray
    nodes: np.ndarray
    stages: np.ndarray


def decision_order(scores, check, rng):
    k, n = scores.shape
    if rng is not None:
        return rng.permutation(n), np.stack([rng.permutation(k) for _ in range(n)])
    fits = (np.asarray(check.needs)[:, None, :] <= check.capacities).all(axis=2)
    confidence = np.where(fits, np.abs(scores), -np.inf).max(axis=0)
    return (np.argsort(-confidence, kind="stable"),
            np.argsort(-np.abs(scores.T), axis=1, kind="stable"))


def decode(scores, check, rng=None):
    """No RNG denotes deterministic evaluation. Stages are indexed by node."""
    if scores.shape != (len(check.needs), len(check.capacities)) or not np.isfinite(scores).all():
        raise ValueError("unexpected deployment scores")
    nodes, stages = decision_order(scores, check, rng)
    layout = np.zeros(scores.shape, dtype=np.uint8)
    free = np.zeros(scores.shape, dtype=bool)
    covered = [False] * len(check.needs)
    missing = list(check.total)
    for j, v in enumerate(nodes):
        future = tuple(sorted(check.capacities[w] for w in nodes[j + 1:]))
        capacity = check.capacities[v]
        # available counts only uncovered stages not yet considered in this column.
        available = missing.copy()
        for k in stages[v]:
            group = check.kind[k]
            if not covered[k]:
                available[group] -= 1
            skip = check.possible(capacity, future, missing, available)
            r, s = check.needs[k]
            after = (capacity[0] - r, capacity[1] - s)
            next_missing = missing.copy()
            if not covered[k]:
                next_missing[group] -= 1
            take = check.possible(after, future, next_missing, available)
            if not (take or skip):
                raise RuntimeError("no feasible continuation")
            if take and skip:
                free[k, v] = True
                z = float(scores[k, v])
                take = z > 0 if rng is None else rng.random() < np.exp(-np.logaddexp(0., -z))
            if take:
                layout[k, v] = 1
                capacity, missing = after, next_missing
                covered[k] = True
    check.validate(layout)
    return Decision(layout, free, nodes, stages)


def path_log_prob(logits, decision):
    """Conditional on the sampled order, sum only the non-forced terms."""
    mask = torch.from_numpy(decision.free)
    targets = torch.as_tensor(decision.layout, dtype=logits.dtype)
    return -F.binary_cross_entropy_with_logits(logits[mask], targets[mask], reduction="sum")
