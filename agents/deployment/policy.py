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


def decode(scores, check, rng=None, feedback_cpu=None):
    """No RNG denotes deterministic evaluation. Stages are indexed by node."""
    if scores.shape != (len(check.needs), len(check.capacities)) or not np.isfinite(scores).all():
        raise ValueError("unexpected deployment scores")
    if feedback_cpu is not None:
        if rng is None:
            raise ValueError("feedback policy requires a random stream")
        weights = feedback_cpu.numpy()
        if weights.shape != (scores.shape[1],) or not (weights > 0).all() or weights.max() != 1.:
            raise ValueError("expected CPU rates normalized by the largest node")
        base = torch.as_tensor(scores, dtype=torch.float64).sigmoid().numpy()
        error = np.zeros(scores.shape[0])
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
                if feedback_cpu is None:
                    z = float(scores[k, v])
                    take = z > 0 if rng is None else rng.random() < np.exp(-np.logaddexp(0., -z))
                else:
                    # Only past, physically free choices of this stage contribute.
                    p = base[k, v]
                    q = min(1., max(0., p + error[k]))
                    take = rng.random() < q
                    error[k] += weights[v] * (p - take)
            if take:
                layout[k, v] = 1
                capacity, missing = after, next_missing
                covered[k] = True
    check.validate(layout)
    return Decision(layout, free, nodes, stages)


def feedback_probabilities(logits, decision, feedback_cpu):
    """Free-position probabilities in sampled node order, including prefix gradients."""
    order = torch.as_tensor(decision.nodes, dtype=torch.long)
    free = torch.from_numpy(decision.free)[:, order]
    taken = torch.from_numpy(decision.layout)[:, order].bool()
    p = logits.double().sigmoid()[:, order]
    delta = (p - taken.double()) * feedback_cpu[order] * free
    previous = F.pad(delta.cumsum(1)[:, :-1], (1, 0))
    raw = (p + previous)[free]
    # At a kink use the flat-side derivative. Saturated choices still affect
    # subsequent errors via their base probabilities in delta.
    q = torch.where((raw > 0) & (raw < 1), raw, raw.detach().clamp(0, 1))
    return q, taken[free]


def path_log_prob(logits, decision, feedback_cpu=None):
    """Conditional on the sampled order, sum only the non-forced terms."""
    if feedback_cpu is not None:
        q, taken = feedback_probabilities(logits, decision, feedback_cpu)
        likelihood = torch.where(taken, q, 1 - q)
        if not (likelihood > 0).all():
            raise ValueError("recorded action has zero conditional probability")
        return likelihood.log().sum()
    mask = torch.from_numpy(decision.free)
    targets = torch.as_tensor(decision.layout, dtype=logits.dtype)
    return -F.binary_cross_entropy_with_logits(logits[mask], targets[mask], reduction="sum")
