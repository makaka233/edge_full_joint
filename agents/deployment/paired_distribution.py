"""Exact two-stage deployment distributions using only integer resource checks.

Categories are 00, 10, 01, 11.  Conditional on an external node order, every
two-row matrix has one category path.  No packing solver, subset vocabulary,
deployment repair, or dynamic-programming table is used here.
"""
from dataclasses import dataclass
import math
from typing import Callable, Mapping

import numpy as np
import torch


CATEGORY_BITS = np.array(((0, 0), (1, 0), (0, 1), (1, 1)), dtype=np.int64)
CATEGORY_BITS.setflags(write=False)
LogitsFunction = Callable[[int, np.ndarray, tuple[int, int]], torch.Tensor]


def _integers(value, name):
    array = np.asarray(value)
    if array.dtype.kind not in "iu":
        raise TypeError(f"{name} must contain integers, not rounded resources")
    # This also prevents overflow when adding the two stage demands.
    limit = np.iinfo(np.int64).max // 2
    if np.any(array < 0) or np.any(array > limit):
        raise ValueError(f"{name} contains negative or excessive values")
    return array.astype(np.int64, copy=True)


def counts_feasible(counts, class_counts):
    """Exact feasibility for nonnegative (..., 2) counts and (..., 4) classes.

    Classes are A (both copies), B (either but not both), C (first only),
    and D (second only).  A node contributes one independent slot per stage.
    B supplies the residual demands max(k1-A-C, 0), max(k2-A-D, 0).
    The three inequalities below are therefore necessary and sufficient.
    """
    requested = np.asarray(counts)
    classes = np.asarray(class_counts)
    if requested.dtype.kind not in "iu" or classes.dtype.kind not in "iu":
        raise TypeError("counts and class counts must be integer arrays")
    if requested.ndim == 0 or requested.shape[-1] != 2:
        raise ValueError("counts must have final dimension two")
    if classes.ndim == 0 or classes.shape[-1] != 4:
        raise ValueError("class counts must have final dimension four")
    if np.any(classes < 0):
        raise ValueError("class counts must be nonnegative")
    first, second = requested[..., 0], requested[..., 1]
    a, b, c, d = (classes[..., index] for index in range(4))
    return ((first >= 0) & (second >= 0)
            & (first <= a + b + c)
            & (second <= a + b + d)
            & (first + second <= 2 * a + b + c + d))


class PairGeometry:
    """Resources remaining after excluding the two rows to be generated.

    ``free`` has shape (nodes, 2), ``needs`` has shape (2, 2).  Columns are
    RAM and SSD in exact common integer units.  Public ``allowed[n, 4]``
    contains only the original per-node physical checks.
    """

    def __init__(self, free, needs):
        self.free = _integers(free, "free resources")
        self.needs = _integers(needs, "stage requirements")
        if self.free.ndim != 2 or self.free.shape[1] != 2 or not len(self.free):
            raise ValueError("free resources must have shape (nodes, 2)")
        if self.needs.shape != (2, 2):
            raise ValueError("stage requirements must have shape (2, 2)")
        self.nodes = len(self.free)
        self.allowed = np.ones((self.nodes, 4), dtype=bool)
        self.allowed[:, 1] = (self.free >= self.needs[0]).all(axis=1)
        self.allowed[:, 2] = (self.free >= self.needs[1]).all(axis=1)
        self.allowed[:, 3] = (self.free >= self.needs.sum(axis=0)).all(axis=1)
        first, second, both = (self.allowed[:, index] for index in (1, 2, 3))
        self.classes = np.stack((both, first & second & ~both,
                                 first & ~second, second & ~first), axis=1)
        for array in (self.free, self.needs, self.allowed, self.classes):
            array.setflags(write=False)

    def _node_indices(self, nodes):
        values = np.asarray(nodes)
        if values.size == 0:
            return np.empty(0, dtype=np.int64)
        if values.ndim != 1 or values.dtype.kind not in "iu":
            raise TypeError("node indices must be a one-dimensional integer sequence")
        if np.any(values < 0) or np.any(values >= self.nodes):
            raise ValueError("node index out of range")
        values = values.astype(np.int64, copy=False)
        if len(np.unique(values)) != len(values):
            raise ValueError("node indices must not contain duplicates")
        return values

    def class_counts(self, nodes=None):
        selected = self.classes if nodes is None else self.classes[self._node_indices(nodes)]
        return selected.sum(axis=0, dtype=np.int64)

    def feasible(self, counts, nodes=None):
        return counts_feasible(counts, self.class_counts(nodes))

    def count_mask(self):
        """Mask[n, n], where category (i, j) means counts (i+1, j+1)."""
        values = np.arange(1, self.nodes + 1, dtype=np.int64)
        first, second = np.meshgrid(values, values, indexing="ij")
        return self.feasible(np.stack((first, second), axis=-1))

    def category_mask(self, node, remaining_counts, future_nodes):
        """All physical categories that admit an exact completion afterwards."""
        current = self._node_indices([node])
        future = self._node_indices(future_nodes)
        if np.any(future == current[0]):
            raise ValueError("current node must not occur in future nodes")
        remaining = _integers(remaining_counts, "remaining counts")
        if remaining.shape != (2,):
            raise ValueError("remaining counts must have shape (2,)")
        residual = remaining[None, :] - CATEGORY_BITS
        return self.allowed[int(current[0])] & self.feasible(residual, future)


@dataclass(frozen=True)
class PositionRecord:
    counts: tuple[int, int]
    node_order: tuple[int, ...]
    categories: tuple[int, ...]
    mixture_component: str = "policy"
    uniform_mix: float = 0.0

    def to_dict(self):
        return {"counts": list(self.counts), "node_order": list(self.node_order),
                "categories": list(self.categories),
                "mixture_component": self.mixture_component,
                "uniform_mix": self.uniform_mix}

    @classmethod
    def from_dict(cls, value):
        return cls(tuple(value["counts"]), tuple(value["node_order"]),
                   tuple(value["categories"]), value.get("mixture_component", "policy"),
                   value.get("uniform_mix", 0.0))


@dataclass(frozen=True)
class PositionDraw:
    matrix: np.ndarray
    record: PositionRecord
    old_logp: float
    uniform_logp: float
    behavior_logp: float


@dataclass(frozen=True)
class PositionReplay:
    matrix: np.ndarray
    policy_logp: torch.Tensor
    uniform_logp: float


def mixture_log_prob(policy_logp, uniform_logp, uniform_mix=0.5):
    """Whole-path mixture, never a product of per-node mixtures.

    With frozen old-policy log probabilities this is the proposal density.
    Replaying a current policy does not change the stored proposal density.
    """
    weight = float(uniform_mix)
    if not math.isfinite(weight) or not 0 <= weight <= 1:
        raise ValueError("uniform_mix must lie in [0, 1]")
    if isinstance(policy_logp, torch.Tensor):
        uniform = policy_logp.new_tensor(uniform_logp)
        if weight == 0:
            return policy_logp
        if weight == 1:
            return uniform
        return torch.logaddexp(policy_logp + math.log1p(-weight),
                               uniform + math.log(weight))
    if weight == 0:
        return float(policy_logp)
    if weight == 1:
        return float(uniform_logp)
    return float(np.logaddexp(float(policy_logp) + math.log1p(-weight),
                             float(uniform_logp) + math.log(weight)))


def _initial_state(geometry, counts, node_order):
    requested = _integers(counts, "counts")
    if requested.shape != (2,) or np.any(requested < 1):
        raise ValueError("a deployment pair requires two positive counts")
    if not bool(geometry.feasible(requested)):
        raise ValueError("infeasible pair counts")
    order = geometry._node_indices(node_order)
    if len(order) != geometry.nodes:
        raise ValueError("node_order must be a permutation of every node")
    return requested, order, np.zeros((2, geometry.nodes), dtype=np.int8)


def _log_probs(logits, legal):
    if not isinstance(logits, torch.Tensor) or logits.shape != (4,):
        raise TypeError("logits_fn must return a torch tensor of shape (4,)")
    if not bool(torch.isfinite(logits).all()):
        raise FloatingPointError("nonfinite position logits")
    if not bool(np.any(legal)):
        raise RuntimeError("pair prefix has no completion")
    mask = torch.as_tensor(legal, device=logits.device, dtype=torch.bool)
    return logits.double().masked_fill(~mask, -torch.inf).log_softmax(dim=0)


def _draw_category(log_probs, legal, uniform, innovation):
    if uniform:
        probabilities = legal.astype(np.float64) / int(legal.sum())
    else:
        probabilities = log_probs.detach().exp().cpu().numpy()
    cumulative = probabilities.cumsum()
    total = float(cumulative[-1])
    if not math.isfinite(total) or total <= 0:
        raise FloatingPointError("invalid category probabilities")
    cut = min(float(innovation) * total, np.nextafter(total, 0.0))
    category = int(np.searchsorted(cumulative, cut, side="right"))
    if category >= 4 or not legal[category]:
        raise RuntimeError("category sampler violated the exact support")
    return category


@torch.no_grad()
def draw_positions(geometry, counts, node_order, logits_fn: LogitsFunction,
                   rng: np.random.Generator, uniform_mix=0.0):
    """Generate one complete pair; a single coin chooses its path component.

    ``uniform_mix=0`` executes the policy.  ``0.5`` draws one of the frozen
    policy path and uniform-step path with equal probability.  Both complete
    path densities are evaluated regardless of which component was drawn.
    The callback receives a copy of the current partial two-row matrix.
    """
    requested, order, partial = _initial_state(geometry, counts, node_order)
    # Validate the mixture before consuming any random innovation.
    mixture_log_prob(0.0, 0.0, uniform_mix)
    uniform = float(rng.random()) < float(uniform_mix)
    remaining = requested.copy()
    categories = []
    old_logp = 0.0
    uniform_logp = 0.0
    for offset, node in enumerate(order):
        legal = geometry.category_mask(int(node), remaining, order[offset + 1:])
        logits = logits_fn(int(node), partial.copy(), tuple(map(int, remaining)))
        log_probs = _log_probs(logits, legal)
        category = _draw_category(log_probs, legal, uniform, rng.random())
        categories.append(category)
        old_logp += float(log_probs[category])
        uniform_logp -= math.log(int(legal.sum()))
        partial[:, node] = CATEGORY_BITS[category]
        remaining -= CATEGORY_BITS[category]
    if np.any(remaining) or not np.array_equal(partial.sum(axis=1), requested):
        raise RuntimeError("pair generation did not satisfy exact counts")
    record = PositionRecord(tuple(map(int, requested)), tuple(map(int, order)),
                            tuple(categories), "uniform" if uniform else "policy",
                            float(uniform_mix))
    return PositionDraw(partial, record, old_logp, uniform_logp,
                        mixture_log_prob(old_logp, uniform_logp, uniform_mix))


def replay_positions(geometry, record, logits_fn: LogitsFunction):
    """Differentiate the actual category path under the supplied policy.

    No random draw or mixture coin is replayed.  The component label does not
    enter the marginal path probability.  Use the stored frozen ``old_logp``
    and ``uniform_logp`` when forming importance weights for an old proposal.
    """
    if isinstance(record, Mapping):
        record = PositionRecord.from_dict(record)
    if not isinstance(record, PositionRecord):
        raise TypeError("record must be PositionRecord or its dictionary")
    requested, order, partial = _initial_state(geometry, record.counts, record.node_order)
    categories = _integers(record.categories, "categories")
    if categories.shape != (geometry.nodes,) or np.any(categories > 3):
        raise ValueError("record must contain one valid category index per node")
    remaining = requested.copy()
    terms = []
    uniform_logp = 0.0
    for offset, (node, category) in enumerate(zip(order, categories)):
        legal = geometry.category_mask(int(node), remaining, order[offset + 1:])
        if not legal[category]:
            raise ValueError("recorded category has no legal completion")
        logits = logits_fn(int(node), partial.copy(), tuple(map(int, remaining)))
        terms.append(_log_probs(logits, legal)[category])
        uniform_logp -= math.log(int(legal.sum()))
        partial[:, node] = CATEGORY_BITS[category]
        remaining -= CATEGORY_BITS[category]
    if np.any(remaining) or not np.array_equal(partial.sum(axis=1), requested):
        raise ValueError("record does not satisfy its counts")
    return PositionReplay(partial, torch.stack(terms).sum(), uniform_logp)
