"""Train a residual location score from paired physical rewards, and project it once."""
from dataclasses import dataclass

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from research.DST_ARCHITECTURE_AUDIT.matrix_search import service_tables
from research.DST_ARCHITECTURE_AUDIT.score_projection import placement_quotas, price_classes, project_scores


FEATURE_NAMES = (
    "chain_marginal_time", "chain_assignment_share", "mean_chain_time",
    "access_demand", "processing_time", "retained_footprint",
)


def _marginal_times(via, active):
    """Per-ingress effect of making this host available vs using another incumbent."""
    incumbents = np.flatnonzero(active)
    current = via[:, incumbents]
    best = current.min(axis=1)
    alternate = np.broadcast_to(best[:, None], via.shape).copy()
    if len(incumbents) > 1:
        winners = current.argmin(axis=1)
        second = np.partition(current, 1, axis=1)[:, 1]
        alternate[np.arange(len(via)), incumbents[winners]] = second
    elif len(active) > 1:
        # A singleton cannot be removed. Compare to its best possible replacement.
        alternate[:, incumbents[0]] = via[:, ~active].min(axis=1)
    return alternate, best


def location_features(env, native_layout):
    """Causal service-chain and demand features from the current decision opening."""
    layout = np.asarray(native_layout, dtype=bool)
    stages, nodes = layout.shape
    world = env.w
    demand = np.asarray(world.node_demand(), dtype=float)
    services = env.c.services
    if demand.shape != (nodes, len(services)) or not np.isfinite(demand).all() or (demand < 0).any():
        raise ValueError("Expected nonnegative current ingress demand for every service")
    if not layout.any(axis=1).all():
        raise ValueError("The native proposal must cover every stage")
    weights = demand / max(float(demand.sum()), 1e-12)
    compute = world.stages[:, 0, None] / world.nodes[None, :, 0]
    steps = (world.stages[:, 1, None, None] * world.path_seconds_per_mbit[None, :, :]
             + compute[:, None, :])
    features = np.zeros((stages, nodes, len(FEATURE_NAMES)))
    for service, chain in enumerate(services):
        tables, _ = service_tables(chain, layout, steps)
        traffic = weights[:, service]
        for stage in chain:
            via = tables[stage]
            alternative, best = _marginal_times(via, layout[stage])
            # For an incumbent this is the cost of losing it. For a new host
            # it is the benefit of adding it. The same units permit comparison.
            features[stage, :, 0] += traffic @ np.maximum(alternative - via, 0.)
            features[stage, :, 1] += traffic @ (via <= best[:, None] + 1e-12)
            features[stage, :, 2] -= traffic @ (via - best[:, None])
            features[stage, :, 3] += traffic
            features[stage, :, 4] -= traffic.sum() * compute[stage]

    # With the same quotas the added/removed storage charge varies only with
    # how much of the existing priced footprint this proposal retains.
    old = np.asarray(env.old)
    if old.shape != layout.shape or not np.isin(old, (0, 1)).all():
        raise ValueError("Expected the currently installed binary matrix")
    features[:, :, 5] = old * (env.spec[:, None, :] / env.capacity[None, :, :]).sum(axis=2)

    # Scores only compete inside a particular stage and price class. Use
    # current-opening scale across all such contests, including at evaluation.
    for hosts in price_classes(env.capacity):
        features[:, hosts] -= features[:, hosts].mean(axis=1, keepdims=True)
    scale = np.sqrt(np.mean(features ** 2, axis=(0, 1)))
    features = np.clip(features / np.maximum(scale, 1e-8), -4., 4.)
    if not np.isfinite(features).all():
        raise ValueError("Nonfinite deployment feature")
    return features.astype(np.float32)


class LocationHead(nn.Module):
    """The original proposal receives a one-point prior; learned evidence can overturn it."""

    def __init__(self):
        super().__init__()
        self.weight = nn.Parameter(torch.zeros(len(FEATURE_NAMES), dtype=torch.float64))

    def forward(self, features, native_layout):
        features = torch.as_tensor(features, dtype=self.weight.dtype, device=self.weight.device)
        native = torch.as_tensor(native_layout, dtype=self.weight.dtype, device=self.weight.device)
        if features.shape != (*native.shape, len(FEATURE_NAMES)) or native.ndim != 2:
            raise ValueError("Expected features and a native stage-by-node matrix")
        return native + features @ self.weight

    @torch.no_grad()
    def layout(self, features, native_layout, sizes, capacities):
        scores = self(features, native_layout).cpu().numpy()
        quotas = placement_quotas(native_layout, capacities)
        return project_scores(scores, quotas, sizes, capacities).layout


@dataclass(frozen=True)
class Preference:
    features: np.ndarray
    native_layout: np.ndarray
    left_layout: np.ndarray
    right_layout: np.ndarray
    left_reward: float
    right_reward: float


def fit_head(head, pairs, *, regularization=0.15):
    """Regularized, full-batch Bradley–Terry fit. Positive reward is preferred.

    Each comparison gets one margin per relocated replica. Weight comparisons
    by their observed absolute reward gap to give small, noisy reversals less
    influence. Equal rewards give no directional information.
    """
    if regularization <= 0 or not np.isfinite(regularization):
        raise ValueError("A positive finite regularization is required")
    differences, prior, gaps = [], [], []
    total_pairs = 0
    for pair in pairs:
        total_pairs += 1
        left = np.asarray(pair.left_layout)
        right = np.asarray(pair.right_layout)
        native = np.asarray(pair.native_layout)
        features = np.asarray(pair.features, dtype=float)
        if (left.ndim != 2 or right.shape != left.shape or native.shape != left.shape
                or features.shape != (*left.shape, len(FEATURE_NAMES))
                or not np.isfinite(features).all()
                or any(not np.isin(x, (0, 1)).all() for x in (left, right, native))
                or not np.array_equal(left.sum(1), right.sum(1))
                or not np.array_equal(left.sum(1), native.sum(1))):
            raise ValueError("Expected matched, equal-replica placements and finite features")
        delta = left.astype(float) - right.astype(float)
        moves = np.abs(delta).sum() / 2
        gap = float(pair.left_reward) - float(pair.right_reward)
        if not np.isfinite(gap):
            raise ValueError("Both physical rewards must be finite")
        if moves == 0 or abs(gap) <= 1e-12:
            continue
        direction = np.sign(gap) / moves
        differences.append(np.einsum("kn,knf->f", delta, features) * direction)
        prior.append(float((delta * native).sum()) * direction)
        gaps.append(abs(gap))

    report = dict(pairs=total_pairs, informative_pairs=len(gaps), regularization=regularization)
    if gaps:
        def tensor(values):
            return torch.as_tensor(np.asarray(values), dtype=head.weight.dtype, device=head.weight.device)

        design, offset, measured = map(tensor, (differences, prior, gaps))
        importance = measured / measured.mean()

        def objective():
            margins = offset + design @ head.weight
            return (importance * F.softplus(-margins)).mean() + regularization * head.weight.square().sum() / 2

        def diagnostics():
            with torch.no_grad():
                margins = offset + design @ head.weight
                return dict(loss=float(objective()), correct=int((margins > 0).sum().item()))

        # Only the residual coefficients enter the optimizer. The native D, S,
        # T and the simulator cannot receive gradients through this objective.
        optimizer = torch.optim.LBFGS([head.weight], max_iter=100,
                                      tolerance_grad=1e-9, line_search_fn="strong_wolfe")

        def closure():
            optimizer.zero_grad()
            loss = objective()
            loss.backward()
            return loss

        report["before"] = diagnostics()
        optimizer.step(closure)
        report["after"] = diagnostics()
    report["coefficients"] = dict(zip(FEATURE_NAMES, head.weight.detach().cpu().tolist(), strict=True))
    return report
