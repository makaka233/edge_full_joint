"""A direct Gaussian on stage/host scores; only coverage and resource fit constrain the layout."""
from dataclasses import replace

import numpy as np
import torch
from torch import nn

from edge_d._engine.edge_rl.deployment import can_complete
from edge_d.placement import Placement
from edge_joint.lifecycle_learning import PlannedPlacementPolicy


class DirectMatrixPolicy(nn.Module):
    """Each pair has its own learnable intercept plus a shared observation-dependent score."""

    plan_feature_dim = PlannedPlacementPolicy.plan_feature_dim
    feature_dim = 39
    features = staticmethod(PlannedPlacementPolicy.features)

    def __init__(self, stages=28, nodes=32):
        super().__init__()
        self.stages, self.nodes = stages, nodes
        self.cell_bias = nn.Parameter(torch.empty(stages, nodes))
        self.skip = nn.Linear(self.feature_dim, 1, bias=False)
        self.network = nn.Sequential(nn.Linear(self.feature_dim, 24), nn.Tanh(), nn.Linear(24, 1, bias=False))
        self.finish = nn.Parameter(torch.zeros(()))
        nn.init.normal_(self.cell_bias, std=.75)
        nn.init.zeros_(self.skip.weight)
        nn.init.xavier_uniform_(self.network[-1].weight, gain=.05)

    def mean_from_features(self, base, live=None):
        if base.shape[-3:] != (self.stages, self.nodes, self.feature_dim):
            raise ValueError("Expected one observed feature vector per stage/host cell")
        scores = self.cell_bias + (self.skip(base) + self.network(base)).squeeze(-1) - self.finish
        return scores.flatten(-2)

    def forward(self, env):
        return self.mean_from_features(self.features(env))

    def specification(self):
        return dict(kind="direct-matrix", version=1, stages=self.stages, nodes=self.nodes,
                    features=self.feature_dim)


def decode_scores(env, scores):
    """Submit the actor's ranked cells subject to stage coverage and RAM/SSD.

    A target feasible binary matrix is reachable by assigning its cells positive
    scores and all others negative scores. Its own cells suffice to cover every stage
    and fit in any order. Equal scores use stable stage-major, then node-major order.
    """
    shape = (env.K, env.N)
    values = np.asarray(scores, dtype=float)
    if values.shape not in (shape, (env.K * env.N,)) or not np.isfinite(values).all():
        raise ValueError("Expected a finite score for every stage/host cell")
    values = values.reshape(-1)
    order = np.argsort(-values, kind="stable")
    sizes = np.asarray(env.spec, dtype=float)
    capacity = np.asarray(env.capacity, dtype=float)
    if sizes.ndim != 2 or capacity.shape != (env.N, sizes.shape[1]) or sizes.shape[0] != env.K:
        raise ValueError("Incompatible stage footprints and host capacities")

    def cover(*, certify):
        matrix = np.zeros(shape, dtype=bool)
        free = capacity.copy()
        missing = np.ones(env.K, dtype=bool)
        remaining = env.K
        for index in order:
            stage, node = divmod(int(index), env.N)
            if not missing[stage] or np.any(sizes[stage] > free[node] + 1e-9):
                continue
            matrix[stage, node] = True
            if certify and not can_complete(env.w, matrix):
                matrix[stage, node] = False
                continue
            missing[stage] = False
            remaining -= 1
            free[node] -= sizes[stage]
            if remaining == 0:
                break
        return matrix, free, remaining

    matrix, free, remaining = cover(certify=False)
    fallback = bool(remaining)
    if fallback:
        # Retry the same score order. Ask only whether a proposed placement leaves
        # a feasible completion. The feasibility solver never supplies any actions.
        matrix, free, remaining = cover(certify=True)
        if remaining:
            raise ValueError("No legal layout covers every stage")
    for index in order:
        if values[index] <= 0:
            break
        stage, node = divmod(int(index), env.N)
        if not matrix[stage, node] and np.all(sizes[stage] <= free[node] + 1e-9):
            matrix[stage, node] = True
            free[node] -= sizes[stage]
    if np.any(matrix.T @ sizes > capacity + 1e-7):
        raise AssertionError("Learned placement exceeds host resources")
    return Placement(matrix, fallback, None, None)


def install(learner, *, restoring=False):
    """Switch the placement actor and its optimizer, retaining all S/T state."""
    if isinstance(learner.d, DirectMatrixPolicy):
        return learner.d
    if learner.arm != "multi" or (not restoring and (learner.d_updates or learner.dopt.state)):
        raise ValueError("Install direct placement on a fresh multi-stage D learner")
    from edge_joint.matched_service import key
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(key(learner.seed, "D_direct_matrix"))
        learner.d = DirectMatrixPolicy()
    learner.cfg = replace(learner.cfg, d_actor="direct-matrix", location_transform=None)
    learner.dopt = torch.optim.Adam(learner.d.parameters(), lr=learner.cfg.d_lr)
    return learner.d
