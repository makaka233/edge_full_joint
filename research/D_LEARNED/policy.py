"""A direct Gaussian on stage/host scores; only coverage and resource fit constrain the layout."""
from dataclasses import replace
from statistics import NormalDist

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


class PriorFreeMatrixPolicy(DirectMatrixPolicy):
    """A randomly initialized independent logit per cell and trainable raw-observation readouts."""

    feature_dim = 11

    def __init__(self):
        super().__init__()
        self.initial_active_probability = .5
        self.centered_initial_scores = False
        nn.init.zeros_(self.network[-1].weight)

    @staticmethod
    def features(env):
        # No computed routing, delay, headroom, desirability or service-plan scores.
        # log1p changes numerical units only; every observation readout starts at zero.
        w = env.w
        shape = (env.K,env.N)
        stage = np.column_stack((w.stages[:,:3],env.spec))
        node = np.column_stack((w.nodes[:,0],w.nodes[:,3],env.capacity))
        payload = [np.broadcast_to(np.log1p(col)[:,None],shape) for col in stage.T]
        payload.extend(np.broadcast_to(np.log1p(col)[None,:],shape) for col in node.T)
        payload.extend((np.log1p(w.node_demand()[:,w.stage_service].T),env.old))
        return torch.as_tensor(np.stack(payload,axis=-1),dtype=torch.float32)

    def specification(self):
        spec = dict(kind='prior-free-matrix',version=1,stages=self.stages,nodes=self.nodes,
                    features=self.feature_dim,initial_active_probability=self.initial_active_probability)
        if self.centered_initial_scores:
            spec['centered_initial_scores'] = True
        return spec


def install(learner, *, restoring=False):
    """Switch the placement actor and its optimizer, retaining all S/T state."""
    return _install(learner,DirectMatrixPolicy,restoring,.5)


def center_initial_cell_scores(scores):
    """Remove chance row and column offsets once, retaining the scale of the Gaussian sample."""
    residual = scores - scores.mean(0, keepdim=True) - scores.mean(1, keepdim=True) + scores.mean()
    return residual * (scores.std(unbiased=False) / residual.std(unbiased=False))


def install_prior_free(learner, *, restoring=False, initial_active_probability=.5, centered_initial_scores=False):
    """The optional initial propensity shifts only the learned finish parameter on creation."""
    if not 0 < initial_active_probability < 1:
        raise ValueError('Initial active probability must be strictly between zero and one')
    return _install(learner,PriorFreeMatrixPolicy,restoring,float(initial_active_probability),centered_initial_scores)


def _install(learner, model, restoring, probability, centered=False):
    if type(learner.d) is model:
        if model is PriorFreeMatrixPolicy and (learner.d.initial_active_probability != probability or
                                                learner.d.centered_initial_scores != centered):
            if not restoring:
                raise ValueError('Cannot reinitialize an existing deployment policy')
            learner.d.initial_active_probability = probability
            learner.d.centered_initial_scores = centered
        return learner.d
    if learner.arm != "multi" or (not restoring and (learner.d_updates or learner.dopt.state)):
        raise ValueError("Install direct placement on a fresh multi-stage D learner")
    from edge_joint.matched_service import key
    with torch.random.fork_rng(devices=[]):
        seed = key(learner.seed, "D_direct_matrix")
        torch.manual_seed(seed)
        original = DirectMatrixPolicy()
        if model is DirectMatrixPolicy:
            learner.d = original
        else:
            # Match exactly the native individual IID logits even though the new
            # input dimension differs. No resource-dependent output is copied.
            torch.manual_seed(seed)
            learner.d = PriorFreeMatrixPolicy()
            learner.d.initial_active_probability = probability
            with torch.no_grad():
                learner.d.centered_initial_scores = centered
                scores = center_initial_cell_scores(original.cell_bias) if centered else original.cell_bias
                learner.d.cell_bias.copy_(scores)
                learner.d.finish.fill_(-.75*NormalDist().inv_cdf(probability))
    learner.cfg = replace(learner.cfg, d_actor=learner.d.specification()['kind'], location_transform=None)
    learner.dopt = torch.optim.Adam(learner.d.parameters(), lr=learner.cfg.d_lr)
    return learner.d
