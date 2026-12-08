"""A trainable node score for stage dispatch, expressed in seconds."""
from contextlib import contextmanager
from dataclasses import dataclass
from unittest.mock import patch

import numpy as np

from research.DST_ZERO_FRONTIER.dispatch_forecast import cpu_finish_and_externality


@dataclass(frozen=True)
class DispatchWeights:
    chain: float = 1.
    externality: float = 1.
    inbound: float = 1.

    def __post_init__(self):
        values = (self.chain, self.externality, self.inbound)
        if not np.all(np.isfinite(values)) or min(values) < 0.:
            raise ValueError("Dispatch coefficients must be finite and nonnegative")


class DispatchCost:
    """Uses installed replicas, present work and the current request's service chain."""
    def __init__(self, weights=DispatchWeights()):
        self.weights = weights
        self.world = None
        self.layout = None
        self.tail = {}

    def remaining_chain(self, sim, service, index):
        # Key by the actual matrix, since a simulator can replace its placement.
        matrix = sim.deployment.tobytes()
        if self.world is not sim.w or self.layout != matrix:
            self.world = sim.w
            self.layout = matrix
            self.tail.clear()
        if service not in self.tail:
            chain = sim.c.services[service]
            suffix = np.zeros((len(chain), len(sim.cpu)))
            for i in range(len(chain) - 2, -1, -1):
                stage = chain[i + 1]
                work, size = sim.w.stages[stage, :2]
                hosts = np.flatnonzero(sim.deployment[stage])
                transfer = size * sim.w.path_seconds_per_mbit[:, hosts]
                compute = work / sim.w.nodes[hosts, 0]
                suffix[i] = np.min(transfer + compute + suffix[i + 1, hosts], axis=1)
            self.tail[service] = suffix
        return self.tail[service][index]

    def components(self, sim, request, obs, mask):
        """Columns: own transfer + CPU finish, unloaded suffix, resident externality, inbound CPU time.

        Rows outside the deployment mask are zero for numerical operations on the features.
        Only scores() should be used to select among nodes.
        """
        service = request.arrival.service
        stage = sim.c.services[service][request.index]
        if not np.array_equal(mask, sim.deployment[stage]):
            raise ValueError("Legal schedule mask differs from active placement")
        if not np.any(mask):
            raise ValueError("Stage has no legal execution node")
        work, size = sim.w.stages[stage, :2]
        transfer = size * sim.w.path_seconds_per_mbit[request.source] + np.expm1(obs[:, 18])
        values = np.zeros((len(mask), 4))
        values[:, 0] = transfer
        values[:, 1] = self.remaining_chain(sim, service, request.index)
        values[:, 3] = sim.inflight_cpu / sim.w.nodes[:, 0]
        for node in np.flatnonzero(mask):
            own, others = cpu_finish_and_externality(sim.cpu[node], sim.now, transfer[node], work,
                                                     sim.cpu_allocator, sim.cpu_reference_work)
            values[node, 0] += own
            values[node, 2] = others
        values[~mask] = 0.
        return values

    def scores(self, sim, request, obs, mask):
        values = self.components(sim, request, obs, mask)
        weights = (1., self.weights.chain, self.weights.externality, self.weights.inbound)
        return np.where(mask, values @ weights, np.inf)

    def choose(self, sim, request, obs, mask):
        if np.count_nonzero(mask) == 1:
            return int(np.argmax(mask))
        return int(np.argmin(self.scores(sim, request, obs, mask)))


@contextmanager
def policy_context(learner, weights):
    """Install a frozen fitted S for the native joint rollout."""
    from scripts import exp088_run as physics

    cost = DispatchCost(weights)
    current = []

    class ObservedSimulator(physics.ForkableMeasuredSimulator):
        def ready(self, request, previous=None):
            current.append((self, request))
            try:
                return super().ready(request, previous)
            finally:
                current.pop()

    def scheduler(rng, epsilon=0.):
        if epsilon:
            raise ValueError("Frozen dispatch evaluation requires epsilon=0")

        def select(obs, mask):
            sim, request = current[-1]
            action = cost.choose(sim, request, obs, mask)
            learner.s.actions += 1
            return action

        return select

    with patch.object(physics, 'ForkableMeasuredSimulator', ObservedSimulator), \
            patch.object(learner.s, 'scheduler', scheduler):
        yield
