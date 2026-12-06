"""One-shot optional-replica forecasts. No event simulation or optimizer."""
from dataclasses import dataclass

import numpy as np

from .world import ResourceFeatures


@dataclass(frozen=True)
class LiveCompetition:
    cpu: np.ndarray
    wired: np.ndarray

    @classmethod
    def capture(cls, sim, horizon=24.):
        """Read advancing jobs at sim.now without settling or moving any work."""
        if not np.isfinite(horizon) or horizon <= 0.:
            raise ValueError('Expected a positive finite forecast window')
        def equivalent(resources, weight):
            values = []
            for resource in resources:
                work = np.array([max(0., j.remaining - j.rate * (sim.now - resource.last))
                                 for j in resource.jobs.values()])
                area = np.minimum(work / (resource.capacity * horizon), 1.)
                values.append(float(weight(work) @ area))
            return np.asarray(values)
        if sim.cpu_allocator != 'finish_pf':
            raise ValueError('Marginal proxy is registered for finish_pf only')
        ref = sim.cpu_reference_work
        return cls(equivalent(sim.cpu, lambda w: 1. / (1. + w / ref)),
                   equivalent(sim.wired, np.sqrt))


class SerialPaths:
    """Min-plus prefix/suffix with deterministic first-index tie breaking."""

    def __init__(self, allowed, solo_cpu, solo_wire):
        length, nodes = allowed.shape
        self.nodes = np.arange(nodes)
        self.parent = [None]
        self.forward = [solo_wire[0] + solo_cpu[0][None, :]]
        for j in range(1, length):
            prior = np.where(allowed[j - 1], self.forward[-1], np.inf)
            transition = prior[:, :, None] + solo_wire[j][None, :, :]
            self.parent.append(transition.argmin(axis=1))
            self.forward.append(transition.min(axis=1) + solo_cpu[j])
        self.suffix = [None] * length
        self.child = [None] * length
        self.suffix[-1] = np.zeros(nodes)
        for j in range(length - 2, -1, -1):
            tail = np.where(allowed[j + 1], solo_cpu[j + 1] + self.suffix[j + 1], np.inf)
            choices = solo_wire[j + 1] + tail[None, :]
            self.child[j] = choices.argmin(axis=1)
            self.suffix[j] = choices.min(axis=1)
        end = np.where(allowed[-1], self.forward[-1], np.inf)
        self.base_seconds = end.min(axis=1)
        self.base = self._paths(length - 1, end.argmin(axis=1)[None, :])[0]

    def _paths(self, stage, nodes):
        paths = np.empty((*nodes.shape, len(self.forward)), dtype=int)
        paths[..., stage] = nodes
        for j in range(stage, 0, -1):
            paths[..., j - 1] = self.parent[j][self.nodes, paths[..., j]]
        for j in range(stage, len(self.forward) - 1):
            paths[..., j + 1] = self.child[j][paths[..., j]]
        return paths

    def forced(self, stage):
        """Rows are new-node candidates, columns are actual access sources."""
        nodes = np.broadcast_to(self.nodes[:, None], (len(self.nodes), len(self.nodes)))
        duration = (self.forward[stage] + self.suffix[stage]).T
        return self._paths(stage, nodes), duration


def wire_hops(world):
    nodes = len(world.nodes)
    edges = len(world.directed)
    width = max(1, max(len(path) for row in world.routes for path in row))
    hops = np.full((nodes, nodes, width), edges, dtype=int)
    for src, row in enumerate(world.routes):
        for dst, route in enumerate(row):
            hops[src, dst, :len(route)] = route
    return hops


def route_flows(paths, rate, hops, edges):
    """Expected visits per second, indexed by stage and CPU/link resource."""
    batch, nodes, length = paths.shape
    cpu = np.zeros((batch, length, nodes))
    wire = np.zeros((batch, length, edges))
    b = np.arange(batch)[:, None]
    previous = np.broadcast_to(np.arange(nodes), (batch, nodes))
    for step in range(length):
        current = paths[..., step]
        cpu[:, step] = np.bincount((b * nodes + current).ravel(), weights=rate.ravel(),
                                   minlength=batch * nodes).reshape(batch, nodes)
        edge = hops[previous, current]
        indices = b[..., None] * (edges + 1) + edge
        wire[:, step] = np.bincount(indices.ravel(), weights=np.broadcast_to(rate[..., None], edge.shape).ravel(),
                                    minlength=batch * (edges + 1)).reshape(batch, edges + 1)[:, :edges]
        previous = current
    return cpu, wire


def competition_seconds(rate, solo, weight, live, horizon):
    """Extra residence seconds/second of demand (solo time is excluded)."""
    weighted_overlap = (rate * solo * weight).sum(axis=-2) + live
    slowdown = np.divide(weighted_overlap[..., None, :], weight,
                         out=np.zeros_like(rate), where=weight > 0.)
    return (rate * np.minimum(horizon, solo * slowdown)).sum(axis=(-1, -2))


def marginal_holding(env):
    """Original holding footprint derivative, in Reward cost per period."""
    rate = env.cost['holding_weight'] * env.cost['resource_normalizer'] / env.N
    return rate * (env.spec[:, None, :] / env.capacity[None, :, :]).sum(axis=-1)


@dataclass(frozen=True)
class Marginal:
    solo_seconds: np.ndarray
    cpu_seconds: np.ndarray
    link_seconds: np.ndarray
    holding: np.ndarray
    reward: np.ndarray
    eligible: np.ndarray


def estimate(env, matrix, demand, live=None, horizon=24.):
    """Marginal on one fixed legal base. Positive seconds mean saving."""
    matrix = np.asarray(matrix)
    demand = np.asarray(demand, dtype=float)
    if (not np.isfinite(demand).all() or np.any(demand < 0.)
            or not np.isfinite(horizon) or horizon <= 0.):
        raise ValueError('Demand and horizon must be finite and nonnegative/positive')
    if (matrix.shape != (env.K, env.N) or not np.isin(matrix, (0,1)).all() or not matrix.any(1).all()
            or np.any(matrix.T @ env.spec > env.capacity + 1e-8)):
        raise ValueError('Marginals require a legal complete base deployment')
    matrix = matrix.astype(bool, copy=False)
    world = env.w
    links = np.asarray([capacity for _, _, capacity in world.directed])
    work, bits = world.stages[:, :2].T
    cpu_time = work[:, None] / world.nodes[None, :, 0]
    edge_time = bits[:, None] / links[None, :]
    cpu_weight = 1. / (1. + work[:, None] / work.min())
    edge_weight = np.sqrt(bits[:, None])
    holding = marginal_holding(env)
    eligible = (~matrix & (env.spec[:, None] <= (env.capacity - matrix.T @ env.spec)[None] + 1e-9).all(axis=2))
    solo_gain = np.zeros_like(holding)
    cpu_gain = np.zeros_like(holding)
    wire_gain = np.zeros_like(holding)
    total = float(demand.sum())
    if total == 0.:
        return Marginal(solo_gain, cpu_gain, wire_gain, holding, np.where(eligible, -holding, 0.), eligible)
    live_cpu = np.zeros(env.N) if live is None else live.cpu
    live_wire = np.zeros(len(links)) if live is None else live.wired
    hops = wire_hops(world)
    cpu_rate = np.zeros_like(cpu_time)
    wire_rate = np.zeros_like(edge_time)
    models = []
    for service, indices in enumerate(world.c.services):
        chain = np.asarray(indices)
        incoming = demand[:, service]
        if not incoming.any():
            continue
        link_time = bits[chain, None, None] * world.path_seconds_per_mbit[None, :, :]
        path = SerialPaths(matrix[chain], cpu_time[chain], link_time)
        counts_cpu, counts_wire = route_flows(path.base[None], incoming[None], hops, len(links))
        cpu_rate[chain] = counts_cpu[0]
        wire_rate[chain] = counts_wire[0]
        models.append((chain, incoming, path))
    base_cpu = competition_seconds(cpu_rate, cpu_time, cpu_weight, live_cpu, horizon)
    base_wire = competition_seconds(wire_rate, edge_time, edge_weight, live_wire, horizon)
    for chain, incoming, path in models:
        for local, stage in enumerate(chain):
            pick = np.flatnonzero(eligible[stage])
            if not len(pick):
                continue
            alternate, seconds = path.forced(local)
            diff = path.base_seconds[None, :] - seconds[pick]
            # Same positive-share ADD normalization as ResourceFeatures,
            # applied to two coherent full-chain paths rather than stage shortcuts.
            logits = diff / ResourceFeatures.dispatch_temperature_seconds
            split = ResourceFeatures.addition_fraction(np.exp(-np.maximum(logits, 0.)),
                                                       np.exp(np.minimum(logits, 0.)))
            moved = split * incoming
            gain = (moved * diff).sum(axis=1) / total
            baseline_paths = np.broadcast_to(path.base, alternate[pick].shape)
            removed_cpu, removed_wire = route_flows(baseline_paths, moved, hops, len(links))
            added_cpu, added_wire = route_flows(alternate[pick], moved, hops, len(links))
            next_cpu = np.broadcast_to(cpu_rate, (len(pick), *cpu_rate.shape)).copy()
            next_wire = np.broadcast_to(wire_rate, (len(pick), *wire_rate.shape)).copy()
            next_cpu[:, chain] += added_cpu - removed_cpu
            next_wire[:, chain] += added_wire - removed_wire
            solo_gain[stage, pick] = gain
            cpu_gain[stage, pick] = (base_cpu - competition_seconds(
                np.maximum(next_cpu, 0.), cpu_time, cpu_weight, live_cpu, horizon)) / total
            wire_gain[stage, pick] = (base_wire - competition_seconds(
                np.maximum(next_wire, 0.), edge_time, edge_weight, live_wire, horizon)) / total
    reward = env.cost['delay_weight'] * (solo_gain + cpu_gain + wire_gain) - holding
    if not np.isfinite(reward).all():
        raise ValueError('Nonfinite optional-replica score')
    return Marginal(solo_gain, cpu_gain, wire_gain, holding, np.where(eligible, reward, 0.), eligible)


def optional_bonus(env, matrix, demand, strength, live=None, horizon=24.):
    return strength * np.tanh(estimate(env, matrix, demand, live, horizon).reward / .1)
