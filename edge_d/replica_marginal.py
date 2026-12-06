"""One-shot optional-replica forecasts. No event simulation or optimizer."""
from dataclasses import dataclass
import hashlib
import time

import numpy as np
import torch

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


def frozen_s_probabilities(agent, observations, epsilon):
    """Apply the original online team_q, legal mask and first-index argmax."""
    if not 0. <= epsilon <= 1. or observations.shape[-1] != 24:
        raise ValueError('Expected original S features and epsilon in [0,1]')
    shape = observations.shape
    x = torch.as_tensor(observations.reshape(-1, *shape[-2:]), device=agent.device)
    mask = x[..., 7] > .5
    if not mask.any(1).all():
        raise ValueError('Empty legal action set')
    with torch.no_grad():
        q = agent.team_q(x).masked_fill(~mask, -1e9)
        greedy = q.argmax(dim=1)
        if not torch.isfinite(q).all() or not mask.gather(1, greedy[:, None]).all():
            raise ValueError('Frozen S produced invalid execution scores')
        probability = epsilon * mask.double() / mask.sum(dim=1, keepdim=True)
        probability.scatter_add_(1, greedy[:, None],
                                 torch.full_like(probability[:, :1], 1. - epsilon))
    return probability.cpu().numpy().reshape(shape[:-1]), greedy.cpu().numpy().reshape(shape[:-2])


@dataclass(frozen=True)
class ReplaySupport:
    legal: np.ndarray
    executed: np.ndarray
    samples: int

    @classmethod
    def from_columns(cls, stages, masks, actions, stage_count):
        legal = np.zeros((stage_count, masks.shape[1]), dtype=np.int64)
        executed = np.zeros_like(legal)
        np.add.at(legal, stages, masks)
        np.add.at(executed, (stages, actions), 1)
        return cls(legal, executed, len(stages))


@dataclass(frozen=True)
class DeploymentResponse:
    current_id: str
    candidate_id: str
    stage_node_rate_delta: np.ndarray | None
    link_visit_rate_delta: np.ndarray | None
    solo_saving: float | None
    cpu_saving: float | None
    link_saving: float | None
    holding_delta: float
    switch: float
    coverage: dict


def _validate_matrix(env, matrix):
    x = np.asarray(matrix)
    if (x.shape != (env.K, env.N) or not np.isin(x, (0, 1)).all() or not x.any(1).all()
            or np.any(x.T @ env.spec > env.capacity + 1e-8)):
        raise ValueError('Conditioned scoring requires a complete legal deployment')
    return x.astype(bool, copy=False)


class ConditionedReplicaScorer:
    """A-class responses: unchanged decision sources and pre-decision resource states."""
    batch_size = 8

    def __init__(self, env, contexts, demand, agent, *, epsilon=0., live=None, horizon=24., support=None):
        from edge_joint.placement_state import DispatchObservations

        demand = np.asarray(demand, dtype=float)
        if (demand.shape != (env.N, len(env.w.c.services)) or not np.isfinite(demand).all()
                or (demand < 0.).any() or not np.isfinite(horizon) or horizon <= 0.
                or not 0. <= epsilon <= 1.):
            raise ValueError('Invalid demand, epsilon or forecast window')
        self.env, self.agent, self.epsilon, self.horizon, self.support = env, agent, epsilon, horizon, support
        self.total = float(demand.sum())
        contexts = tuple(ctx for ctx in contexts if demand[ctx.access, ctx.service] > 0.)
        self.contexts = contexts
        world = env.w
        self.offered = demand[:, world.stage_service].T
        self.counts = np.zeros_like(self.offered, dtype=int)
        self.stages = np.array([c.stage for c in contexts], dtype=int)
        access = np.array([c.access for c in contexts], dtype=int)
        np.add.at(self.counts, (self.stages, access), 1)
        self.weights = self.offered[self.stages, access] / self.counts[self.stages, access]
        self.prev = {dest: src for chain in world.c.services for src, dest in zip(chain, chain[1:])}
        self.predictor = DispatchObservations(world, contexts, demand.sum(0)[world.stage_service] * world.stages[:, 0])
        source = np.array([c.source for c in contexts], dtype=int)
        self.hops = wire_hops(world)[source]
        self.edges = len(world.directed)
        work, bits = world.stages[:, :2].T
        self.cpu_time = work[:, None] / world.nodes[:, 0]
        self.wire_time = bits[:, None] / np.array([e[2] for e in world.directed])
        self.cpu_weight = 1. / (1. + work[:, None] / work.min())
        self.wire_weight = np.sqrt(bits[:, None])
        self.live_cpu = np.zeros(env.N) if live is None else live.cpu
        self.live_wire = np.zeros(self.edges) if live is None else live.wired
        self.profile = dict(forward_calls=0, observations=0, context_build_seconds=0.,
                            inference_seconds=0., resource_seconds=0.)

    def coverage(self):
        covered = self.counts > 0
        return dict(contexts=len(self.contexts), actual_dispatches=sum(c.action is not None for c in self.contexts),
                    policy_version=None if self.agent is None else self.agent.version,
                    resource_q_prior=None if self.agent is None else self.agent.resource_q_prior,
                    observed_versions=sorted({c.version for c in self.contexts}),
                    epsilon=self.epsilon, observed_stage_access=int(covered.sum()),
                    positive_stage_access=int((self.offered > 0.).sum()),
                    covered_arrival_rate_by_stage=(covered * self.offered).sum(1).tolist(),
                    sample_count_by_stage=self.counts.sum(1).tolist(),
                    covered_service_stage_source=sorted({(c.service, c.stage, c.source) for c in self.contexts}),
                    replay_samples=None if self.support is None else self.support.samples,
                    unknown=('unseen access/queue/placement strata, carried work outcomes, downstream source '
                             'changes, future queues and other requests’ adaptive responses'))

    def availability(self, stage):
        if self.total <= 0.: return 'no_demand'
        if self.agent is None: return 'missing_current_s'
        if not self.contexts: return 'missing_raw_dispatch_contexts'
        required = [stage] + ([self.prev[stage]] if stage in self.prev else [])
        if not all(self.counts[j].any() for j in required):
            return 'missing_stage_or_predecessor_context'
        return 'fixed_context_only'

    def _responses(self, deployments):
        start = time.perf_counter()
        observations = self.predictor.build(deployments)
        self.profile['context_build_seconds'] += time.perf_counter() - start
        start = time.perf_counter()
        probabilities, greedy = frozen_s_probabilities(self.agent, observations, self.epsilon)
        self.profile['inference_seconds'] += time.perf_counter() - start
        self.profile['forward_calls'] += 1
        self.profile['observations'] += len(deployments) * len(self.contexts)
        return probabilities, greedy

    def _resource_totals(self, probabilities):
        start = time.perf_counter()
        env = self.env
        batch = len(probabilities)
        rate = probabilities * self.weights[:, None]
        cpu = np.zeros((batch, env.K, env.N))
        batch_axis = np.arange(batch)[:, None, None]
        np.add.at(cpu, (batch_axis, self.stages[:, None], np.arange(env.N)), rate)
        stride = self.edges + 1
        index = ((batch_axis[..., None] * env.K + self.stages[None, :, None, None]) * stride
                 + self.hops)
        wire = np.bincount(index.ravel(), weights=np.broadcast_to(rate[..., None], index.shape).ravel(),
                           minlength=batch * env.K * stride).reshape(batch, env.K, stride)[..., :self.edges]
        solo = (cpu * self.cpu_time).sum((1, 2)) + (wire * self.wire_time).sum((1, 2))
        cpu_extra = competition_seconds(cpu, self.cpu_time, self.cpu_weight, self.live_cpu, self.horizon)
        wire_extra = competition_seconds(wire, self.wire_time, self.wire_weight, self.live_wire, self.horizon)
        self.profile['resource_seconds'] += time.perf_counter() - start
        return np.column_stack((solo, cpu_extra, wire_extra)), cpu, wire

    def score(self, matrix, strength):
        env = self.env
        x = _validate_matrix(env, matrix)
        free = env.capacity - x.T @ env.spec
        rows = np.argwhere(~x & (env.spec[:, None] <= free[None] + 1e-9).all(2))
        holding = marginal_holding(env)
        bonus = np.zeros_like(holding)
        audit, eligible = [], []
        for stage, node in rows.tolist():
            reason = self.availability(stage)
            if reason == 'fixed_context_only':
                eligible.append((stage, node))
            else:
                audit.append(dict(stage=stage, node=node, status=reason, holding=holding[stage, node],
                                  estimated_reward=None))
        if not eligible:
            return bonus, audit
        base, original = self._responses(x[None])
        baseline = self._resource_totals(base)[0][0]
        for offset in range(0, len(eligible), self.batch_size):
            positions = np.asarray(eligible[offset:offset + self.batch_size], dtype=int)
            stage, node = positions.T
            variants = np.broadcast_to(x, (len(stage), *x.shape)).copy()
            variants[np.arange(len(stage)), stage, node] = True
            probabilities, greedies = self._responses(variants)
            totals, _, _ = self._resource_totals(probabilities)
            saving = (baseline - totals) / self.total
            reward = env.cost['delay_weight'] * saving.sum(1) - holding[stage, node]
            bonus[stage, node] = strength * np.tanh(reward / .1)
            for i, (j, n) in enumerate(positions.tolist()):
                focal = self.stages == j
                covered = self.weights[focal].sum()
                audit.append(dict(stage=j, node=n, status='fixed_context_only',
                    contexts=int(focal.sum()), chosen_probability=float(
                        probabilities[i, focal, n] @ self.weights[focal] / covered),
                    original_legal_count=sum(bool(ctx.matrix[j, n]) for ctx in self.contexts if ctx.stage == j),
                    prior_legal=None if self.support is None else int(self.support.legal[j, n]),
                    prior_executed=None if self.support is None else int(self.support.executed[j, n]),
                    outside_replay_legal_support=None if self.support is None else not bool(self.support.legal[j, n]),
                    changed_contexts=np.flatnonzero(greedies[i] != original[0]).tolist(),
                    solo_saving=saving[i, 0], cpu_saving=saving[i, 1], link_saving=saving[i, 2],
                    holding=holding[j, n], estimated_reward=reward[i]))
        return bonus, audit

    def compare(self, current, candidate):
        """Potential T input only. No timing policy, action, reward or update."""
        from edge_joint.adaptive_physics import footprint, switch_cost

        env = self.env
        x, y = _validate_matrix(env, current), _validate_matrix(env, candidate)
        identity = lambda matrix: hashlib.sha256(np.packbits(matrix).tobytes()).hexdigest()
        row = dict(current_id=identity(x), candidate_id=identity(y),
                   holding_delta=env.cost['holding_weight'] * (footprint(env, y) - footprint(env, x)),
                   switch=switch_cost(env, x, y), coverage=self.coverage())
        if not self.total or self.agent is None or not self.contexts:
            return DeploymentResponse(**row, stage_node_rate_delta=None, link_visit_rate_delta=None,
                                      solo_saving=None, cpu_saving=None, link_saving=None)
        probabilities, _ = self._responses(np.stack((x, y)))
        cost, cpu, wire = self._resource_totals(probabilities)
        solo, cpu_extra, wire_extra = (cost[0] - cost[1]) / self.total
        return DeploymentResponse(**row, stage_node_rate_delta=cpu[1]-cpu[0], link_visit_rate_delta=wire[1]-wire[0],
                                  solo_saving=solo, cpu_saving=cpu_extra, link_saving=wire_extra)
