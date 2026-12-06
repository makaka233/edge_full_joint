"""Read the live event queue at a deployment decision, without advancing it."""

from dataclasses import dataclass, replace

import numpy as np
import torch


def feature_count(nodes, stages, links):
    return 4*nodes + 5*stages + links


@dataclass(frozen=True)
class PlacementResources:
    cpu_work: np.ndarray
    cpu_jobs: np.ndarray
    inflight_work: np.ndarray
    inflight_jobs: np.ndarray
    wired_work: np.ndarray

    def as_log(self):
        return {key: value.tolist() for key, value in vars(self).items()}


def capture_resources(env, sim):
    """Use stage IDs from running CPU jobs and dispatches still in transit."""
    cpu_work = np.zeros((env.K, env.N))
    cpu_jobs = np.zeros_like(cpu_work, dtype=int)
    inflight_work = np.zeros_like(cpu_work)
    inflight_jobs = np.zeros_like(cpu_jobs)
    wired_work = np.zeros(len(env.w.directed))
    if sim is not None:
        if sim.cpu_requests is None:
            raise ValueError('Resource capture requires dispatch tracking from bootstrap')
        for n, resource in enumerate(sim.cpu):
            for job in resource.jobs.values():
                if job.stage_id < 0:
                    raise AssertionError('A running CPU job lacks its deployment stage')
                cpu_work[job.stage_id, n] += max(0., job.remaining-job.rate*(sim.now-resource.last))
                cpu_jobs[job.stage_id, n] += 1
        for request in sim.requests:
            if request.pending is None or request.id in sim.cpu_requests:
                continue
            stage = env.c.services[request.arrival.service][request.index]
            inflight_work[stage, request.destination] += env.w.stages[stage, 0]
            inflight_jobs[stage, request.destination] += 1
        wired_work = np.asarray([edge.outstanding() for edge in sim.wired])
    return PlacementResources(cpu_work, cpu_jobs, inflight_work, inflight_jobs, wired_work)


def resource_features(env, state, demand):
    """Identity-ordered node/stage/link features, normalized without clipping."""
    cpu = env.w.nodes[:, 0]
    old = env.old
    offered = demand.sum(0)[env.w.stage_service]*env.w.stages[:, 0]
    counts = old.sum(1)
    node_seconds = state.cpu_work.sum(0)/cpu
    stage_cpu = (state.cpu_work/cpu).max(1)
    stage_wire = (state.inflight_work/cpu).max(1)
    share = (offered/np.maximum(counts, 1))@old/cpu
    legal_seconds = (old*node_seconds).max(1)
    single_pressure = np.divide(offered, old@cpu, out=np.zeros(env.K), where=counts==1)
    link_seconds = state.wired_work/np.asarray([edge[2] for edge in env.w.directed])

    def scaled(values, reference):
        return np.log1p(values)/np.log1p(reference)

    nodes = np.stack((scaled(node_seconds, 5.), scaled(state.cpu_jobs.sum(0), 16.),
                      scaled(state.inflight_work.sum(0)/cpu, 5.), scaled(share, 1.)), axis=1)
    stages = np.stack((scaled(legal_seconds, 5.), scaled(stage_cpu, 5.), scaled(stage_wire, 5.),
                       scaled(single_pressure, 1.), scaled((state.cpu_jobs+state.inflight_jobs).sum(1), 16.)), axis=1)
    return torch.tensor(np.concatenate((nodes.ravel(), stages.ravel(), scaled(link_seconds, 2.))), dtype=torch.float32)


def _snapshot(value):
    result = np.array(value, copy=True)
    result.setflags(write=False)
    return result


@dataclass(frozen=True)
class DispatchContext:
    """Raw operands for the frozen EXP116 24-column observation at one dispatch."""
    time: float
    request_id: int
    access: int
    source: int
    service: int
    stage: int
    next_stage: int | None
    version: int
    matrix: np.ndarray
    observation: np.ndarray
    stage_work_rate: np.ndarray
    remaining: np.ndarray
    inbound: np.ndarray
    wire_seconds: np.ndarray
    action: int | None = None

    @classmethod
    def capture(cls, sim, request, observation):
        if (observation.shape != (sim.c.n, 24) or not sim.competition_context
                or not getattr(sim.c, 's_next_context', False)):
            raise ValueError('EXP127 requires the original 24-column competition observation')
        service = request.arrival.service
        chain = sim.c.services[service]
        stage = chain[request.index]
        next_stage = chain[request.index + 1] if request.index + 1 < len(chain) else None
        work_rate = sim.w.node_demand().sum(0)[sim.w.stage_service] * sim.w.stages[:, 0]
        return cls(sim.now, request.id, request.arrival.access, request.source, service, stage,
                   next_stage, sim.version, _snapshot(sim.deployment), _snapshot(observation),
                   _snapshot(work_rate), _snapshot([res.outstanding() for res in sim.cpu]),
                   _snapshot(sim.inflight_cpu),
                   _snapshot(np.array([res.outstanding() for res in sim.wired]) / sim.link_capacity))


class DispatchPanel:
    """One deterministically sampled ready-decision per stage and half-window."""
    def __init__(self, start, end):
        self.start, self.end = start, end
        self.slots = {}

    def record(self, sim, request, observation):
        if not self.start <= sim.now < self.end:
            return
        stage = sim.c.services[request.arrival.service][request.index]
        slot = (stage, int(sim.now >= (self.start + self.end) / 2))
        # A fixed hash permutation of request IDs, independent of actions and outcomes.
        priority = ((request.id * 2654435761) ^ (stage * 2246822519)) & 0xffffffff
        old = self.slots.get(slot)
        if old is None or priority < old[0]:
            self.slots[slot] = priority, DispatchContext.capture(sim, request, observation)

    def record_action(self, sim, request):
        stage = sim.c.services[request.arrival.service][request.index]
        slot = (stage, int(sim.now >= (self.start + self.end) / 2))
        record = self.slots.get(slot)
        if record is not None and record[1].request_id == request.id and record[1].action is None:
            priority, context = record
            self.slots[slot] = priority, replace(context, action=request.destination)

    def contexts(self):
        return tuple(self.slots[key][1] for key in sorted(self.slots))


class DispatchObservations:
    """Cache invariant fields, then rebuild all seven deployment-dependent columns."""
    def __init__(self, world, contexts, stage_work_rate=None):
        self.world = world
        self.contexts = tuple(contexts)
        self.work_rate = stage_work_rate
        self.next_costs = []
        for ctx in self.contexts:
            if ctx.next_stage is None:
                self.next_costs.append(None)
                continue
            w, bits = world.stages[ctx.next_stage, :2]
            wire = world.path_seconds_per_mbit * bits
            compute = w / world.nodes[:, 0]
            joint = (wire + world.path_incidence @ ctx.wire_seconds
                     + (ctx.remaining + ctx.inbound + w) / world.nodes[:, 0])
            self.next_costs.append((wire, wire + compute, joint))

    def build(self, deployments):
        x = np.asarray(deployments, dtype=bool)
        count, _, nodes = x.shape
        obs = np.empty((count, len(self.contexts), nodes, 24), dtype=np.float32)
        totals = np.maximum(x @ self.world.nodes[:, 0], 1e-12)
        transposed = x.transpose(0, 2, 1)
        for index, ctx in enumerate(self.contexts):
            work = ctx.stage_work_rate if self.work_rate is None else self.work_rate
            stage_pressure = work / totals
            node_pressure = (transposed @ stage_pressure[..., None])[..., 0]
            row = obs[:, index]
            row[:] = ctx.observation
            row[..., 7] = x[:, ctx.stage]
            row[..., 20] = np.log1p(node_pressure)
            row[..., 21] = np.log1p(stage_pressure[:, ctx.stage, None])
            if ctx.next_stage is not None:
                mask = x[:, ctx.next_stage]
                wire, solo, joint = self.next_costs[index]
                row[..., 12] = mask
                row[..., 13] = np.where(mask[:, None], wire, np.inf).min(axis=2)
                row[..., 14] = np.where(mask[:, None], solo, np.inf).min(axis=2)
                row[..., 22] = np.log1p(np.where(mask[:, None], joint, np.inf).min(axis=2))
        return obs


def counterfactual_s_observation(world, context, deployment):
    """Reconstruct a decision without mutating a simulator."""
    x = np.asarray(deployment)
    if (x.shape != context.matrix.shape or not np.isin(x, (0, 1)).all()
            or not x.any(1).all() or np.any(x.T @ world.stages[:, 3:5] > world.nodes[:, 1:3] + 1e-8)):
        raise ValueError('Expected a complete legal deployment')
    return DispatchObservations(world, (context,)).build(x[None])[0, 0], x[context.stage].astype(bool)
