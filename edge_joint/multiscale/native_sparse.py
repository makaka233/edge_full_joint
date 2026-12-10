"""Sparse, native-topology fluid adapter for long-horizon *workload* propagation.

Keeps the original 28-stage service-chain order, wireless upload, the exact
fixed shortest-path indices, directed wired links and CPU capacities. A stage
completion makes the NEXT stage's scheduling choice; dispatched wired traffic
never changes destination after redeployment. The fluid approximation does NOT
recover exact individual KKT allocations, latency percentiles or deadlines.

Unlike the earlier dense OperationGraph, the transition matrix uses CSR and
has O(stages * nodes**2 * path_hops) memory, not O(operations**2).
"""
from dataclasses import dataclass
from typing import Any
import math
import numpy as np
from scipy.sparse import csr_matrix


@dataclass(frozen=True)
class SparseObservation:
    time: float
    admitted: float
    completed: float
    pending: float
    work_by_resource: np.ndarray
    service_work: np.ndarray
    conservation_error: float
    approximate: bool = True


class NativeSparseFluid:
    """Resource-work conservative surrogate over stable operation identities.

    Operation identities comprise (stage,node) CPU, (service,access) wireless,
    and (stage,source,destination,hop) directed wired. The latter retains an
    already-dispatched destination across a new deployment. Routing probabilities
    are chosen only at wireless/CPU completions, mirroring the native engine.
    """

    def __init__(self, world: Any, *, max_operations: int = 250_000):
        c = world.c
        self.world = world
        self.nodes = int(c.n)
        self.stages = int(c.k)
        self.services = tuple(tuple(int(k) for k in chain) for chain in c.services)
        if not self.services or sorted(sum((list(s) for s in self.services), [])) != list(range(self.stages)):
            raise ValueError('Each native stage must belong to one ordered service chain')
        self.stage_data = np.asarray(world.stages, dtype=float)
        self.node_data = np.asarray(world.nodes, dtype=float)
        self.directed = tuple(world.directed)
        self.routes = world.routes
        if (self.stage_data.shape[0] != self.stages or self.node_data.shape[0] != self.nodes
                or np.any(self.stage_data[:, :2] <= 0) or np.any(self.node_data[:, [0, 3]] <= 0)):
            raise ValueError('Invalid native CPU, stage or wireless capacities')
        self.capacities = np.array(
            [*self.node_data[:, 0], *(float(e[2]) for e in self.directed),
             *self.node_data[:, 3]], dtype=float)
        if not np.isfinite(self.capacities).all() or np.any(self.capacities <= 0):
            raise ValueError('Invalid physical resource capacities')
        n, k = self.nodes, self.stages
        self.cpu = np.arange(k*n, dtype=np.int64).reshape(k, n)
        p = k*n
        self.wireless = np.arange(p, p+len(self.services)*n, dtype=np.int64).reshape(len(self.services), n)
        p += self.wireless.size
        resource = [int(node) for stage in range(k) for node in range(n)]
        work = [float(self.stage_data[stage, 0]) for stage in range(k) for _ in range(n)]
        resource += [n+len(self.directed)+node for service in self.services for node in range(n)]
        work += [float(self.stage_data[service[0], 1]) for service in self.services for _ in range(n)]
        self.first_on_route = {}
        stage_position = {}
        for service in self.services:
            for pos, stage in enumerate(service):
                stage_position[stage] = pos
        max_hops = max(len(self.routes[src][dst]) for src in range(n) for dst in range(n))
        phase_stride = max_hops + 1
        ranks = [1 + stage_position[stage]*phase_stride+max_hops for stage in range(k) for _ in range(n)]
        ranks += [0] * (len(self.services)*n)
        self.link_ops = {}
        self.next_hop = {}
        # Every possible source/destination pair exists, so previously routed
        # requests do not become invalid when new placement forbids old target.
        for stage in range(k):
            for src in range(n):
                for dst in range(n):
                    path = tuple(int(x) for x in self.routes[src][dst])
                    if any(edge < 0 or edge >= len(self.directed) for edge in path):
                        raise ValueError('Path refers to a missing directed link')
                    if not path:
                        self.first_on_route[stage, src, dst] = int(self.cpu[stage, dst])
                        continue
                    previous = None
                    for hop, edge in enumerate(path):
                        op = p
                        p += 1
                        resource.append(n+edge)
                        work.append(float(self.stage_data[stage, 1]))
                        ranks.append(1+stage_position[stage]*phase_stride+hop)
                        self.link_ops[stage, src, dst, hop] = op
                        if previous is not None:
                            self.next_hop[previous] = op
                        previous = op
                    self.next_hop[previous] = int(self.cpu[stage, dst])
                    self.first_on_route[stage, src, dst] = self.link_ops[stage, src, dst, 0]
        if p > max_operations:
            raise MemoryError(f'{p} sparse operations exceed configured bound {max_operations}')
        self.ranks = np.asarray(ranks, dtype=np.int64)
        self.layers = [np.flatnonzero(self.ranks==rank) for rank in sorted(set(self.ranks))]
        self.resource_of = np.asarray(resource, dtype=np.int64)
        self.work_per_job = np.asarray(work, dtype=float)
        assert len(self.resource_of) == p
        self.operation_count = p
        self.first_stage = np.asarray([s[0] for s in self.services], dtype=int)
        self.successor_stage = np.full(k, -1, dtype=int)
        for service in self.services:
            for one, next_one in zip(service, service[1:]):
                self.successor_stage[one] = next_one
        # The only adaptive routing rows are wireless completion and nonterminal
        # CPU completion. All active link hops advance along immutable paths.
        dynamic = {}
        for service in range(len(self.services)):
            for access in range(n):
                dynamic[int(self.wireless[service, access])] = (int(self.first_stage[service]), access)
        for stage in range(k):
            next_stage = self.successor_stage[stage]
            if next_stage != -1:
                for src in range(n):
                    dynamic[int(self.cpu[stage, src])] = (int(next_stage), src)
        self.dynamic_rows = dynamic
        self.dynamic_slices = {}
        indices, indptr, weights = [], [0], []
        for row in range(p):
            if row in self.next_hop:
                indices.append(self.next_hop[row]); weights.append(1.)
            elif row in dynamic:
                stage, src = dynamic[row]
                self.dynamic_slices[row] = (len(indices), len(indices)+n, stage, src)
                indices.extend(self.first_on_route[stage, src, dst] for dst in range(n))
                weights.extend([0.]*n)
            indptr.append(len(indices))
        self.indptr = np.asarray(indptr, dtype=np.int64)
        self.indices = np.asarray(indices, dtype=np.int64)
        self.kernel_data = np.asarray(weights, dtype=float)
        self.layout = None
        self.queue = np.zeros(p, dtype=float)
        self.time = 0.
        self.admitted = self.completed = self.work_served = 0.
        self.delay_area = 0.
        # The coarse queue integral loses in-step service time; track this
        # explicitly as a diagnostic, not as certified E2E or D/T credit.
        self.free_flow_latency_mass = 0.
        self._free_flow_by_operation = None
        self.steps = 0
        self.resource_served = np.zeros(len(self.capacities), dtype=float)
        self._kernel = csr_matrix((self.kernel_data.copy(), self.indices, self.indptr), shape=(p, p))
        self.age_ledger = None

    def enable_age_tracking(self, *, floors=None, max_bytes=64*1024*1024):
        """Opt into bounded lower-age tracking; cannot infer lost history later."""
        from .age_ledger import AgeLedger, DEFAULT_AGE_FLOORS
        if self.age_ledger is not None or np.any(self.queue > 1e-10):
            raise ValueError('Age tracking must start at a truly empty state')
        self.age_ledger = AgeLedger(self.operation_count,
                                    floors=DEFAULT_AGE_FLOORS if floors is None else floors,
                                    max_bytes=max_bytes)
        return self.age_ledger

    def enable_age_moments(self, *, max_bytes=16*1024*1024):
        """Enable lower-memory approximate age-moment tracking from empty state.

        Mutually exclusive with age-band mode. Not valid for tail/Reward metrics.
        """
        from .age_moments import AgeMomentLedger
        if self.age_ledger is not None or np.any(self.queue > 1e-10):
            raise ValueError('Age tracking must start at a truly empty state')
        self.age_ledger=AgeMomentLedger(self.operation_count,max_bytes=max_bytes)
        return self.age_ledger

    def set_dispatch(self, deployment: np.ndarray, probability: np.ndarray):
        """Set stage/source -> destination shares for *future* dispatches.

        No CPU hard mask or replica quota is added: only the historical stage
        coverage and RAM/SSD installation legality is checked. This is a
        measured S routing policy input, not an invented oracle scheduler.
        """
        layout = np.asarray(deployment, dtype=bool)
        p = np.asarray(probability, dtype=float)
        n = self.nodes
        if (layout.shape != (self.stages, n) or not layout.any(axis=1).all() or
                p.shape != (self.stages, n, n) or not np.isfinite(p).all() or
                np.any(p < -1e-12) or not np.allclose(p.sum(2), 1., atol=1e-9)):
            raise ValueError('Invalid deployed stage or conditional scheduling shares')
        used = layout.T @ self.stage_data[:, 3:5]
        if np.any(used > self.node_data[:, 1:3]+1e-8):
            raise ValueError('RAM/SSD deployment capacity exceeded')
        if np.any(p * (~layout[:, None, :]) > 1e-10):
            raise ValueError('Scheduling distribution directs tasks to uninstalled replicas')
        updated = self.kernel_data.copy()
        for start, end, stage, src in self.dynamic_slices.values():
            updated[start:end] = p[stage, src]
        self._kernel = csr_matrix((updated, self.indices, self.indptr),
                                  shape=(self.operation_count, self.operation_count))
        self.layout = layout.copy()
        base = self.work_per_job/self.capacities[self.resource_of]
        expected = base.copy()
        for ids in reversed(self.layers):
            if len(ids):
                expected[ids] += np.asarray(self._kernel[ids, :] @ expected).ravel()
        if not np.isfinite(expected).all() or np.any(expected <= 0):
            raise ArithmeticError('Uncontended operation delay invalid')
        self._free_flow_by_operation = expected
        # Every routing edge must progress to a later service-chain layer.
        for row in np.flatnonzero(np.diff(self.indptr)):
            targets=self.indices[self.indptr[row]:self.indptr[row+1]]
            if np.any(self.ranks[targets] <= self.ranks[row]):
                raise ArithmeticError("Native operation flow is not a DAG")

    def demands(self, rates: np.ndarray) -> np.ndarray:
        """Map per-access/per-service arrivals [node,service] to wireless entry."""
        rates = np.asarray(rates, dtype=float)
        if (rates.shape != (self.nodes, len(self.services)) or
                not np.isfinite(rates).all() or np.any(rates < 0)):
            raise ValueError('Expected nonnegative user-request rate by node and service')
        entry = np.zeros(self.operation_count)
        entry[self.wireless] = rates.T
        return entry

    def _allocate(self, dt: float) -> np.ndarray:
        """Approximate processor sharing under joint CPU/link/wireless competition.

        A group of q equal-sized requests is weighted by q*sqrt(work_per_job),
        not by sqrt(total work). Unused budgets redistribute within resources.
        No exact per-job KKT equivalence is asserted.
        """
        waiting = self.queue*self.work_per_job
        capacity_left = self.capacities*dt
        left = waiting.copy()
        total = np.zeros_like(waiting)
        weights = self.queue*np.sqrt(self.work_per_job)
        active = left > 1e-12
        for _ in range(12):
            if not np.any(active):
                break
            eligible = np.where(active, weights, 0.)
            denom = np.bincount(self.resource_of, weights=eligible, minlength=len(self.capacities))
            shares = np.divide(eligible, denom[self.resource_of], out=np.zeros_like(eligible), where=denom[self.resource_of]>0)
            per_op = shares*capacity_left[self.resource_of]
            used = np.minimum(left, per_op)
            left -= used
            total += used
            capacity_left -= np.bincount(self.resource_of, weights=used, minlength=len(self.capacities))
            capacity_left = np.maximum(capacity_left, 0.)
            active = (left>1e-12)&(capacity_left[self.resource_of]>1e-12)
            # A group with zero remaining capacity cannot progress.
            if float(used.sum()) < 1e-11:
                break
        self.resource_served += np.bincount(self.resource_of, weights=total, minlength=len(self.capacities))
        self.work_served += float(total.sum())
        return total/self.work_per_job

    def _check(self):
        pending = float(self.queue.sum())
        residual = self.admitted-self.completed-pending
        if (abs(residual) > 1e-7*max(1.,self.admitted) or
                np.any(~np.isfinite(self.queue)) or self.queue.min(initial=0.) < -1e-8):
            raise ArithmeticError('Stage-flow mass conservation failed')
        if np.any(self.resource_served < -1e-8):
            raise ArithmeticError('Invalid resource progress')
        return float(residual)

    def _dag_step(self, arrivals, dt):
        """Pass the flow through every stage within a coarse real-time segment.

        No artificial 900-second delay is introduced for each chain operation.
        Capacity shares are calculated from the unconstrained amount of work
        needed during the segment and are bounded by real resource work budgets.
        This is a conservative time-aggregated flow approximation, not a
        numerical solution for the real per-request sojourn-time distribution.
        """
        planned=self.queue+arrivals
        # The kernel is acyclic by construction, so a single layered sweep
        # computes all work that would reach each resource without congestion.
        for ids in self.layers:
            if not len(ids):continue
            planned += np.asarray(planned[ids] @ self._kernel[ids, :]).ravel()
        weights = planned*np.sqrt(self.work_per_job)
        sums = np.bincount(self.resource_of, weights=weights,
                           minlength=len(self.capacities))
        budgets = np.divide(weights, sums[self.resource_of], out=np.zeros_like(weights),
                            where=sums[self.resource_of] > 0) * (self.capacities*dt)[self.resource_of]
        # Requests whose planned resource work fits the capacity use full work;
        # congested resources approximate job-level processor-sharing weights.
        limit = np.minimum(planned, budgets/self.work_per_job)
        self.queue += arrivals
        served=np.zeros(self.operation_count)
        for ids in self.layers:
            if not len(ids):continue
            finished=np.minimum(self.queue[ids],limit[ids])
            self.queue[ids]-=finished
            served[ids]=finished
            self.queue += np.asarray(finished @ self._kernel[ids, :]).ravel()
            if self.age_ledger is not None:
                self.age_ledger.transfer(ids, finished, self._kernel)
        forwarded = np.asarray(served @ self._kernel).ravel()
        self.completed += float(served.sum()-forwarded.sum())
        workdone = served*self.work_per_job
        self.work_served += float(workdone.sum())
        self.resource_served += np.bincount(self.resource_of,weights=workdone,
                                           minlength=len(self.capacities))
        if np.any(np.bincount(self.resource_of,weights=workdone,
                             minlength=len(self.capacities)) > self.capacities*dt+1e-6):
            raise ArithmeticError('Aggregate share exceeded physical resource budget')

    def advance(self, duration, demand, *, dt=15., integration="dag"):
        if self.layout is None:
            raise ValueError('Must set deployed layout and S distribution first')
        if integration not in ("dag", "lagged"):
            raise ValueError("Unknown long-term integration mode")
        if not (math.isfinite(duration) and duration >= 0 and math.isfinite(dt) and dt > 0):
            raise ValueError('Invalid elapsed physical time')
        static = None if callable(demand) else self.demands(demand)
        left = float(duration)
        before = (self.admitted, self.completed, self.delay_area)
        while left > 1e-12:
            step = min(dt,left)
            arrivals = static if static is not None else self.demands(demand(self.time))
            old_pending = float(self.queue.sum())
            delta = arrivals*step
            self.free_flow_latency_mass += float(np.dot(
                delta[self.wireless].reshape(-1),
                self._free_flow_by_operation[self.wireless].reshape(-1)))
            self.admitted += float(delta.sum())
            if self.age_ledger is not None:
                self.age_ledger.begin(step, delta, self.queue)
            completed_before = self.completed
            if integration == "dag":
                self._dag_step(delta, step)
            else:
                self.queue += delta
                done = self._allocate(step)
                self.queue -= done
                new = np.asarray(done @ self._kernel).ravel()
                self.queue += new
                self.completed += float(done.sum()-new.sum())
                if self.age_ledger is not None:
                    self.age_ledger.transfer(np.arange(self.operation_count), done, self._kernel)
            if self.age_ledger is not None:
                self.age_ledger.end(self.queue, self.completed - completed_before)
            new_pending = float(self.queue.sum())
            self.delay_area += step*(old_pending+new_pending)*.5
            self.time += step
            self.steps += 1
            self._check()
            left -= step
        return dict(time=self.time, elapsed=duration, admitted=self.admitted-before[0],
                    completed=self.completed-before[1], pending=float(self.queue.sum()),
                    request_seconds_area=self.delay_area-before[2],
                    resource_work_done=self.resource_served.copy(),
                    operation_count=self.operation_count, edge_count=int(self._kernel.nnz),
                    mass_residual=self._check(), source='sparse_fluid_approximation',
                    integration=integration,
                    exact_e2e=False, exact_p99=False,
                    free_flow_latency_mass=self.free_flow_latency_mass,
                    conservative_latency_proxy_mean=self.latency_proxy_mean())

    def latency_proxy_mean(self):
        """Diagnostic ONLY: cannot certify true stage E2E, P99, or deadline loss."""
        if self.admitted <= 0:
            return None
        return max(self.delay_area, self.free_flow_latency_mass)/self.admitted

    def snapshot(self) -> SparseObservation:
        work = self.queue*self.work_per_job
        resource_work = np.bincount(self.resource_of, weights=work, minlength=len(self.capacities))
        by_stage = work[self.cpu].sum(axis=1)
        return SparseObservation(self.time,self.admitted,self.completed,float(self.queue.sum()),
                                 resource_work,by_stage,self._check())
