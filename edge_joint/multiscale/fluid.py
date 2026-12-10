"""Bounded-memory, work-conserving fluid *approximation* for long horizons.

One operation is an aggregate class of jobs with equal average work requirements.
Operations share physical resource capacities; upon completion, a stochastic
routing kernel sends flow to the following operation, or the terminal sink.

This is NOT an exact replacement for per-job KKT: residual job sizes, tail
latencies, deadlines and packet-level ordering are intentionally not reconstructed.
In particular, this module MUST NOT be used to certify E2E or P99 from a cold
or congested per-request state without a separately validated error model.
"""
from dataclasses import dataclass
import numpy as np


@dataclass(frozen=True)
class OperationGraph:
    """Fixed operation/resource identities; dynamic routing must keep these fixed."""
    resource_of: np.ndarray    # [operations], physical CPU or directed link ID
    work_per_job: np.ndarray   # [operations], CU / bytes per request at this operation
    capacity: np.ndarray       # [resources], work units per real second
    successor: np.ndarray      # [operations, operations], fraction routed on completion

    def __post_init__(self):
        resource = np.asarray(self.resource_of, dtype=np.int64)
        work = np.asarray(self.work_per_job, dtype=float)
        capacity = np.asarray(self.capacity, dtype=float)
        edges = np.asarray(self.successor, dtype=float)
        n = len(resource)
        if (resource.ndim != 1 or work.shape != (n,) or capacity.ndim != 1 or
                edges.shape != (n, n) or n == 0 or len(capacity) == 0 or
                np.any(resource < 0) or np.any(resource >= len(capacity)) or
                not np.all(np.isfinite(work)) or np.any(work <= 0) or
                not np.all(np.isfinite(capacity)) or np.any(capacity <= 0) or
                not np.all(np.isfinite(edges)) or np.any(edges < 0) or
                np.any(edges.sum(axis=1) > 1 + 1e-12)):
            raise ValueError('Invalid operation graph: work, capacity or routing')
        # All arrays are copied to avoid accidental mutation across trajectories.
        for name, value in [('resource_of',resource), ('work_per_job',work),
                            ('capacity',capacity), ('successor',edges)]:
            value=value.copy(); value.flags.writeable=False
            object.__setattr__(self,name,value)


@dataclass
class FluidState:
    time: float
    queue: np.ndarray
    admitted: float = 0.
    completed: float = 0.
    delay_area: float = 0.
    resource_work_done: np.ndarray | None = None
    steps: int = 0

    def snapshot(self):
        """Fixed-sized state; no request objects or accumulated event history."""
        return FluidState(float(self.time), self.queue.copy(), float(self.admitted),
                          float(self.completed), float(self.delay_area),
                          self.resource_work_done.copy(), int(self.steps))


def check_conservation(state, *, absolute_tolerance=1e-7):
    pending = float(state.queue.sum())
    if (not np.all(np.isfinite(state.queue)) or np.min(state.queue) < -absolute_tolerance or
            abs(state.admitted - state.completed - pending) >
            absolute_tolerance * max(1., state.admitted)):
        raise ArithmeticError('Task mass is not conserved across macro steps')
    return state.admitted - state.completed - pending


class FluidNetwork:
    """Conservative, fixed-memory surrogate (not an exact task simulator)."""
    def __init__(self, graph: OperationGraph, initial=None):
        self.graph=graph
        n=len(graph.work_per_job)
        if initial is None:
            initial=FluidState(0.,np.zeros(n),resource_work_done=np.zeros(len(graph.capacity)))
        if (initial.queue.shape != (n,) or
                initial.resource_work_done is None or
                initial.resource_work_done.shape != graph.capacity.shape):
            raise ValueError('Invalid initial fluid state')
        self.state=initial.snapshot()
        check_conservation(self.state)

    def replace_routing(self, kernel):
        """Update routing for future completions, not already-running operations.

        Caller must use fixed operation IDs whose in-progress work and path are
        invariant to redeployment. This is an explicit adapter responsibility.
        """
        g=self.graph
        self.graph=OperationGraph(g.resource_of,g.work_per_job,g.capacity,kernel)

    def _serve_resource(self, ids, dt):
        """KKT-inspired group share with redistribution of unused capacity.

        Group weights use count*sqrt(mean remaining work); this is an explicit
        approximation to job-level sqrt(remaining) allocation in the exact engine.
        """
        g=self.graph
        backlog=self.state.queue[ids]
        work=backlog*g.work_per_job[ids]
        budget=float(g.capacity[g.resource_of[ids[0]]])*dt
        left=work.copy()
        weights=np.maximum(backlog,0.)*np.sqrt(g.work_per_job[ids])
        for _ in range(len(ids)+1):
            eligible=(left>1e-12) & (weights>0.)
            if not np.any(eligible) or budget<=1e-12:
                break
            shares=budget*weights[eligible]/weights[eligible].sum()
            used=np.minimum(left[eligible],shares)
            left[eligible]-=used
            budget=max(0.,budget-float(used.sum()))
        served=work-left
        return served/g.work_per_job[ids],float(served.sum())

    def advance(self, duration, arrival_rates, *, step_seconds=15.):
        """Advance real elapsed seconds with O(operations+resources) state.

        arrival_rates can be a constant nonnegative operation-rate vector, or
        a callback f(time)->vector, evaluated at each coarse step boundary.
        Flow arriving at a successor becomes eligible in the *next* substep;
        this gives a step-size approximation error even with no queues.
        """
        if not (np.isfinite(duration) and duration >= 0 and
                np.isfinite(step_seconds) and step_seconds > 0):
            raise ValueError('Invalid duration or time step')
        g=self.graph
        n=len(g.work_per_job)
        static=None
        if not callable(arrival_rates):
            static=np.asarray(arrival_rates,dtype=float)
            if static.shape!=(n,) or np.any(static<0) or not np.all(np.isfinite(static)):
                raise ValueError('Invalid external request rates')
        resource_indices=[np.flatnonzero(g.resource_of==i) for i in range(len(g.capacity))]
        left=float(duration)
        start_admitted=self.state.admitted
        start_completed=self.state.completed
        start_area=self.state.delay_area
        while left > 1e-12:
            dt=min(left,step_seconds)
            rates=static if static is not None else np.asarray(arrival_rates(self.state.time),dtype=float)
            if rates.shape!=(n,) or np.any(rates<0) or not np.all(np.isfinite(rates)):
                raise ValueError('Invalid dynamic external request rates')
            active_before=float(self.state.queue.sum())
            arrivals=rates*dt
            self.state.queue+=arrivals
            self.state.admitted+=float(arrivals.sum())
            done=np.zeros(n)
            for ids in resource_indices:
                if len(ids)==0:
                    continue
                amounts,work=self._serve_resource(ids,dt)
                done[ids]=amounts
                self.state.resource_work_done[g.resource_of[ids[0]]]+=work
            self.state.queue-=done
            if np.any(self.state.queue<-1e-8):
                raise ArithmeticError('Served more work than physically available')
            self.state.queue=np.maximum(self.state.queue,0.)
            successor=done@g.successor
            self.state.queue+=successor
            self.state.completed+=float(done.sum()-successor.sum())
            active_after=float(self.state.queue.sum())
            self.state.delay_area+=dt*(active_before+active_after)/2
            self.state.time+=dt
            self.state.steps+=1
            check_conservation(self.state)
            left-=dt
        return dict(real_seconds=float(duration),admitted=self.state.admitted-start_admitted,
                    completed=self.state.completed-start_completed,
                    active=float(self.state.queue.sum()),
                    sojourn_seconds_area=self.state.delay_area-start_area,
                    task_conservation_residual=check_conservation(self.state),
                    state_time=self.state.time,physical_model='fluid_approximation')
