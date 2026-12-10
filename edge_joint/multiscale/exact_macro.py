"""Macro decisions separated from the original, continuous event-time physics.

There is one authoritative native simulator for the entire trajectory; no
intermediate 8-GS terminal, no queue reconstruction, and no fluid E2E reward.
A cohort's deadline is END+tail, so its return is issued only once the native
clock reaches that actual timestamp. A next macro decision may happen first.

This is a correctness-oriented reference/limited-budget runner. For rates
whose per-request exact KKT simulation exceeds CPU or active-job limits it
fails closed and records the incomplete prefix; it does not claim to cheaply
simulate arbitrary multi-day congestion or train the 74-D T agent yet.
"""
from __future__ import annotations

from dataclasses import dataclass, field, asdict
import math
from typing import Callable, Any, Iterable
import numpy as np

from .protocol import ValidationError
from .native_checkpoint import layout_digest
from .exact_stream import ExactStreamingMixin, PhysicalBudgetExceeded


@dataclass
class _UnsettledCohort:
    gs: int
    start: float
    end: float
    deadline: float
    holding_cost: float
    switching_cost: float
    action: str
    layout_digest: str
    policy_version: int
    arrivals: int = 0
    completed_by_deadline: int = 0
    penalized_delays: list[float] = field(default_factory=list)
    settled: bool = False


@dataclass(frozen=True)
class ExactMacroReturn:
    gs: int
    start: float
    end: float
    actual_score_time: float
    deadline: float
    arrivals: int
    completed_by_deadline: int
    censored: int
    mean_penalized_e2e_seconds: float | None
    p99_penalized_e2e_seconds: float | None
    holding_cost: float
    switching_cost: float
    delay_cost: float
    reward_raw: float
    action: str
    layout_digest: str
    policy_version: int
    source: str = 'original_native_event_engine_exact_cohort'
    valid_full_macro: bool = True


class ExactCohortLedger:
    """Exact per-arrival-cohort utility with a bounded in-memory delay buffer.

    The buffer is intentionally bounded; exceeding the cap raises rather than
    turning an exact P99 into a falsely exact sketch quantile. At most two
    cohorts are usually open for a tail shorter than one macro duration.
    """
    def __init__(self, *, period_seconds: float, tail_seconds: float,
                 delay_weight: float, failure_penalty_seconds: float,
                 origin: float = 0., max_delays_per_cohort: int = 1_000_000):
        if (not all(math.isfinite(x) for x in (period_seconds,tail_seconds,
                    delay_weight,failure_penalty_seconds,origin)) or
                period_seconds<=0 or not 0<=tail_seconds<period_seconds or
                delay_weight<0 or failure_penalty_seconds<0 or max_delays_per_cohort<1):
            raise ValueError('Invalid original cohort utility contract')
        self.period_seconds=float(period_seconds)
        self.tail_seconds=float(tail_seconds)
        self.delay_weight=float(delay_weight)
        self.failure_penalty=float(failure_penalty_seconds)
        self.origin=float(origin)
        self.max_delays=int(max_delays_per_cohort)
        self.unsettled: dict[int,_UnsettledCohort]={}
        self.settled_records: list[ExactMacroReturn]=[]

    def register(self, gs: int, *, start: float, holding_cost: float,
                 switching_cost: float, action: str, layout, policy_version: int):
        end=start+self.period_seconds
        if (gs<0 or gs in self.unsettled or
                abs(start-(self.origin+gs*self.period_seconds))>1e-6 or
                not all(math.isfinite(x) and x>=0 for x in (holding_cost,switching_cost)) or
                action not in ('BOOTSTRAP','KEEP','REDEPLOY')):
            raise ValidationError('Inconsistent macro decision or cost contract')
        bucket=_UnsettledCohort(gs,float(start),float(end),float(end+self.tail_seconds),
                float(holding_cost),float(switching_cost),action,
                layout_digest(layout),int(policy_version))
        self.unsettled[gs]=bucket
        return bucket

    def _append(self, bucket: _UnsettledCohort, value: float):
        if len(bucket.penalized_delays)>=self.max_delays:
            raise PhysicalBudgetExceeded('Per-cohort exact delay buffer exceeded')
        if not math.isfinite(value) or value < 0:
            raise ArithmeticError('Impossible native penalized latency')
        bucket.penalized_delays.append(float(value))

    def on_native_arrival(self, request):
        t=float(request.arrival.time)
        gs=int(math.floor((t-self.origin)/self.period_seconds))
        bucket=self.unsettled.get(gs)
        if bucket is None or not bucket.start-1e-9<=t<bucket.end:
            raise ValidationError('Original event arrived outside a registered cohort')
        request._exact_macro_gs=gs
        bucket.arrivals+=1
        if bucket.arrivals>self.max_delays:
            raise PhysicalBudgetExceeded('Exact per-cohort request count exceeded')

    def on_native_completion(self, request):
        gs=getattr(request,'_exact_macro_gs',None)
        bucket=self.unsettled.get(gs)
        if bucket is None:
            # Completion after its original cohort was scored does not change
            # already-charged delay. The physical request still completed.
            if gs is not None and gs < len(self.settled_records):
                return
            raise ValidationError('Completed request has no registered cohort')
        if bucket.settled:
            return
        if request.finish is None:
            raise AssertionError('Native completion callback before finish')
        if request.finish<=bucket.deadline+1e-9:
            bucket.completed_by_deadline+=1
            self._append(bucket,float(request.finish-request.arrival.time))
        else:
            self._append(bucket,
                  float(bucket.deadline-request.arrival.time+self.failure_penalty))

    def due_before(self,end:float):
        return sorted((b.deadline for b in self.unsettled.values() if b.deadline<=end+1e-9))

    def settle_at(self, now: float, sim) -> list[ExactMacroReturn]:
        ready=[]
        for gs,bucket in sorted(self.unsettled.items()):
            if bucket.deadline>now+1e-9:
                continue
            if bucket.settled:
                raise ArithmeticError('Double cohort settlement')
            if now+1e-9<bucket.deadline:
                raise ValidationError('Scoring a cohort before its actual deadline')
            active=[r for r in sim.requests if r.finish is None and
                    getattr(r,'_exact_macro_gs',None)==gs]
            if len(bucket.penalized_delays)+len(active)!=bucket.arrivals:
                raise ArithmeticError('Exact cohort delay accounting lost requests')
            for r in active:
                self._append(bucket,
                    bucket.deadline-float(r.arrival.time)+self.failure_penalty)
            a=np.asarray(bucket.penalized_delays,dtype=float)
            mean=float(a.mean()) if a.size else None
            p99=float(np.quantile(a,.99)) if a.size else None
            censored=bucket.arrivals-bucket.completed_by_deadline
            delay_cost=self.delay_weight*(mean if mean is not None else 0.)
            reward=-(delay_cost+bucket.holding_cost+bucket.switching_cost)
            receipt=ExactMacroReturn(bucket.gs,bucket.start,bucket.end,float(now),
                    bucket.deadline,bucket.arrivals,bucket.completed_by_deadline,censored,
                    mean,p99,bucket.holding_cost,bucket.switching_cost,
                    delay_cost,reward,bucket.action,bucket.layout_digest,
                    bucket.policy_version)
            bucket.settled=True
            ready.append(receipt)
            self.settled_records.append(receipt)
        for row in ready:
            del self.unsettled[row.gs]
        return ready


@dataclass(frozen=True)
class ExactMacroStep:
    gs: int
    time_end: float
    arrivals: int
    cumulative_completed: int
    active: int
    deployment_digest: str
    action: str
    scored_from_previous: tuple[ExactMacroReturn,...]
    current_reward_pending: bool
    native_work_conservation_error: float
    collected_s_transitions: int = 0
    source: str = 'one_continuous_exact_native_simulator'


class ExactMacroRunner:
    """One native event queue, two learning clocks, deferred actual utility.

    The caller supplies actual exogenous arrivals in real event timestamps and
    D/T's EXECUTED layout; no future information is exposed by this runner.
    Holding fee is specified per macro decision epoch, switching fee comes
    from the native .redeploy() event (not scaled by sample duration).
    """
    def __init__(self, sim: ExactStreamingMixin, *,
                 period_seconds: float=7200., tail_seconds:float=8.,
                 delay_weight:float=10., failure_penalty_seconds:float=10.,
                 max_delays_per_cohort:int=1_000_000,
                 s_transition_sink: Callable[[tuple,int],Any]|None=None,
                 micro_seconds: float=24.):
        if not isinstance(sim,ExactStreamingMixin) or (sim.collect and not sim.stream_training):
            raise TypeError('Require original native stream, with explicit training opt-in')
        if sim.collect != (s_transition_sink is not None):
            raise ValidationError('S stream requires one real S replay ingestion callback')
        if not math.isfinite(micro_seconds) or micro_seconds<=0:
            raise ValueError('Invalid sub-window size')
        self.s_transition_sink=s_transition_sink
        self.micro_seconds=float(micro_seconds)
        self.sim=sim
        self.ledger=ExactCohortLedger(period_seconds=period_seconds,tail_seconds=tail_seconds,
                      delay_weight=delay_weight,failure_penalty_seconds=failure_penalty_seconds,
                      origin=sim.now,max_delays_per_cohort=max_delays_per_cohort)
        sim.arrival_observer=self.ledger.on_native_arrival
        sim.completed_observer=self.ledger.on_native_completion
        self.gs=0
        self.receipts: list[ExactMacroReturn]=[]
        self.steps: list[ExactMacroStep]=[]
        self.terminated=False

    def advance(self, arrivals=(), *, arrival_source=None, layout=None, scheduler=None,
                policy_version:int|None=None,
                holding_cost:float|None=None,
                initial_switching_cost:float=0.,
                advance_world:Callable[[],Any]|None=None):
        if self.terminated:
            raise ValidationError('Macro reference is already terminated')
        sim=self.sim
        start=self.ledger.origin+self.gs*self.ledger.period_seconds
        end=start+self.ledger.period_seconds
        if abs(sim.now-start)>1e-7:
            raise ValidationError('Discontinuous physical state at D/T decision boundary')
        if scheduler is not None:
            sim.scheduler=scheduler
        if policy_version is not None:
            sim.version=int(policy_version)
        old_layout=sim.deployment.copy()
        action='BOOTSTRAP' if self.gs==0 else 'KEEP'
        switching=0.
        if self.gs==0:
            if layout is not None and not np.array_equal(layout,old_layout):
                raise ValidationError('Initial layout must match the initial native physical state')
            switching=float(initial_switching_cost)
        elif layout is not None and not np.array_equal(layout,old_layout):
            receipt=sim.redeploy(layout)
            switching=float(receipt['switch_cost'])
            action='REDEPLOY'
        if holding_cost is None:
            # Native historical utility is already per decision period. Never
            # silently multiply a dimensionless period fee by 7200/24.
            holding=float(sim.holding_cost())
        else:
            holding=float(holding_cost)
        self.ledger.register(self.gs,start=start,action=action,
                             switching_cost=switching,holding_cost=holding,
                             layout=sim.deployment,policy_version=int(sim.version))
        if arrival_source is not None and (not callable(arrival_source) or tuple(arrivals)):
            raise ValidationError('Provide either explicit arrivals or one interval source')
        arrivals=[] if arrival_source is not None else list(arrivals)
        if any(not start <= float(r.time) < end for r in arrivals):
            raise ValidationError('Exogenous request time outside true macro period')
        if arrival_source is None:
            # Exact event-time semantics; no approximation or time warping.
            sim.add_arrivals(arrivals)
        new=[]
        admitted=len(arrivals)
        collected_s=0
        current=start
        try:
            while current<end-1e-9:
                interval_end=min(current+self.micro_seconds,end)
                if arrival_source is not None:
                    batch=list(arrival_source(current,interval_end))
                    if any(not current <= float(r.time) < interval_end for r in batch):
                        raise ValidationError('Chunk generator returned requests outside time bounds')
                    admitted+=len(batch)
                    sim.add_arrivals(batch)
                for deadline in self.ledger.due_before(interval_end):
                    if deadline>sim.now:
                        sim.run_until(deadline)
                    new.extend(self.ledger.settle_at(sim.now,sim))
                sim.run_until(interval_end)
                if self.s_transition_sink is not None:
                    collected_s+=sim.consume_s_transitions(self.s_transition_sink,self.gs)
                sim.compact()
                current=interval_end
        except Exception:
            # Partial trajectories must never be promoted as completed returns.
            self.terminated=True
            raise
        error,_=sim.verify()
        row=ExactMacroStep(self.gs,float(sim.now),admitted,
                           sim.total_native_completions,sim.active_requests,
                           layout_digest(sim.deployment),action,
                           tuple(new),True,float(error),collected_s)
        self.receipts.extend(new)
        self.steps.append(row)
        self.gs+=1
        if advance_world is not None:
            advance_world()
            if hasattr(sim,'refresh_pressure'):
                sim.refresh_pressure()
        return row

    def complete_last_cohort(self, *, tail_arrivals=(), terminal_no_new_demand=False):
        """Close only a TERMINAL evaluation cohort.

        A regular macro period MUST use the next macro's actual demand in the
        tail interval. Calling this early would be a physical reset artifact.
        """
        if not terminal_no_new_demand or self.terminated or self.gs<1:
            raise ValidationError('Terminal tail requires explicit end-of-horizon declaration')
        end=self.sim.now+self.ledger.tail_seconds
        data=list(tail_arrivals)
        if data:
            # New requests fall outside the just-ended experiment's registered
            # scoring cohort; they would need their own open cohort for exact
            # arrival/completion attribution. Refuse rather than silently drop.
            raise ValidationError('Tail arrivals require a separately registered next cohort')
        self.sim.run_until(end)
        rows=self.ledger.settle_at(self.sim.now,self.sim)
        self.sim.compact()
        self.receipts.extend(rows)
        self.terminated=True
        return rows

    def report(self):
        return dict(kind='continuous_authoritative_exact_native_reference',
                    macro_period_seconds=self.ledger.period_seconds,
                    tail_seconds=self.ledger.tail_seconds,
                    complete_decision_epochs=len(self.steps),
                    scored_periods=len(self.receipts),
                    pending_periods=[b.gs for b in self.ledger.unsettled.values()],
                    last_physical_time=self.sim.now,
                    physical=self.sim.stream_stats().__dict__,
                    exact_reported_e2e_only_for_scored_cohorts=True,
                    no_fluid_reward=True,
                    memory_bounded_except_active_jobs=True)
