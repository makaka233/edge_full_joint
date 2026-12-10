"""P1: real-7200s period costs and ONE arrival-owned terminal reward.

This is the full-physical-reference accountant, NOT an uncalibrated 24-second
sampling approximation.  A macro reward is released only after its full 7200s
interval has elapsed, all requests ARRIVING in it have terminated, and all
related holding/switch fees have been accounted.

Original convention: R = -delay_weight * mean_penalized_E2E_seconds
                         - holding_cost - switch_cost.
The 400 ms target is not an automatic request deadline. P0 service-specific
request_timeout_seconds governs true cancellation.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import math
from collections import defaultdict
import numpy as np

MACRO_SECONDS = 7200.0
TOL = 1e-8


def period_of(t: float, macro_seconds: float = MACRO_SECONDS) -> int:
    if not math.isfinite(float(t)) or t < 0:
        raise ValueError('Physical timestamp must be finite and nonnegative')
    return int(math.floor(t / macro_seconds))


@dataclass
class PeriodStats:
    period: int
    requests: int = 0
    completed: int = 0
    timed_out: int = 0
    delay_sum_seconds: float = 0.0
    completed_delay_sum_seconds: float = 0.0
    penalized_delays_seconds: list[float] = field(default_factory=list)
    # A period is not released while either the time interval or cohort is open.
    closed: bool = False
    holding_cost: float = 0.0
    switch_cost: float = 0.0
    decision: str = 'KEEP'
    decision_identity: str = ''
    released: bool = False

    def as_state(self):
        return vars(self).copy() | {'penalized_delays_seconds': list(self.penalized_delays_seconds)}


class MacroCostLedger:
    """Integrates the previous 2h holding tariff over ACTUAL physical seconds.

    The caller must accrue the old deployment before switching. This class
    does not estimate the effects of an as-yet-unmodelled image migration.
    """

    def __init__(self, *, start_time=0., macro_seconds=MACRO_SECONDS):
        if not math.isfinite(macro_seconds) or macro_seconds <= 0:
            raise ValueError('Invalid macro decision duration')
        self.macro_seconds = float(macro_seconds)
        self.cursor = float(start_time)
        self.holding = defaultdict(float)
        self.switching = defaultdict(float)

    def accrue_until(self, end_time: float, tariff_per_macro: float):
        end_time = float(end_time)
        tariff_per_macro = float(tariff_per_macro)
        if not all(math.isfinite(x) for x in (end_time, tariff_per_macro)) or tariff_per_macro < 0:
            raise ValueError('Invalid holding tariff or time')
        if end_time < self.cursor - TOL:
            raise ValueError('Holding time cannot run backward')
        while self.cursor + TOL < end_time:
            p = period_of(self.cursor, self.macro_seconds)
            boundary = (p + 1) * self.macro_seconds
            next_time = min(boundary, end_time)
            dt = next_time - self.cursor
            if dt <= 0:
                raise AssertionError('Cost ledger failed to advance')
            self.holding[p] += tariff_per_macro * dt / self.macro_seconds
            self.cursor = next_time
        if end_time > self.cursor:
            self.cursor = end_time

    def record_switch(self, when: float, cost: float):
        if abs(float(when) - self.cursor) > TOL:
            raise ValueError('Switch cost must be recorded at already-accrued physical time')
        if not math.isfinite(float(cost)) or cost < 0:
            raise ValueError('Invalid switch cost')
        self.switching[period_of(when, self.macro_seconds)] += float(cost)

    def fees(self, period):
        return self.holding[int(period)], self.switching[int(period)]

    def as_state(self):
        return dict(macro_seconds=self.macro_seconds, cursor=self.cursor,
                    holding={str(p):float(v) for p,v in self.holding.items()},
                    switching={str(p):float(v) for p,v in self.switching.items()})

    @classmethod
    def from_state(cls, state):
        obj = cls(start_time=state['cursor'], macro_seconds=state['macro_seconds'])
        obj.holding.update({int(k):float(v) for k,v in state['holding'].items()})
        obj.switching.update({int(k):float(v) for k,v in state['switching'].items()})
        return obj


class MacroRewardAccountant:
    """Original arrival-period reward, deferred until all arrivals terminate.

    Synchronization uses the REAL P0 request records after each physical
    advance; exactly one request score is recorded and its owning 2h period
    never changes when a later policy action influences the remaining stages.
    """

    def __init__(self, *, delay_weight: float, failure_penalty_seconds: float,
                 macro_seconds: float = MACRO_SECONDS):
        if delay_weight < 0 or not math.isfinite(delay_weight):
            raise ValueError('Invalid delay weight')
        if failure_penalty_seconds < 0 or not math.isfinite(failure_penalty_seconds):
            raise ValueError('Invalid failure penalty')
        self.delay_weight = float(delay_weight)
        self.failure_penalty_seconds = float(failure_penalty_seconds)
        self.macro_seconds = float(macro_seconds)
        self.periods: dict[int, PeriodStats] = {}
        self.request_cursor = 0
        self.pending: dict[int,int] = {}  # request id -> original macro arrival period
        self.released = []

    def _period(self, period):
        if period not in self.periods:
            self.periods[period] = PeriodStats(period=int(period))
        return self.periods[period]

    def register_decision(self, period: int, decision: str, identity: str):
        if decision not in ('KEEP', 'REDEPLOY', 'BOOTSTRAP'):
            raise ValueError('Invalid T action label')
        if period in self.periods:
            raise RuntimeError('Macro decision already registered or period has observations')
        s = self._period(period)
        s.decision = decision
        s.decision_identity = str(identity)

    def sync_physical(self, simulator):
        # New arrivals may have completed since the last synchronization.
        if len(simulator.requests) < self.request_cursor:
            raise AssertionError('Physical request ledger unexpectedly shrank')
        for req in simulator.requests[self.request_cursor:]:
            if req.id != self.request_cursor:
                raise AssertionError('Non-sequential physical request identities')
            p = period_of(req.arrival.time, self.macro_seconds)
            stats = self._period(p)
            if stats.closed and req.arrival.time < (p+1)*self.macro_seconds - TOL:
                raise AssertionError('Physical arrival retroactively entered a sealed period')
            stats.requests += 1
            self.pending[req.id] = p
            self.request_cursor += 1
        # A request is counted exactly once upon transition to terminal state.
        for rid, p in list(self.pending.items()):
            req = simulator.requests[rid]
            status = getattr(req, 'lifecycle_status', None)
            if status == 'ACTIVE':
                continue
            if status not in ('COMPLETED', 'TIMED_OUT'):
                raise AssertionError(f'Unknown physical request state: {status}')
            s = self._period(p)
            if status == 'COMPLETED':
                if req.finish is None or req.finish > req.deadline + TOL:
                    raise AssertionError('Physically invalid normal completion')
                delay = float(req.finish - req.arrival.time)
                s.completed += 1
                s.completed_delay_sum_seconds += delay
            else:
                if req.timed_out_at is None or abs(req.timed_out_at-req.deadline)>TOL:
                    raise AssertionError('A timed-out request was not cancelled at its deadline')
                delay = float(req.deadline-req.arrival.time+self.failure_penalty_seconds)
                s.timed_out += 1
            s.delay_sum_seconds += delay
            s.penalized_delays_seconds.append(delay)
            del self.pending[rid]

    def seal_period(self, period: int, *, physical_time: float, costs: MacroCostLedger):
        expected = (period + 1) * self.macro_seconds
        if physical_time < expected - TOL or costs.cursor < expected-TOL:
            raise RuntimeError('Cannot close a period before its physical boundary and fee accrual')
        s = self._period(period)
        if s.closed:
            raise RuntimeError('A macro period can only be sealed once')
        s.closed = True
        s.holding_cost, s.switch_cost = costs.fees(period)

    def release_ready(self, physical_time: float):
        emitted = []
        pending_periods = set(self.pending.values())
        for period in sorted(self.periods):
            s = self.periods[period]
            if s.released or not s.closed or period in pending_periods:
                continue
            if s.requests != s.completed+s.timed_out:
                raise AssertionError('Closed scoring cohort was not fully accounted')
            mean = s.delay_sum_seconds/s.requests if s.requests else None
            mean_success = s.completed_delay_sum_seconds/s.completed if s.completed else None
            p99 = float(np.quantile(s.penalized_delays_seconds,.99)) if s.requests else None
            reward = -(self.delay_weight*(mean or 0.)+s.holding_cost+s.switch_cost)
            out=dict(period=period, decision=s.decision, decision_identity=s.decision_identity,
                     released_at_physical_seconds=float(physical_time),
                     delayed_release=physical_time > (period+1)*self.macro_seconds+TOL,
                     requests=s.requests, completed=s.completed, timed_out=s.timed_out,
                     timeout_fraction=s.timed_out/s.requests if s.requests else None,
                     completed_e2e_seconds=mean_success,
                     penalized_e2e_seconds=mean, p99_penalized_seconds=p99,
                     penalized_total_seconds=s.delay_sum_seconds,
                     holding_cost=s.holding_cost, switch_cost=s.switch_cost,
                     reward_raw=reward, score_type='FULL_PHYSICAL_ARRIVAL_PERIOD')
            s.released = True
            self.released.append(period)
            emitted.append(out)
        return emitted

    def open_periods(self):
        return [p for p,s in sorted(self.periods.items()) if s.closed and not s.released]

    def as_state(self):
        return dict(schema='macro-reward-full-physical-v1',
                    delay_weight=self.delay_weight, failure_penalty_seconds=self.failure_penalty_seconds,
                    macro_seconds=self.macro_seconds, request_cursor=self.request_cursor,
                    pending={str(k):v for k,v in self.pending.items()},
                    periods={str(k):v.as_state() for k,v in self.periods.items()},
                    released=list(self.released))

    @classmethod
    def from_state(cls, state):
        if state['schema'] != 'macro-reward-full-physical-v1':
            raise ValueError('Unsupported reward schema')
        obj=cls(delay_weight=state['delay_weight'],failure_penalty_seconds=state['failure_penalty_seconds'],
                macro_seconds=state['macro_seconds'])
        obj.request_cursor=int(state['request_cursor'])
        obj.pending={int(k):int(v) for k,v in state['pending'].items()}
        obj.periods={int(k):PeriodStats(**v) for k,v in state['periods'].items()}
        obj.released=list(state['released'])
        if len(set(obj.released)) != len(obj.released):
            raise ValueError('Duplicate released period')
        return obj
