"""Time-scale orchestration with explicit uncertainty and source separation.

A sample from the original event engine is evidence about its own physical
micro-state, not proof that the aggregate state contains the same jobs.
"""
from dataclasses import dataclass
from typing import Callable, Any
import numpy as np

from .fluid import FluidNetwork, check_conservation


class ValidationError(RuntimeError):
    pass


@dataclass(frozen=True)
class ProbeMeasurement:
    physical_seconds: float
    requests: int
    completed: int
    e2e_mean_seconds: float | None
    p99_seconds: float | None
    queued_at_start: bool
    policy_version: int
    state_matched: bool = False
    provenance: str = 'exact_discrete_event_probe'

    def validate(self):
        if (self.physical_seconds <= 0 or self.requests < 0 or self.completed < 0 or
                self.completed > self.requests or self.provenance!='exact_discrete_event_probe'):
            raise ValidationError('Invalid micro-probe ledger')
        if self.e2e_mean_seconds is not None and self.e2e_mean_seconds < 0:
            raise ValidationError('Negative event-level E2E')


class MacroRollout:
    """A continuous sequence; independent episodes must use distinct instances.

    Adapter callbacks must be explicitly supplied by a native trainer. This
    wrapper does not claim that an aggregate surrogate is the exact reward.
    """
    def __init__(self, fluid: FluidNetwork, *, period_seconds=7200.,
                 max_uncalibrated_periods=0):
        if period_seconds<=0 or max_uncalibrated_periods<0:
            raise ValueError('Invalid horizon settings')
        self.fluid=fluid
        self.period_seconds=float(period_seconds)
        self.uncalibrated=0
        self.max_uncalibrated_periods=int(max_uncalibrated_periods)
        self.history=[]
        self.last_end=fluid.state.time

    def period(self, demand, *, probes=(), step_seconds=15.,
               reported_e2e=None, on_boundary: Callable[[dict],Any] | None=None):
        """Advance one contiguous physical horizon and audit the source of metrics.

        `reported_e2e` may only be populated by independent, state-matched
        calibration; raw fluid delay area is NOT a valid E2E estimator here.
        """
        if abs(self.last_end-self.fluid.state.time)>1e-7:
            raise ValidationError('Non-contiguous physical time or shared state mutated')
        measurements=tuple(probes)
        for p in measurements:
            p.validate()
            if p.queued_at_start and not p.state_matched:
                raise ValidationError('Unmatched probe queue history')
            if self.fluid.state.queue.sum() > 1e-7 and not p.state_matched:
                raise ValidationError('Nonempty macro backlog cannot use cold-start probe')
        if not measurements:
            self.uncalibrated+=1
        else:
            self.uncalibrated=0
        if self.uncalibrated>self.max_uncalibrated_periods:
            raise ValidationError('No valid physical probe for this macro state')
        report=self.fluid.advance(self.period_seconds,demand,step_seconds=step_seconds)
        if reported_e2e is not None:
            raise ValidationError('Externally claimed E2E requires a certified evaluator')
        report.update(period=len(self.history)+1,probe_count=len(measurements),
                      reward_source='unvalidated_surrogate',
                      exact_e2e_available=False,exact_p99_available=False)
        check_conservation(self.fluid.state)
        self.last_end=self.fluid.state.time
        # Persist constant-size summary per GS, not millions of request objects.
        self.history.append(report)
        if on_boundary is not None:
            on_boundary(report)
        return report
