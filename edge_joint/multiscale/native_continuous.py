"""Preserve original native event heap across short observation windows.

The continuous native simulator has EXACT native job/request state, since it is
never reconstructed from fluid queues. Its telemetry is a high-fidelity
REFERENCE trajectory, not automatically state-matched to an approximate
surrogate. No terminal 8-second drain is applied at ordinary window boundaries.
"""
from dataclasses import dataclass
import math
import numpy as np
from .native_checkpoint import capture_native_checkpoint, NativeCheckpoint
from .protocol import ProbeMeasurement, ValidationError
from .dispatch_measurement import native_dispatch_evidence


@dataclass(frozen=True)
class ContinuousNativeWindow:
    start: float
    end: float
    arrived: int
    completed_from_cohort: int
    unfinished_from_cohort: int
    new_s_transitions: int
    new_transition_records: tuple
    checkpoint: NativeCheckpoint
    measurement: ProbeMeasurement
    native_state_continuous: bool = True
    aggregate_state_matched: bool = False


def advance_native_reference(sim, arrivals, *, end: float,
                             capture_dispatch: bool = False,
                             maximum_active=250_000):
    """One short window of a SINGLE uninterrupted exact native trajectory.

    If nonzero background requests existed at the start, they remain live in
    the original event heap. Existing pending S transitions are not terminally
    censored. Do not append the native tail at every window boundary.
    """
    start=float(sim.now)
    if (not math.isfinite(end) or end<=start or
            maximum_active <= 0 or sim.active_requests > maximum_active):
        raise ValidationError('Invalid exact reference boundary or active limit')
    arrivals=list(arrivals)
    if any(not (start<=a.time<end) for a in arrivals):
        raise ValidationError('Native arrivals do not belong to the real window')
    # In a real user lifecycle, requests that entered before the boundary must
    # remain in this same simulator. No new object or `end_replay` is created.
    before_transitions=len(sim.transitions)
    before_active=int(sim.active_requests)
    if capture_dispatch and not getattr(sim,'trace_enabled',False):
        raise ValidationError('Native reference must have traced every prior S action')
    sim.add_arrivals(arrivals)
    sim.run_until(end)
    checkpoint=capture_native_checkpoint(sim,max_requests=maximum_active)
    if capture_dispatch:
        # This validates the cumulative native trace against all actions. It
        # cannot be calculated from the bounded fluid age ledger.
        native_dispatch_evidence(sim)
    total_from_cohort=[r for r in sim.requests if start<=r.arrival.time<end]
    if len(total_from_cohort)!=len(arrivals):
        raise ArithmeticError('Native external request arrivals are inconsistent')
    completed=[r.finish-r.arrival.time for r in total_from_cohort if r.finish is not None]
    measure=ProbeMeasurement(end-start,len(arrivals),len(completed),
             float(np.mean(completed)) if completed else None,
             float(np.quantile(completed,.99)) if completed else None,
             queued_at_start=bool(before_active),
             policy_version=int(sim.version),state_matched=False)
    measure.validate()
    new_records=tuple(sim.transitions[before_transitions:])
    return ContinuousNativeWindow(start,float(end),len(arrivals),len(completed),
             len(arrivals)-len(completed),len(new_records),new_records,
             checkpoint,measure)
