"""Narrow adapter to existing PeriodSimulator for *fresh* exact micro probes.

This is not a converter from FluidState to the original request/event heap.
A queued macro state cannot be represented by a fresh empty exact micro probe.
"""
from dataclasses import dataclass
import numpy as np
from .protocol import ProbeMeasurement
from .dispatch_measurement import native_dispatch_evidence


@dataclass
class NativeProbeResult:
    measurement: ProbeMeasurement
    raw: dict
    transitions: list
    conservation_error: float
    capacity_error: float
    dispatch_evidence: object | None = None


def sample_fresh_window(env, deployment, scheduler, arrivals, *, seconds=24., tail=8.,
                        collection_step=1, policy_version=0, collect=True,
                        simulator_class=None, capture_dispatch=False):
    """Run one exact physical window using the unmodified native event physics.

    The caller is responsible for generating independent exogenous arrivals and
    preparing a fresh env. For a nonempty macro state, this is a stand-alone
    diagnostic sample only (state_matched=False); it is NOT a continuation.
    """
    if simulator_class is None:
        from edge_joint.adaptive_physics import PeriodSimulator
        simulator_class=PeriodSimulator
    if not (0 < seconds and 0 <= tail < seconds):
        raise ValueError('Invalid exact probe window/tail')
    start=float(env.w.t)
    if any(not (start <= a.time < start+seconds) for a in arrivals):
        raise ValueError('All arrivals must lie within the exact window')
    sim=simulator_class(env, deployment, scheduler, collection_step,
                        policy_version, collect)
    if capture_dispatch:
        sim.trace_enabled = True
    sim.add_arrivals(arrivals)
    sim.run_until(start+seconds)
    sim.verify()
    sim.run_until(start+seconds+tail)
    error,cap_error=sim.verify()
    result=sim.result(start,start+seconds)
    # A second source of exact observed E2E and P99, without mixing censored jobs.
    completed=[r.finish-r.arrival.time for r in sim.requests if r.finish is not None
               and start<=r.arrival.time<start+seconds]
    measurement=ProbeMeasurement(physical_seconds=seconds,requests=result['arrivals'],
              completed=result['completed'],
              e2e_mean_seconds=float(np.mean(completed)) if completed else None,
              p99_seconds=float(np.quantile(completed,.99)) if completed else None,
              queued_at_start=False,policy_version=policy_version,
              state_matched=False)
    measurement.validate()
    evidence = native_dispatch_evidence(sim) if capture_dispatch else None
    if collect:
        sim.end_replay()
    return NativeProbeResult(measurement,result,list(sim.transitions),
                             error,cap_error,evidence)
