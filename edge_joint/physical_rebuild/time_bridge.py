"""Strict bridge between a true physical checkpoint and a 24-second sample.

Does NOT fabricate an unobserved 2h queue. A sampled interval may only be
measured from an exact production-engine checkpoint at that interval's start.
A full 7200-second oracle or an independently validated state provider must
produce such checkpoints; this module implements NO unverified fast-forward.
"""
from __future__ import annotations
from dataclasses import dataclass
import math

from .checkpoint import restore
from .cancellable import timed_request_metrics

MACRO_SECONDS=7200.
MICRO_SECONDS=24.


@dataclass(frozen=True)
class PhysicalWindow:
    macro_period: int
    first_second: float
    length_seconds: float=MICRO_SECONDS

    def __post_init__(self):
        if (self.macro_period<0 or self.first_second<0 or
                self.length_seconds<=0 or
                self.first_second+self.length_seconds > MACRO_SECONDS+1e-8):
            raise ValueError('Window is outside its registered macro period')

    @property
    def absolute_start(self):
        return self.macro_period*MACRO_SECONDS+self.first_second

    @property
    def absolute_end(self):
        return self.absolute_start+self.length_seconds


class PhysicalWindowEvaluator:
    def __init__(self, *, allow_cross_macro=False):
        self.allow_cross_macro=allow_cross_macro

    def evaluate(self, checkpoint, env, scheduler, window:PhysicalWindow, *,external_fingerprint:str):
        start,end=window.absolute_start,window.absolute_end
        restored=restore(checkpoint,env,scheduler,external_fingerprint=external_fingerprint)
        if abs(restored.now-start)>1e-8:
            raise ValueError('Sample start does not match REAL checkpoint time')
        max_ttl=max(restored.timeouts)
        boundary=(window.macro_period+1)*MACRO_SECONDS
        if end+max_ttl>boundary and not self.allow_cross_macro:
            raise RuntimeError('Sampling over an unknown future D/T boundary is forbidden')
        # All future arrivals affecting this interval must ALREADY be scheduled
        # in checkpoint.event_heap under the registered external tape identity.
        # A missing future tape is an integration error, not a zero-load period.
        arrivals=[x for x in restored.heap if x[3]=='arrival']
        if not arrivals:
            raise RuntimeError('No future arrival tape in checkpoint; cannot score as zero demand')
        if not any(start <= x[0] < end for x in arrivals):
            raise RuntimeError('Checkpoint has no arrivals in the scored window')
        if not any(end <= x[0] < end+max_ttl for x in arrivals):
            raise RuntimeError('Checkpoint lacks post-window arrivals needed for competition')
        restored.run_until(end+max_ttl)
        scored=[q for q in restored.requests if start <= q.arrival.time < end]
        if any(q.lifecycle_status=='ACTIVE' for q in scored):
            raise AssertionError('Window cohort remained active after its maximum deadline')
        m=timed_request_metrics(scored, failure_penalty=restored.c.censor_penalty_seconds)
        m.pop('scores')
        return dict(window=window.__dict__,metrics=m,source='true-physical-checkpoint',
                    fingerprint=external_fingerprint,physical_events=restored.events)


def weighted_period_metrics(window_results, block_weights):
    """Weighted estimator. Only summation numerator/denominator is unbiased.

    Weights are inverse inclusion probabilities (e.g. 12,88,100,100 when
    sampling one 24-s block from each of the four predeclared strata).
    """
    if len(window_results)!=len(block_weights):raise ValueError('Unequal weight arrays')
    requests=failures=0.
    weighted_delay=0.
    for r,w in zip(window_results,block_weights):
        if not math.isfinite(w) or w<=0:raise ValueError('Invalid sample inclusion weight')
        n=r['metrics']['requests']
        if n<=0:raise ValueError('No scored arrivals: needs separate zero-count support')
        # Refuse to infer mean from completed-only sample data.
        if r['metrics']['e2e_penalized'] is None:raise ValueError('Missing penalized mean')
        requests+=w*n
        failures+=w*r['metrics']['timed_out']
        weighted_delay+=w*n*r['metrics']['e2e_penalized']
    return dict(requests_estimate=requests,timeout_count_estimate=failures,
                timeout_fraction=failures/requests,
                penalized_mean_seconds=weighted_delay/requests,
                warning='Ratio and rare-tail risk require independent calibration; no P99 estimate from aggregated P99s')


class CalibrationGate:
    """No data-driven risk threshold invented from the evaluation trajectory."""
    def __init__(self, calibration_certificate=None):
        self.certificate=calibration_certificate

    def authorize(self,period,policy_id,environment_id):
        c=self.certificate
        if (not c or not c.get('independent_calibration_passed',False) or
                c.get('policy_id')!=policy_id or c.get('environment_id')!=environment_id or
                period not in c.get('validated_periods',[])):
            raise RuntimeError('FAST denied: full physical reference or calibrated state provider required')
        return True
