"""Cold-drained empirical mean calibration against the ORIGINAL event engine.

This module cannot certify arbitrary nonempty-state 7200s D/T returns. It
records P99 only from the exact event reference, never from fluid estimates.
"""
from dataclasses import asdict, dataclass
import math
from typing import Sequence
import numpy as np
from .protocol import ValidationError
from .native_pair import PairedNativeFluidReference


@dataclass(frozen=True)
class AccuracySample:
    trajectory: str
    exact_events: int
    completed: int
    unfinished: int
    exact_mean_seconds: float | None
    exact_p99_seconds: float | None
    fluid_mean_seconds: float | None
    absolute_mean_error_seconds: float | None
    relative_mean_error: float | None
    max_resource_error_seconds: float
    max_request_count_error: float
    physically_drained: bool
    empirical_only: bool = True


@dataclass(frozen=True)
class AccuracyDecision:
    accepted_for_mean_diagnostics: bool
    independent_trajectories: int
    worst_absolute_mean_error_seconds: float
    worst_relative_mean_error: float
    reason: str
    e2e_certified_for_arbitrary_state: bool = False
    p99_certified: bool = False
    macro_reward_certified: bool = False


def score_finished_cold_trajectory(pair: PairedNativeFluidReference) -> AccuracySample:
    if not isinstance(pair, PairedNativeFluidReference) or not pair.windows:
        raise ValidationError('Expected actual continuous paired reference windows')
    sim, fluid = pair.exact, pair.fluid
    arrived = len(sim.requests)
    completed = [float(r.finish-r.arrival.time) for r in sim.requests if r.finish is not None]
    unfinished = arrived-len(completed)
    if fluid.admitted < -1e-8 or not math.isfinite(fluid.delay_area):
        raise ValidationError('Invalid fluid response-time integral')
    drained = (not unfinished and sim.active_requests == 0 and fluid.queue.sum() < 1e-7
               and abs(float(fluid.admitted)-arrived) < 1e-5)
    exact_mean = float(np.mean(completed)) if completed else None
    exact_p99 = float(np.quantile(completed,.99)) if completed else None
    fluid_mean = float(fluid.latency_proxy_mean()) if drained and arrived else None
    diff = abs(fluid_mean-exact_mean) if fluid_mean is not None and exact_mean is not None else None
    rel = diff/max(1e-12,exact_mean) if diff is not None else None
    worst_work = max(w.error.max_capacity_normalized_work_seconds for w in pair.windows)
    worst_active = max(w.error.active_request_error for w in pair.windows)
    return AccuracySample(str(pair.trajectory_id),arrived,len(completed),unfinished,
                          exact_mean,exact_p99,fluid_mean,diff,rel,
                          float(worst_work),float(worst_active),bool(drained))


class MeanAccuracyGate:
    """Predeclared empirical budget; never confers reward authority."""
    def __init__(self, *, min_independent=3, max_abs_seconds=.020, max_relative=.20):
        if min_independent < 2 or not all(math.isfinite(z) and z >= 0 for z in
                                          (max_abs_seconds,max_relative)):
            raise ValueError('Invalid empirical accuracy budget')
        self.min_independent = int(min_independent)
        self.max_abs_seconds = float(max_abs_seconds)
        self.max_relative = float(max_relative)
        self.samples = {}

    def add(self, sample: AccuracySample):
        if not isinstance(sample, AccuracySample) or not sample.trajectory:
            raise ValidationError('Unknown accuracy source')
        if sample.trajectory in self.samples:
            raise ValidationError('Independent calibration trajectories must be distinct')
        self.samples[sample.trajectory] = sample

    def decision(self) -> AccuracyDecision:
        ss = list(self.samples.values())
        valid = all(s.physically_drained and s.absolute_mean_error_seconds is not None
                    and s.relative_mean_error is not None and s.exact_events > 0 for s in ss)
        worst_abs = max([s.absolute_mean_error_seconds or 0 for s in ss],default=math.inf)
        worst_rel = max([s.relative_mean_error or 0 for s in ss],default=math.inf)
        good = len(ss) >= self.min_independent and valid and (
            worst_abs <= self.max_abs_seconds and worst_rel <= self.max_relative)
        reason = ('insufficient independent trajectories' if len(ss) < self.min_independent else
                  'one or more exact or fluid cohorts not drained' if not valid else
                  'mean error exceeds declared empirical budget' if not good else
                  'cold-drained empirical mean error within budget; no macro reward certification')
        return AccuracyDecision(bool(good),len(ss),float(worst_abs),float(worst_rel),reason)

    def certify_reward(self,*args,**kwargs):
        raise ValidationError('Cold empirical agreement cannot certify 7200s D/T Reward')


def report_json(samples: Sequence[AccuracySample], decision: AccuracyDecision):
    return dict(source='original_event_engine_vs_fluid_from_audited_cold_genesis',
                samples=[asdict(x) for x in samples],gate=asdict(decision),
                caveat='P99 is exact-native only. No nonempty-state or macro reward certification.')
