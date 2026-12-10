"""Risk-gated, stratified native micro-probes of a TWO-HOUR demand epoch.

This is an *experimental sampled macro objective*, not an exact full-7200s
queue/reward. The micro-event engine computes actual request delays; a separate
statistical sampling assumption is needed to extend them to a macro epoch.

In particular, a drained microprobe DOES NOT PROVE that the omitted physical
minutes were empty. Full exact physical baseline validation is mandatory before
claiming E2E/P99/reward equivalence. The gate refuses risk and uncertainty.
"""
from __future__ import annotations
from dataclasses import dataclass, asdict
from math import isfinite, sqrt
from typing import Iterable
import numpy as np
from scipy.stats import t as student_t


class UncertainMacro(RuntimeError):
    pass


@dataclass(frozen=True)
class NativeProbe:
    start: float
    duration: float
    requests: int
    complete: int
    censored: int
    active_at_deadline: int
    mean_penalized_seconds: float | None
    p99_penalized_seconds: float | None
    cpu_max_utilization: float
    wired_max_utilization: float
    wireless_max_utilization: float
    trace_id: str
    genuine_native: bool = True
    policy_version: int = 0

    def check(self):
        if not self.genuine_native or self.requests < 0 or self.complete < 0 or self.censored < 0:
            raise UncertainMacro('Probe is not an original-event physical measurement')
        if self.complete+self.censored != self.requests or self.active_at_deadline < 0:
            raise UncertainMacro('Physical request/deadline accounting mismatch')
        if not isfinite(self.start) or not isfinite(self.duration) or self.duration<=0 or not self.trace_id:
            raise UncertainMacro('Probe interval/trace is missing')
        for v in (self.cpu_max_utilization,self.wired_max_utilization,self.wireless_max_utilization):
            if not isfinite(v) or v<0 or v>1+1e-6:
                raise UncertainMacro('Physical utilization invalid')
        if self.requests:
            if self.mean_penalized_seconds is None or self.p99_penalized_seconds is None or not all(
                isfinite(v) and v>=0 for v in (self.mean_penalized_seconds,self.p99_penalized_seconds)):
                raise UncertainMacro('Missing physical sample delay')


@dataclass(frozen=True)
class MacroEstimate:
    start: float
    end: float
    status: str
    reason: str
    requests: int
    probes: int
    sampled_seconds: float
    mean_e2e_seconds: float | None
    ci95_halfwidth_seconds: float | None
    max_cpu_utilization: float
    max_wired_utilization: float
    max_wireless_utilization: float
    censored: int
    observed_p99_seconds: float | None
    holding_cost: float
    switching_cost: float
    sampled_reward: float | None
    macro_reward_certified: bool = False
    source: str = 'native_microprobes_stratified_regenerative_approximation'


class RegenerativeGate:
    """No reward label in high-risk or poorly sampled windows.

    A window must fully drain at its *observed* deadline and its resource
    utilization must remain below the registered safety limit. This is a
    NECESSARY local condition, not proof of regeneration during omitted time.

    Confidence intervals are Student-t for independent stratum-level sample
    means; they are model-based, NOT distribution-free error guarantees. A
    separate independent long-time calibration is required for full macro claims.
    """
    def __init__(self, *, horizon: float=7200., micro_seconds: float=24.,
                 minimum: int=4, maximum: int=8,
                 max_utilization: float=.90,
                 max_ci_halfwidth_seconds: float=.060,
                 min_requests: int=200,
                 max_rejected_periods: int=16):
        if not (horizon>0 and micro_seconds>0 and micro_seconds<horizon and
                2<=minimum<=maximum<=32 and 0<max_utilization<1 and
                max_ci_halfwidth_seconds>0 and min_requests>0 and max_rejected_periods>=0):
            raise ValueError('Invalid pre-registered sampled macro acceptance parameters')
        self.horizon=float(horizon)
        self.micro_seconds=float(micro_seconds)
        self.minimum=int(minimum)
        self.maximum=int(maximum)
        self.max_utilization=float(max_utilization)
        self.max_ci_halfwidth_seconds=float(max_ci_halfwidth_seconds)
        self.min_requests=int(min_requests)
        self.max_rejected_periods=int(max_rejected_periods)
        self.rejected_periods=0
        self.total_rejected=0

    def plan(self,start:float,seed:int):
        """Fixed stratification independent of future arrivals and policy actions."""
        if not isfinite(start):raise ValueError('Bad macro clock')
        r=np.random.default_rng(seed)
        # Choose from a fixed grid so a full-clock exact reference can replay
        # *the identical original arrival records* in matching 24s cells.
        count=self.horizon/self.micro_seconds
        if abs(round(count)-count)>1e-9 or round(count)<self.maximum:
            raise ValueError('Stratified paired-reference grid requires integral micro cells')
        cells=int(round(count))
        offsets=[]
        for i in range(self.maximum):
            low=int(np.ceil(i*cells/self.maximum))
            high=int(np.floor((i+1)*cells/self.maximum))-1
            if high<low:high=low
            offsets.append(start+int(r.integers(low,high+1))*self.micro_seconds)
        # Take spatially separated strata first. An early confidence-based
        # stop after `minimum` windows must still cover the FULL two-hour
        # interval, never only its first half.
        first=[min(self.maximum-1,int((i+.5)*self.maximum/self.minimum))
               for i in range(self.minimum)]
        if len(set(first))!=len(first):raise ValueError('Invalid stratification ordering')
        remaining=[i for i in range(self.maximum) if i not in first]
        return [offsets[i] for i in first+remaining]

    def evaluate(self,probes:Iterable[NativeProbe], *, start:float,
                 holding_cost:float,switching_cost:float,
                 delay_weight:float=10., record_rejection:bool=True) -> MacroEstimate:
        pp=list(probes)
        if len(pp)>self.maximum or not all(isfinite(x) and x>=0 for x in (holding_cost,switching_cost,delay_weight)):
            raise ValueError('Out-of-range microprobe collection or physical costs')
        for p in pp:p.check()
        if len({p.trace_id for p in pp})!=len(pp):
            raise UncertainMacro('Duplicate physical samples')
        if len({p.policy_version for p in pp})>1:
            raise UncertainMacro('Sampling mixed different S behavior policies')
        pp.sort(key=lambda p:p.start)
        if any(p.start < start-1e-7 or p.start+p.duration > start+self.horizon+1e-7
               for p in pp):
            raise UncertainMacro('Microprobe lies outside its actual macro demand period')
        if any(a.start+a.duration>b.start+1e-7 for a,b in zip(pp,pp[1:])):
            raise UncertainMacro('Overlapping independent micro-probes')
        max_cpu=max((p.cpu_max_utilization for p in pp),default=0.)
        max_wired=max((p.wired_max_utilization for p in pp),default=0.)
        max_wireless=max((p.wireless_max_utilization for p in pp),default=0.)
        n=sum(p.requests for p in pp)
        censored=sum(p.censored for p in pp)
        means=[p.mean_penalized_seconds for p in pp if p.requests]
        avg=(sum(p.requests*p.mean_penalized_seconds for p in pp if p.requests)/n if n else None)
        obs_p99=max((p.p99_penalized_seconds or 0. for p in pp),default=0.) if pp else None
        ci=None
        if len(pp)>=self.minimum and all(p.requests for p in pp):
            # Stratified means share equal duration but may differ in request
            # intensity. This interval characterizes variability ACROSS strata;
            # it does not include unknown empty-start/queue bias.
            v=np.asarray([p.mean_penalized_seconds for p in pp],dtype=float)
            ci=float(student_t.ppf(.975,len(v)-1)*v.std(ddof=1)/sqrt(len(v)))
        reasons=[]
        if len(pp)<self.minimum:reasons.append('too_few_independent_time_strata')
        if n<self.min_requests:reasons.append('insufficient_original_requests')
        if censored or any(p.active_at_deadline for p in pp):reasons.append('nonregenerative_queue_or_deadline_censor')
        if max(max_cpu,max_wired,max_wireless)>=self.max_utilization:reasons.append('near_capacity_resource')
        if ci is None or ci>self.max_ci_halfwidth_seconds:reasons.append('sampling_interval_too_wide')
        if not pp:reasons.append('no_physical_observation')
        accepted=not reasons
        if record_rejection:
            if accepted:
                self.rejected_periods=0
            else:
                self.rejected_periods+=1
                self.total_rejected+=1
        reward=-(delay_weight*avg+holding_cost+switching_cost) if accepted and avg is not None else None
        return MacroEstimate(start,start+self.horizon,'sampled_eligible' if accepted else 'abstain',
                    'passed_local_gate_not_7200s_certification' if accepted else ','.join(reasons),
                    n,len(pp),sum(p.duration for p in pp),avg,ci,max_cpu,max_wired,max_wireless,
                    censored,obs_p99,holding_cost,switching_cost,reward)

    def should_stop(self):
        return self.rejected_periods>self.max_rejected_periods


def combine_validation(reference_reward:float,estimate:MacroEstimate,*,
                       empirical_bias_tolerance:float,identity_matched:bool=False):
    """Individually compare a held-out exact reference, never forge a certificate.

    The returned discrepancy is one empirical point. It cannot by itself grant
    a global E2E/P99 calibration or macro-train certification.
    """
    if not identity_matched or not isfinite(reference_reward) or empirical_bias_tolerance<=0:
        raise UncertainMacro('Exact paired reference and pre-registered tolerance required')
    if estimate.sampled_reward is None:
        return dict(eligible=False,reason='rejected_by_probe_gate',error=None,macro_certified=False)
    err=abs(estimate.sampled_reward-reference_reward)
    return dict(eligible=bool(err<=empirical_bias_tolerance),
                reason='single_paired_comparison_not_general_bound',error=float(err),macro_certified=False)
