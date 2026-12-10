"""P5: empirically calibrated fast 7200-second *approximation*.

Uses the ORIGINAL 28-stage, CPU/wired scheduling event engine within short
physical probes.  There is no claim that independent microprobes are an exact
macro successor.  An independent held-out calibration and strict fail-closed
admission gate must precede any use as a training approximation.

The P4 exact macro executor remains the sole ground-truth implementation.
"""
from __future__ import annotations

from dataclasses import dataclass
from bisect import bisect_left
from copy import deepcopy
import hashlib
import json
import math
import time

import numpy as np

from .p4_streaming import StreamingFastPeriodSimulator, RequestIndex
from .p4_certified import foreground_work_state


STRATA=((0,12),(12,100),(100,200),(200,300))
MACRO_SECONDS=7200.0
BLOCK_SECONDS=24.0


class UncalibratedApproximation(RuntimeError):
    """Refuse to present an uncalibrated estimate as trusted training feedback."""


def _times(arrivals):
    times=np.fromiter((float(a.time) for a in arrivals),dtype=np.float64,count=len(arrivals))
    if not np.isfinite(times).all() or np.any(np.diff(times)<0):
        raise ValueError('Arrival tape must be sorted and finite')
    return times


def _period_bounds(start, end):
    if not math.isfinite(start) or not math.isfinite(end) or end-start!=MACRO_SECONDS:
        raise ValueError('P5 macro requires exactly 7200 real seconds')
    if abs(start/MACRO_SECONDS-round(start/MACRO_SECONDS))>1e-8:
        raise ValueError('Start must be on a macro boundary')


def _seed(*args):
    d=hashlib.blake2b(json.dumps(args,separators=(',',':')).encode(),digest_size=8).digest()
    return int.from_bytes(d,'little')


def time_blocks(macro_start, samples_per_stratum, seed):
    """Predeclared samples, independent of D/S, queue, reward and outcomes."""
    if not isinstance(samples_per_stratum,int) or not 1<=samples_per_stratum<=12:
        raise ValueError('Choose 1–12 samples per stratum')
    rng=np.random.default_rng(_seed('P5-SAMPLE',seed,int(macro_start)))
    choices=[]
    for lower,upper in STRATA:
        idx=np.sort(rng.choice(np.arange(lower,upper),size=samples_per_stratum,replace=False))
        for i in idx:
            choices.append(dict(block=int(i),start=float(macro_start+i*BLOCK_SECONDS),
                                weight=float((upper-lower)/samples_per_stratum),
                                stratum=(int(lower),int(upper))))
    return sorted(choices,key=lambda item:item['start'])


def time_blocks_risk(macro_start, tape, env, samples_per_stratum, seed):
    """Exogenous workload priority only; no outcome/queue/policy peek.

    Select two highest *known offered-work* 24-second blocks with certainty,
    then sample 2 blocks in each of three residual time bands. Each block's
    Horvitz-Thompson weight is explicit. Exactly 8 samples when n=2.
    This improves hotspot coverage, NOT a statistical error guarantee.
    """
    if samples_per_stratum!=2:
        raise ValueError('Risk mode currently registers precisely eight blocks')
    work=np.asarray([sum(env.w.stages[k,0] for k in chain)
                     for chain in env.c.services],dtype=np.float64)
    offerings=np.zeros(300,np.float64)
    counts=np.zeros(300,np.int64)
    for arrival in tape:
        b=int((float(arrival.time)-macro_start)//BLOCK_SECONDS)
        if not 0<=b<300:raise ValueError('Outside macro in workload selection')
        offerings[b]+=work[arrival.service]
        counts[b]+=1
    # Stable tie-breaking independent of Python process and policy RNGs.
    highest=np.argsort(-offerings,kind='stable')[:2]
    certainty=set(int(k) for k in highest)
    rng=np.random.default_rng(_seed('P5-RISK',seed,int(macro_start)))
    sampled=[]
    for b in sorted(certainty):
        sampled.append(dict(block=b,start=float(macro_start+b*BLOCK_SECONDS),weight=1.,
                            stratum=('certainty',0),offered_work=float(offerings[b]),
                            selection='high-offered-work-certainty'))
    for lo,hi in ((0,100),(100,200),(200,300)):
        possible=[x for x in range(lo,hi) if x not in certainty]
        chosen=np.sort(rng.choice(possible,size=2,replace=False))
        for b in chosen:
            sampled.append(dict(block=int(b),start=float(macro_start+b*BLOCK_SECONDS),
                                weight=float(len(possible)/2),stratum=(lo,hi),
                                offered_work=float(offerings[b]),
                                selection='independent-time-sample'))
    if len(sampled)!=8 or abs(sum(x['weight'] for x in sampled)-300)>1e-9:
        raise AssertionError('Risk sampling weights do not cover the full period')
    return sorted(sampled,key=lambda x:x['start'])


def p99_failure_guard(estimate, *, timeout_s, failure_penalty_s=10.,
                      threshold=.01):
    """Reject if a plausible ~1% timeout rate makes P99 discontinuous.

    This is an engineering *reject* heuristic, not a coverage theorem. A true
    acceptance requires independent calibrated paired FULL-world evidence.
    """
    blocks=estimate['samples']
    if not blocks:return dict(rejected=True,reason='NO_SCORING_SAMPLES')
    weight_n=sum(b['weight']*b['n'] for b in blocks)
    weight_fail=sum(b['weight']*b['failed'] for b in blocks)
    if weight_n<=0:return dict(rejected=True,reason='NO_OBSERVED_REQUESTS')
    phat=weight_fail/weight_n
    # Conservative Poisson boundary, plus empirical between-block variation.
    naive=(weight_fail+3.)/weight_n
    rates=[b['failed']/b['n'] for b in blocks if b['n']]
    max_rate=max(rates) if rates else 0.
    stratum_spread=max_rate-phat
    plausible_upper=min(1.,max(naive,phat+2*stratum_spread))
    may_cross=phat < threshold <= plausible_upper
    near=abs(phat-threshold)<=max(.002,2*stratum_spread)
    too_few_fail=phat>=threshold and max_rate>=threshold
    return dict(rejected=bool(may_cross or near or too_few_fail),
                reason=('P99_FAILURE_THRESHOLD_NOT_IDENTIFIED' if may_cross or near or too_few_fail
                        else 'NO_IDENTIFIED_ONE_PERCENT_TAIL_RISK'),
                observed_failure_fraction=float(phat),plausible_failure_upper=float(plausible_upper),
                timeout_cutoff=float(timeout_s+failure_penalty_s),
                heuristic_not_confidence_bound=True)


def weighted_p99(samples):
    """Empirical weighted 0.99 quantile; no unverified quantile error bound."""
    pairs=sorted((float(v),float(w)) for v,w in samples)
    if not pairs:return None
    n=sum(w for _,w in pairs)
    cut=.99*n;cum=0.
    for v,w in pairs:
        cum+=w
        if cum>=cut:return v
    return pairs[-1][0]


def _fresh_sim(env,layout,scheduler,timeout,opening,logical_prefix):
    if not 0<=opening or logical_prefix<0:
        raise ValueError('Bad physical opening')
    e=deepcopy(env)
    e.w.t=float(opening)
    sim=StreamingFastPeriodSimulator(e,layout,scheduler,0,0,False,
                                     request_timeout_seconds=timeout)
    sim.now=float(opening)
    sim.start=float(opening)
    sim.activity_last=float(opening)
    sim.cohort_last=float(opening)
    for r in sim.resources:r.last=float(opening)
    sim.requests=RequestIndex(next_id=int(logical_prefix),archived_count=int(logical_prefix))
    sim.physical_completions=int(logical_prefix)
    return sim


def _run_local(env,layout,scheduler,timeout,tape,times,lo,hi,score_lo,score_hi):
    """Physical local run: warmed from EMPTY state, not certified as exact."""
    if not(lo<=score_lo<score_hi<=hi):raise ValueError('Bad local interval')
    l=int(np.searchsorted(times,lo,side='left'))
    h=int(np.searchsorted(times,hi,side='left'))
    sim=_fresh_sim(env,layout,scheduler,timeout,lo,l)
    sim.add_arrivals(tape[l:h]);sim.run_until(hi)
    scores=[];n=0;failed=0;sum_delay=0.
    for req in sim.requests:
        if score_lo<=req.arrival.time<score_hi:
            if req.lifecycle_status not in ('COMPLETED','TIMED_OUT'):
                raise AssertionError('Unsettled scored request: tail is too short')
            delay=(float(req.finish-req.arrival.time)
                   if req.lifecycle_status=='COMPLETED'
                   else float(req.deadline-req.arrival.time+sim.env.failure_penalty))
            scores.append(delay);n+=1;failed+=int(req.lifecycle_status=='TIMED_OUT');sum_delay+=delay
    return sim,dict(n=n,failed=failed,delay_sum=sum_delay,delays=scores,
                    warm_start=lo,score_start=score_lo,score_end=score_hi)


def summarize_boundary(sim):
    work=foreground_work_state(sim)
    cpu=sum(float(r.outstanding()) for r in sim.cpu)
    wired=sum(float(r.outstanding()) for r in sim.wired)
    wireless=sum(float(r.outstanding()) for r in sim.wireless)
    return dict(active=len(work),cpu_work=cpu,wired_work=wired,wireless_work=wireless,
                cpu_by_node=[float(r.outstanding()) for r in sim.cpu],
                wired_by_link=[float(r.outstanding()) for r in sim.wired],
                wireless_by_access=[float(r.outstanding()) for r in sim.wireless],
                arrivals_id_counter=len(sim.requests),
                active_job_ids=sorted(int(x) for x in work),
                work=work)


def compare_boundary(a,b,atol=1e-8):
    """Agreement between two empty-start warmups: empirical, NOT a proof."""
    a,b=summarize_boundary(a),summarize_boundary(b)
    if a['work'].keys()!=b['work'].keys():return False
    for ident in a['work']:
        x,y=a['work'][ident],b['work'][ident]
        if x[:5]!=y[:5] or not np.allclose(x[5:],y[5:],atol=atol,rtol=0):return False
    return all(abs(a[k]-b[k])<=atol for k in ('cpu_work','wired_work','wireless_work'))


def run_fast_probe(env,layout,scheduler,tape,*,macro_start=0.,timeout=1.5,
                   samples_per_stratum=2,warmup_seconds=8.,
                   short_boundary_warmup=8.,long_boundary_warmup=16.,
                   sample_seed=17,stateless_scheduler=True,background_absent=True,
                   sampling_mode='time'):
    """Estimate one new policy's macro costs and successor with physically run probes.

    All returned values are explicitly APPROXIMATE. The learned/dynamic D/S must
    be frozen inside this 7200-second macro; no queued background/migration work
    is representable in the fresh-start local evaluator.
    """
    _period_bounds(float(macro_start),float(macro_start)+MACRO_SECONDS)
    if not stateless_scheduler or not background_absent:
        raise UncalibratedApproximation('P5 local warmup has no proof with stateful S/background')
    if not (0<warmup_seconds and 0<short_boundary_warmup<long_boundary_warmup<MACRO_SECONDS):
        raise ValueError('Bad physical warmups')
    if not np.asarray(layout,dtype=bool).any(axis=1).all():
        raise ValueError('Uncovered physical deployment')
    e=macro_start+MACRO_SECONDS
    times=_times(tape)
    if len(times) and (times[0]<macro_start or times[-1]>=e):
        raise ValueError('Tape contains arrival outside this macro')
    if sampling_mode=='time':
        choices=time_blocks(macro_start,samples_per_stratum,sample_seed)
    elif sampling_mode=='risk':
        choices=time_blocks_risk(macro_start,tape,env,samples_per_stratum,sample_seed)
    else:
        raise ValueError('Unknown sample selection mode')
    began=time.perf_counter()
    summaries=[];weighted=[];N=F=D=0.
    longest=max(([timeout] if isinstance(timeout,(int,float)) else list(timeout)))
    for sample in choices:
        a=sample['start'];b=a+BLOCK_SECONDS
        lo=max(macro_start,a-warmup_seconds)
        hi=min(e+longest,b+longest)
        sim,r=_run_local(env,layout,scheduler,timeout,tape,times,lo,hi,a,b)
        w=sample['weight']
        N+=w*r['n'];F+=w*r['failed'];D+=w*r['delay_sum']
        weighted.extend((d,w) for d in r['delays'])
        summaries.append({k:v for k,v in {**sample,**r}.items() if k!='delays'})
    mean=float(D/N) if N>0 else None
    failure=float(F/N) if N>0 else None
    p99=weighted_p99(weighted)
    # Independently warm up the real boundary from two different cutoffs.
    def tail(warm):
        lo=max(macro_start,e-float(warm))
        l=int(np.searchsorted(times,lo,side='left'))
        sim=_fresh_sim(env,layout,scheduler,timeout,lo,l)
        sim.add_arrivals(tape[l:]);sim.run_until(e)
        return sim
    short=tail(short_boundary_warmup)
    long=tail(long_boundary_warmup)
    matches=compare_boundary(short,long)
    after=summarize_boundary(long)
    # Only aggregate queue state is returned. No fabricated P1 checkpoint/reward.
    after.pop('work')
    output=dict(kind='P5_EMPIRICAL_MACRO_ESTIMATE',macro_start=macro_start,
                physical_seconds=MACRO_SECONDS,approximate=True,
                training_authorized=False,successor_proven_exact=False,
                replayed_seconds=sum(s['score_end']-s['warm_start']+longest for s in summaries)
                                 +short_boundary_warmup+long_boundary_warmup,
                elapsed_wall_seconds=time.perf_counter()-began,
                samples=summaries,sample_count=len(summaries),
                penalized_e2e_seconds=mean,timeout_fraction=failure,
                p99_penalized_seconds=p99,estimated_requests=N,
                total_observed_requests=sum(x['n'] for x in summaries),
                tail_warmup_match=matches,proposed_boundary=after,
                conditions=dict(policy_stateless=stateless_scheduler,background_absent=background_absent,
                                warmup_seconds=warmup_seconds,timeout=timeout,
                                sampling_mode=sampling_mode,
                                boundary_warmups=[short_boundary_warmup,long_boundary_warmup]))
    output['post_boundary_competition_unobserved']=any(
        row['score_end']+longest>e for row in summaries)
    output['p99_risk_gate']=p99_failure_guard(output,timeout_s=longest,
                                               failure_penalty_s=float(env.failure_penalty))
    return output


@dataclass(frozen=True)
class EmpiricalErrorLimits:
    """Absolute held-out errors. These are NOT universal mathematical bounds."""
    max_mean_seconds:float
    max_failure_fraction:float
    max_p99_seconds:float
    max_cpu_work:float
    max_link_work:float
    max_active_count:int


def calibrate_errors(rows, *, min_cases=8):
    """Calibrate on disjoint policy/traffic full-physics pairs; fail if too few."""
    if len(rows)<min_cases:raise UncalibratedApproximation('Too few independent calibration cases')
    keys=('mean_seconds','failure_fraction','p99_seconds','cpu_work','link_work','active_count')
    results={k:[] for k in keys}
    for row in rows:
        truth,pred=row['truth'],row['estimate']
        for k in keys:
            if not math.isfinite(float(truth[k])) or not math.isfinite(float(pred[k])):
                raise ValueError('Nonfinite reference metric')
            results[k].append(abs(float(truth[k])-float(pred[k])))
    return dict(calibration_cases=len(rows),worst_observed_errors={k:max(v) for k,v in results.items()},
                observation_only=True,distribution_free_universal_bound=False,
                note='Observed maxima are NOT a future-policy guarantee. Evaluate holdout and support checks.')


def assess_prediction(estimate,calibration,*,limits:EmpiricalErrorLimits,
                      policy_in_calibration_support=False,independent_holdout_passed=False):
    """Never claim training safety from agreement of two short warmups alone."""
    if estimate.get('kind')!='P5_EMPIRICAL_MACRO_ESTIMATE':
        raise ValueError('Unknown approximation provenance')
    gates=dict(tail_consistency=bool(estimate['tail_warmup_match']),
               p99_tail_guard=not estimate['p99_risk_gate']['rejected'],
               complete_post_window_competition=not estimate['post_boundary_competition_unobserved'],
               calibration_size=int(calibration.get('calibration_cases',0))>=8,
               policy_in_support=bool(policy_in_calibration_support),
               independent_holdout=bool(independent_holdout_passed))
    errors=calibration.get('worst_observed_errors',{})
    caps=dict(mean_seconds=limits.max_mean_seconds,
              failure_fraction=limits.max_failure_fraction,p99_seconds=limits.max_p99_seconds,
              cpu_work=limits.max_cpu_work,link_work=limits.max_link_work,
              active_count=limits.max_active_count)
    gates['historic_error_targets']=bool(all(errors.get(k,float('inf'))<=x for k,x in caps.items()))
    # An empirically acceptable scalar prediction is not a valid exact P1
    # RequestIndex/Resource checkpoint. Handoff must explicitly opt in to
    # approximate training with a separately designed macro state interface.
    return dict(gates=gates,all_gates_passed=all(gates.values()),
                exact_successor_available=False,training_authorized=False,
                fallback='FULL_P4_PHYSICAL',
                reason='No exact per-request event state; calibration cannot certify arbitrary policy paths')
