"""Risk-guarded 6x40s sampling and compact D/T macro-state reconstruction.

The scalar macro outcome is an ESTIMATE, never an original physical Reward.
The 24/48s boundary shadow is EMPIRICAL unless a P4 regenerative gap
certifies its causality. No D/S/T training is authorized by this module.
"""
from __future__ import annotations
from hashlib import sha256
from math import sqrt
import json
import time
import numpy as np

from .p5_surrogate import _run_local, _fresh_sim, summarize_boundary, weighted_p99
from .p4_certified import (
    NotCertified, guarded_last_clear_gap, certified_queue_suffix
)

MACRO_SECONDS=7200.
SCORE_SECONDS=40.
WARM_SECONDS=24.
TIMEOUT_SECONDS=1.5
STRATA=6
BAND_SECONDS=1200.


def failure_screen(successes, total, z=1.96):
    """Wilson *screen*, not a confidence guarantee for correlated queues."""
    if total<=0:return (0.,1.)
    p=successes/total
    q=z*z
    d=1+q/total
    c=(p+q/(2*total))/d
    r=z*sqrt(max(0.,p*(1-p)/total+q/(4*total*total)))/d
    return max(0.,c-r),min(1.,c+r)


def assess_risk(rows, timeout=TIMEOUT_SECONDS):
    n=sum(x['n'] for x in rows)
    f=sum(x['failed'] for x in rows)
    if n<=0:return dict(high_risk=True,reason=['NO_SCORED_REQUESTS'])
    low,high=failure_screen(f,n)
    p99=weighted_p99([(x,1.) for row in rows for x in row['delays']])
    maximum=max(row['max_delay'] for row in rows)
    reasons=[]
    if f>0:reasons.append('OBSERVED_FAILURES')
    if low<=.01<=high:reasons.append('P99_FAILURE_THRESHOLD_CROSSED')
    if timeout*.9<=maximum<timeout+1.:reasons.append('NEAR_DEADLINE')
    if p99 is not None and p99>timeout:reasons.append('FAILURE_TAIL_P99')
    if max(x['mean_delay'] for x in rows)>.8*timeout:
        reasons.append('HIGH_WINDOW_MEAN')
    return dict(high_risk=bool(reasons),reason=reasons,
       observed_fail_fraction=f/n,observed_failed=f,
       screening_interval=[low,high],sample_p99=p99,
       score_request_count=n,window_count=len(rows),
       dependent_queue_confidence_not_proven=True)


def _sample_rows(env, layout, scheduler, tape, *, period, selected,
                 seed, additional=False):
    stamp=period*MACRO_SECONDS
    if len(selected)!=STRATA or {w['stratum'] for w in selected}!=set(range(STRATA)):
        raise ValueError('Exactly one registered window per 1200s stratum is needed')
    pre={int(w['stratum']):w for w in selected}
    rng=np.random.default_rng(146911+seed+period*997)
    times=np.fromiter((float(a.time) for a in tape),float,count=len(tape))
    if any(float(a.time)<stamp or float(a.time)>=stamp+MACRO_SECONDS for a in tape):
        raise ValueError('Complete input tape does not match macro')
    if len(times)>1 and np.any(np.diff(times)<0):raise ValueError('Tape not ordered')
    results=[]
    for s in range(STRATA):
        ref=pre[s]
        if additional:
            band_start=stamp+s*BAND_SECONDS
            for _ in range(128):
                a=band_start+WARM_SECONDS+rng.uniform(
                    0.,BAND_SECONDS-2*WARM_SECONDS-SCORE_SECONDS-TIMEOUT_SECONDS)
                b=a+SCORE_SECONDS
                # Enforce disjoint [preheat,score] windows.
                if (min(b,ref['end'])-max(a-WARM_SECONDS,
                                         ref['start']-WARM_SECONDS))<=0:break
            else:raise RuntimeError('Could not select non-overlapping validation window')
        else:
            a=float(ref['start']);b=float(ref['end'])
        lo=max(stamp,a-WARM_SECONDS)
        sim,r=_run_local(env,layout,scheduler,TIMEOUT_SECONDS,tape,times,lo,
             b+TIMEOUT_SECONDS+1.e-5,a,b)
        if r['n']<=0:raise ValueError('No scored arrivals in chosen physical window')
        results.append(dict(stratum=s,kind='additional' if additional else 'base',
            start=a,end=b,n=r['n'],failed=r['failed'],delay_sum=r['delay_sum'],
            mean_delay=r['delay_sum']/r['n'],
            max_delay=max(r['delays']) if r['delays'] else 0.,
            delays=r['delays']))
    return results


def summarize_samples(rows):
    bands={s:[] for s in range(STRATA)}
    for r in rows:bands[r['stratum']].append(r)
    if any(not v for v in bands.values()):raise ValueError('Missing strata')
    count=cost=fail=0.; scores=[];details=[]
    for j,collection in bands.items():
        weight=BAND_SECONDS/(SCORE_SECONDS*len(collection))
        for r in collection:
            count+=weight*r['n']
            cost+=weight*r['delay_sum']
            fail+=weight*r['failed']
            scores.extend((x,weight) for x in r['delays'])
            details.append(dict(stratum=j,start=r['start'],end=r['end'],
                scored_requests=r['n'],timeouts=r['failed'],
                score_mean_ms=1000*r['mean_delay'],
                expansion_weight=weight,kind=r['kind']))
    return dict(mean_e2e_ms=1000*cost/count,p99_seconds=weighted_p99(scores),
       timeout_fraction=fail/count,estimated_request_count=count,
       scored_requests=sum(r['n'] for r in rows),
       sampling_wall_duration_seconds=len(rows)*SCORE_SECONDS,
       weighted_windows=details)


def guarded_sample(env,layout,scheduler,tape,*,period,selected,seed):
    started=time.perf_counter()
    first=_sample_rows(env,layout,scheduler,tape,period=period,selected=selected,
                       seed=seed)
    firstrisk=assess_risk(first)
    allrows=first
    secondrisk=None
    if firstrisk['high_risk']:
        second=_sample_rows(env,layout,scheduler,tape,period=period,
                            selected=selected,seed=seed,additional=True)
        allrows=first+second
        secondrisk=assess_risk(allrows)
    risk=secondrisk or firstrisk
    # Risk in the additional windows must fail closed; don't discard failure.
    fallback=bool(risk['high_risk'])
    return dict(kind='GUARDED_6X40',sample=summarize_samples(allrows),
       initial_risk=firstrisk,final_risk=risk,
       escalated_to_12=bool(secondrisk),
       final_decision='FULL_REQUIRED' if fallback else 'ESTIMATE_CANDIDATE',
       exact_fallback_required=fallback,wall_seconds=time.perf_counter()-started,
       training_authorized=False)


def _run_terminal(env,layout,scheduler,tape,period,prefix,seconds):
    end=(period+1)*MACRO_SECONDS; lo=end-seconds
    times=np.fromiter((float(x.time) for x in tape),float,count=len(tape))
    k=int(np.searchsorted(times,lo,side='left'))
    sim=_fresh_sim(env,layout,scheduler,TIMEOUT_SECONDS,lo,prefix+k)
    sim.add_arrivals(tape[k:]);sim.run_until(end)
    return summarize_boundary(sim)


def same_work(a,b,tol=1.e-8):
    x,y=a['work'],b['work']
    if x.keys()!=y.keys():return False
    for i in x:
        if x[i][:5]!=y[i][:5]:return False
        if not np.allclose(x[i][5:],y[i][5:],atol=tol,rtol=0):return False
    return all(abs(a[k]-b[k])<=tol for k in
               ('cpu_work','wired_work','wireless_work'))


def macro_demand(env,tape):
    counts=np.zeros((env.N,len(env.c.services)),np.int64)
    for a in tape:counts[a.access,a.service]+=1
    groups=np.zeros((len(env.c.region_phases),len(env.c.services)),np.int64)
    for n in range(env.N):groups[int(env.w.regions[n])]+=counts[n]
    return dict(request_count=int(counts.sum()),
       node_service_rate=(counts/MACRO_SECONDS).tolist(),
       region_service_rate=(groups/MACRO_SECONDS).tolist(),
       per_service_rate=(counts.sum(0)/MACRO_SECONDS).tolist())


def macro_state(env,layout,scheduler,tape,*,period,prefix=0,previous=None):
    """Carry demand + bounded active jobs only; NEVER a P4 checkpoint."""
    end=(period+1)*MACRO_SECONDS
    if previous is not None and abs(previous['end_seconds']-period*MACRO_SECONDS)>1e-8:
        raise ValueError('Nonconsecutive GS state')
    a=_run_terminal(env,layout,scheduler,tape,period,prefix,24.)
    b=_run_terminal(env,layout,scheduler,tape,period,prefix,48.)
    match=same_work(a,b)
    status='EMPIRICAL_MATCH' if match else 'FULL_REQUIRED'
    proof=None
    if match:
        try:
            (cut,skipped,gap),_=guarded_last_clear_gap(tape,
                start=period*MACRO_SECONDS,end=end,max_timeout=TIMEOUT_SECONDS)
            if end-cut<=96.:
                proven,cert=certified_queue_suffix(env,layout,scheduler,tape,
                    start=period*MACRO_SECONDS,end=end,
                    global_id_at_start=prefix,
                    request_timeout_seconds=TIMEOUT_SECONDS,
                    background_absent_all_period=True,
                    deployment_static_all_period=True,
                    scheduler_stateless=True,
                    model_has_no_other_persistent_work=True)
                if same_work(a,summarize_boundary(proven)):
                    status='EXACT_CERTIFIED'
                    proof=dict(cut=cert.cut_seconds,replayed=cert.replayed_arrivals,
                               skipped=cert.skipped_arrivals)
                else:status='FULL_REQUIRED'
        except NotCertified:
            pass
    demand=macro_demand(env,tape)
    oldregion=None if previous is None else np.asarray(previous['demand']['region_service_rate'])
    nowregion=np.asarray(demand['region_service_rate'])
    sha=sha256(np.asarray(layout,dtype=np.uint8).tobytes()).hexdigest()
    active=a if match else b
    compact=dict(schema='FAST_MACRO_STATE_V1',period=period,end_seconds=end,
       deployment_sha256=sha,cumulative_arrival_counter=prefix+len(tape),
       demand=demand,
       region_service_drift=None if oldregion is None else
            (nowregion-oldregion).tolist(),
       queue=dict(status=status,empirical_24_48_match=match,
          exact_causal_proof=proof,active_foreground=active['active'],
          cpu_remaining=active['cpu_by_node'],
          wired_remaining=active['wired_by_link'],
          wireless_remaining=active['wireless_by_access'],
          live_request_ids=active['active_job_ids']),
       can_restore_original_p4_checkpoint=False,
       sampled_reward_is_exact=False,formal_D_T_training_authorized=False)
    return compact
