"""Paired, causal short-window physics: failures are valid, macro values uncertain.

No full-P4 reward is manufactured. Frozen S and identical exogenous arrivals
are used for incumbent and candidate layouts. Pairwise estimates are checked
against independent complete 7200-second P4 physical reference runs.
"""
from __future__ import annotations
import time
import numpy as np
from scipy.stats import t as student_t
from .p5_surrogate import _run_local
from .macro_preflight import inspect_full_tape

PERIOD=7200.
STRATA=6
SCORE=40.
TIMEOUT=1.5
WARMUPS=(24.,48.)

def windows(period,seed,replicas=2):
    if replicas not in (2,4):raise ValueError('2 or 4 samples/stratum required')
    rng=np.random.default_rng(int(seed)+1009*int(period)+16719)
    selections=[]
    for band in range(STRATA):
        lo=period*PERIOD+1200.*band
        occupied=[]
        for j in range(replicas):
            for _ in range(2000):
                a=lo+48.+rng.uniform(0.,1200.-48.-SCORE-TIMEOUT)
                pair=(a-48.,a+SCORE+TIMEOUT)
                if any(min(pair[1],prior[1])>max(pair[0],prior[0])
                       for prior in occupied):continue
                occupied.append(pair)
                selections.append(dict(band=band,replicate=j,start=float(a),
                                       end=float(a+SCORE)))
                break
            else:raise RuntimeError('Non-overlapping windows impossible')
    return selections

def _physical(env,layout,s,tape,times,period,win,warmup):
    lo=max(period*PERIOD,win['start']-warmup)
    sim,result=_run_local(env,layout,s,TIMEOUT,tape,times,lo,
                          win['end']+TIMEOUT+1e-5,win['start'],win['end'])
    if result['n']==0:raise ValueError('No actual scored requests')
    return result

def paired_credit(env,incumbent,candidate,scheduler,tape,*,period,seed,
                  holding_incumbent,holding_candidate,
                  switch_incumbent=0.,switch_candidate=0.,
                  replicas=2,warmup_tolerance=.020,confidence=.99,
                  precheck=True):
    """Empirical paired advantage and strict provenance, NOT a P4 certificate."""
    started=time.perf_counter()
    start=float(period)*PERIOD
    times=np.fromiter((float(q.time) for q in tape),float,count=len(tape))
    if not len(times) or times[0]<start or times[-1]>=start+PERIOD or np.any(np.diff(times)<0):
        raise ValueError('A complete ordered 7200s exogenous tape is required')
    chosen=windows(period,seed,replicas)
    counts=np.histogram(times,bins=np.linspace(start,start+PERIOD,STRATA+1))[0]
    if min(counts)==0:raise RuntimeError('Empty physical demand stratum')
    weights=counts/counts.sum()
    risk=(inspect_full_tape(env,candidate,tape,period=period,
          score_windows=[dict(start=w['start'],end=w['end']) for w in chosen])
          if precheck else None)
    rows=[]
    maximum_bias=0.
    timeouts=0
    for w in chosen:
        a24=_physical(env,incumbent,scheduler,tape,times,period,w,24.)
        b24=_physical(env,candidate,scheduler,tape,times,period,w,24.)
        a48=_physical(env,incumbent,scheduler,tape,times,period,w,48.)
        b48=_physical(env,candidate,scheduler,tape,times,period,w,48.)
        if not (a24['n']==a48['n']==b24['n']==b48['n']):
            raise AssertionError('Different scored cohorts under two layouts/warmups')
        bias=max(np.max(np.abs(np.asarray(a24['delays'])-np.asarray(a48['delays']))),
                 np.max(np.abs(np.asarray(b24['delays'])-np.asarray(b48['delays']))))
        maximum_bias=max(maximum_bias,float(bias))
        timeouts+=a48['failed']+b48['failed']
        rows.append(dict(band=w['band'],replicate=w['replicate'],
             start=w['start'],end=w['end'],n=int(a48['n']),
             incumbent_mean_s=a48['delay_sum']/a48['n'],
             candidate_mean_s=b48['delay_sum']/b48['n'],
             incumbent_timeout=int(a48['failed']),candidate_timeout=int(b48['failed']),
             difference_s=(b48['delay_sum']-a48['delay_sum'])/a48['n'],
             warmup_max_abs_delay_error=float(bias)))
    old=np.zeros(STRATA)
    new=np.zeros(STRATA)
    relative=np.zeros(STRATA)
    within=np.zeros(STRATA)
    for band in range(STRATA):
        group=[r for r in rows if r['band']==band]
        ds=np.asarray([r['difference_s'] for r in group])
        old[band]=np.mean([r['incumbent_mean_s'] for r in group])
        new[band]=np.mean([r['candidate_mean_s'] for r in group])
        relative[band]=ds.mean()
        within[band]=np.var(ds,ddof=1)
    expected_old=float(weights@old)
    expected_new=float(weights@new)
    wc=float(env.cost['delay_weight'])
    gain=-wc*float(weights@relative)-float(holding_candidate)+float(holding_incumbent)
    gain+=float(switch_incumbent)-float(switch_candidate)
    contributions=weights**2*within/replicas
    se=float(np.sqrt(contributions.sum()))
    if contributions.sum()>0:
        denom=np.sum(contributions**2/(replicas-1))
        dof=float(contributions.sum()**2/denom) if denom else float('inf')
        critical=float(student_t.ppf((1.+confidence)/2.,dof))
    else:dof=float('inf');critical=0.
    radius=wc*se*critical
    low,high=gain-radius,gain+radius
    physical_bad=bool(timeouts)
    preflight_flags={} if risk is None else risk['reasons']
    if maximum_bias>warmup_tolerance:
        status='WARMUP_NOT_EQUIVALENT'
    elif preflight_flags:
        status='EXOGENOUS_SPIKE_NEEDS_EXACT'
    elif low>0:
        status='EMPIRICAL_POSITIVE_GAIN'
    elif high<0:
        status='EMPIRICAL_NEGATIVE_GAIN'
    else:
        status='NO_RESOLVED_ADVANTAGE'
    return dict(schema='PAIRED_MICRO_PHYSICAL_CREDIT_V1',status=status,
        sample_count=len(rows),simulated_seconds_per_layout=len(rows)*SCORE,
        full_reference_seconds=PERIOD,full_macro_request_count=len(tape),
        physical_failures_observed=physical_bad,timeout_observed_count=timeouts,
        timeout_is_valid_training_data=True,timeout_does_not_gate_credit=True,
        old_mean_s=expected_old,new_mean_s=expected_new,
        gain_reward_candidate_minus_incumbent=gain,
        empirical_interval=[float(low),float(high)],empirical_se_s=se,
        max_24_vs_48_request_difference_seconds=maximum_bias,
        prior_exogenous_risk=preflight_flags,raw_paired_windows=rows,
        physical_fee_exact=True,estimated_macro_gain_only=True,
        fast_policy_training_authorized=False,
        independent_P4_validation_required=True,
        interval_is_not_universal_P4_error_bound=True,
        actual_wall_seconds=time.perf_counter()-started)
