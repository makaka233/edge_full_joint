"""P2: audited 24-s *statistics* from complete, settled macro references.

This module NEVER advances the true physical state and NEVER grants training
permission. It provides an inspectable candidate estimator and independent
holdout error audit. Arbitrary D/S/T changes make a new calibration domain.
"""
from __future__ import annotations
from dataclasses import dataclass
from math import floor, isfinite, sqrt
from statistics import NormalDist
from collections import defaultdict
import numpy as np

MACRO=7200.0
BLOCK=24.0
STRATA=((0,12),(12,100),(100,200),(200,300))
SIZES=(12,88,100,100)
assert sum(SIZES)==300


@dataclass(frozen=True)
class BlockOutcome:
    block: int
    delays: tuple[float,...]
    failures: int

    def __post_init__(self):
        if not (0 <= self.block < 300) or self.failures < 0 or self.failures > len(self.delays):
            raise ValueError('Invalid physical block label or timeout count')
        if any(not isfinite(float(d)) or d < 0 for d in self.delays):
            raise ValueError('Nonfinite/negative request delay')

    @property
    def n(self):return len(self.delays)
    @property
    def delay_sum(self):return sum(self.delays)


def truth_from_requests(requests, macro_period, *, failure_penalty):
    """Use full-physical *terminal* requests; no window-end censoring shortcuts."""
    if not isfinite(failure_penalty) or failure_penalty < 0:raise ValueError('Invalid failure penalty')
    begin=float(macro_period)*MACRO
    blocks=[([],0) for _ in range(300)]
    seen=set()
    for r in requests:
        arrival=float(r.arrival.time)
        if not (begin <= arrival < begin+MACRO):continue
        if r.id in seen:raise ValueError('Duplicate request ID in full physical truth')
        seen.add(r.id)
        ix=int(floor((arrival-begin)/BLOCK))
        status=r.lifecycle_status
        if status=='COMPLETED':
            if r.finish is None or r.finish>r.deadline+1e-8:raise ValueError('Invalid completion')
            delay=r.finish-arrival;fail=0
        elif status=='TIMED_OUT':
            if r.timed_out_at is None or abs(r.timed_out_at-r.deadline)>1e-8:
                raise ValueError('Invalid deadline cancellation')
            delay=r.deadline-arrival+failure_penalty;fail=1
        else:raise ValueError('Full reference has unsettled requests')
        blocks[ix][0].append(float(delay))
        blocks[ix]=(blocks[ix][0],blocks[ix][1]+fail)
    return tuple(BlockOutcome(i,tuple(row[0]),row[1]) for i,row in enumerate(blocks))


def truth_metrics(blocks):
    if len(blocks)!=300 or set(x.block for x in blocks)!=set(range(300)):
        raise ValueError('Need exactly 300 complete 24s blocks')
    n=sum(x.n for x in blocks);fail=sum(x.failures for x in blocks)
    vals=np.array([v for x in blocks for v in x.delays],dtype=float)
    return dict(requests=n,timed_out=fail,penalized_mean_seconds=float(vals.mean()) if n else None,
                timeout_fraction=fail/n if n else None,
                p99_penalized_seconds=float(np.quantile(vals,.99)) if n else None)


def sample_blocks(macro_period, sample_seed, counts=(1,1,1,1)):
    """Sample without replacement; seed depends on time, not on actions/outcomes."""
    if len(counts)!=4 or any(not isinstance(k,int) or not 1<=k<=SIZE
                            for k,SIZE in zip(counts,SIZES)):
        raise ValueError('Invalid stratified block counts')
    rng=np.random.default_rng(np.random.SeedSequence([int(sample_seed),int(macro_period),7200,24]))
    ids=[]
    for (lo,hi),count in zip(STRATA,counts):
        ids.extend(sorted(map(int,rng.choice(np.arange(lo,hi),size=count,replace=False))))
    return tuple(ids)


def weighted_quantile(value_weight_pairs,q):
    """Frequency-weighted linear order statistic (NumPy-compatible for w=1).

    The returned value is approximate for fractional HT weights; unlike averaging
    per-window P99, it preserves the entire sampled request-level distribution.
    """
    if not 0<=q<=1:raise ValueError('Invalid quantile')
    pairs=sorted((float(v),float(w)) for v,w in value_weight_pairs)
    if not pairs:return None
    if any(not isfinite(v) or not isfinite(w) or w<=0 for v,w in pairs):
        raise ValueError('Invalid weighted samples')
    cumulative=np.cumsum([w for _,w in pairs]);total=float(cumulative[-1])
    if total<=1:return pairs[0][0]
    h=(total-1)*q
    a=int(floor(h));b=int(np.ceil(h))
    def at(index):
        ix=int(np.searchsorted(cumulative,index,side='right'))
        return pairs[min(ix,len(pairs)-1)][0]
    frac=h-a
    return (1-frac)*at(a)+frac*at(b)


def estimate(blocks, selected):
    """Horvitz-Thompson count/delay totals; ratio mean, cluster linearized SE.

    95% intervals are *diagnostic*, not distribution-free guarantees. Rare P99,
    regime shifts and effective coverage require held-out full references.
    """
    if len(blocks)!=300 or set(x.block for x in blocks)!=set(range(300)):
        raise ValueError('Complete 300-block population identities required')
    if len(set(selected))!=len(selected) or not selected:raise ValueError('Invalid sample selection')
    if any(not isinstance(x,int) or x not in range(300) for x in selected):
        raise ValueError('Sample block outside macro window')
    counts=[];observations=[];pairs=[]
    for (lo,hi),size in zip(STRATA,SIZES):
        items=[blocks[x] for x in selected if lo<=x<hi]
        if not items:raise ValueError('Every declared stratum must be sampled')
        m=len(items);w=size/m;counts.append(m)
        observations.extend((b,w) for b in items)
        pairs.extend((v,w) for b in items for v in b.delays)
    n_hat=sum(b.n*w for b,w in observations)
    f_hat=sum(b.failures*w for b,w in observations)
    d_hat=sum(b.delay_sum*w for b,w in observations)
    if n_hat<=0:
        return dict(blocks_sampled=len(selected), counts_by_stratum=counts,
                    requests_estimate=0.,timed_out_estimate=0.,
                    penalized_mean_seconds=None,timeout_fraction=None,p99_penalized_seconds=None,
                    mean_se=None,timeout_fraction_se=None,reliable=False,
                    warning='Zero sampled requests; cannot estimate nonzero arrival periods')
    mean=d_hat/n_hat;fraction=f_hat/n_hat

    def se(target,extract):
        variance=0.
        for (lo,hi),size,m in zip(STRATA,SIZES,counts):
            if m<2:return None
            vals=[extract(blocks[ix])-target*blocks[ix].n for ix in selected if lo<=ix<hi]
            variance+=size**2*(1-m/size)*np.var(vals,ddof=1)/m
        return sqrt(max(0.,variance))/n_hat

    mean_se=se(mean,lambda b:b.delay_sum)
    timeout_se=se(fraction,lambda b:b.failures)
    return dict(blocks_sampled=len(selected),counts_by_stratum=counts,
                requests_estimate=float(n_hat),timed_out_estimate=float(f_hat),
                penalized_mean_seconds=float(mean),timeout_fraction=float(fraction),
                p99_penalized_seconds=weighted_quantile(pairs,.99),
                mean_se=mean_se,timeout_fraction_se=timeout_se,
                effective_request_count=(sum(w for _,w in pairs)**2/sum(w*w for _,w in pairs)),
                reliable=False,
                warning='Uncertified ratio/P99 estimator. No physical next state; FULL required for training.')


def audit_holdout(cases, *, max_mean_abs_error_seconds=0.02,
                  max_failure_abs_error=0.02, max_p99_abs_error_seconds=0.1):
    """Report errors; NEVER issue online-training authorization.

    cases are independent holdout tuples (truth_metrics, estimate). Authors
    must predeclare heldout scenarios and thresholds before inspecting errors.
    """
    errors=[]
    for label,truth,est in cases:
        row=dict(case=str(label),sampled_blocks=est.get('blocks_sampled'),
                 truth_requests=truth['requests'])
        for attr,err_name in [('penalized_mean_seconds','mean_abs_error_seconds'),
                              ('timeout_fraction','failure_abs_error'),
                              ('p99_penalized_seconds','p99_abs_error_seconds')]:
            a,b=truth[attr],est[attr]
            row[err_name]=abs(a-b) if a is not None and b is not None else None
        errors.append(row)
    limits={'mean_abs_error_seconds':max_mean_abs_error_seconds,
            'failure_abs_error':max_failure_abs_error,
            'p99_abs_error_seconds':max_p99_abs_error_seconds}
    within=bool(errors) and all(row[k] is not None and row[k]<=v
                                for row in errors for k,v in limits.items())
    return dict(cases=errors,predeclared_error_thresholds=limits,
                all_holdout_errors_within_thresholds=within,
                online_training_authorized=False,
                exact_successor_state_available=False,
                note='Only offline validation. FAST cannot advance arbitrary 7200s queues.')
