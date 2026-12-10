"""P3: exogenous-tape-aware stratified OFFLINE statistics audit.

Designed to address P2's time-uniform 24-second sample missing short bursts.
Selects certainty 24-second blocks from EXOGENOUS arrival counts / declared
service work; all remaining blocks have nonzero inclusion probability within
four fixed time strata, so count / delay / failure totals use valid HT weights.

This module does NOT fabricate the physical state at any sampled opening.
It cannot be used to advance macro state or emit official training Reward.
No physical outcomes, scheduler actions, deployments or future policy states
are used to choose the blocks.
"""
from __future__ import annotations
from dataclasses import dataclass
from math import floor, isfinite, sqrt
from hashlib import sha256
import json
import numpy as np
from .p2_sampling import BLOCK, STRATA, weighted_quantile, BlockOutcome


@dataclass(frozen=True)
class RiskSamplingPlan:
    macro_period: int
    selected: tuple[int, ...]
    certainty: tuple[int, ...]
    weights: tuple[float, ...]
    tape_sha256: str
    budget: int
    score_version: str = 'exogenous-count-cpu-v1'

    def __post_init__(self):
        if not (len(self.selected) == len(self.weights) == self.budget
                and len(set(self.selected)) == len(self.selected)
                and set(self.certainty).issubset(self.selected)
                and all(0 <= i < 300 for i in self.selected)
                and all(isfinite(x) and x >= 1 for x in self.weights)):
            raise ValueError('Invalid trace-based sampling plan')

    def as_record(self):
        return dict(macro_period=self.macro_period,selected=list(self.selected),
                    certainty=list(self.certainty),weights=list(self.weights),
                    tape_sha256=self.tape_sha256,budget=self.budget,
                    score_version=self.score_version)


def canonical_tape(arrivals):
    """Hash all declared exogenous arrivals, independently of Python list order."""
    rows=sorted((float(a.time),int(a.user),int(a.access),int(a.service)) for a in arrivals)
    if any(not isfinite(t) for t,*_ in rows):raise ValueError('Nonfinite arrival timestamp')
    return sha256(json.dumps(rows,separators=(',',':'),allow_nan=False).encode('utf-8')).hexdigest()


def plan_from_arrivals(arrivals, *, period=0, seed=20261210, budget=16,
                       stage_cpu_by_service=None, certainty_budget=4,
                       complete_tape=False):
    """Plan a cost-efficient sample using only exogenous request content.

    A declared complete arrival tape is needed even though it does not provide
    physical state at any sample. Feature scoring is frozen and deterministic.
    The request counts and declared CPU work identify short concentrated
    bursts; background pressure not represented by exogenous arrivals remains
    a known limitation.
    """
    if not complete_tape:
        raise RuntimeError('Complete exogenous tape required; missing traffic cannot be treated as zero')
    if not 8 <= budget <= 300 or not 0 <= certainty_budget <= budget-4:
        raise ValueError('Invalid sampling budget')
    cpu=np.ones(10) if stage_cpu_by_service is None else np.asarray(stage_cpu_by_service,dtype=float)
    if cpu.ndim!=1 or not len(cpu) or not np.isfinite(cpu).all() or np.any(cpu <= 0):
        raise ValueError('Invalid service CPU cost vector')
    arrivals=list(arrivals)
    tape_hash=canonical_tape(arrivals)
    counts=np.zeros(300,dtype=int)
    work=np.zeros(300,dtype=float)
    t0=float(period)*7200
    for a in arrivals:
        t=float(a.time)
        if not (t0 <= t < t0+7200):
            raise ValueError('Full macro tape must contain only current-period arrivals')
        s=int(a.service)
        if not 0 <= s < len(cpu):raise ValueError('Request service outside physical catalog')
        i=int(floor((t-t0)/BLOCK))
        counts[i]+=1
        work[i]+=cpu[s]
    # Exogenous workload score: count dominates localized bursts, CPU work
    # breaks ties for data/compute-heavy service mixes. No reward feedback.
    mean_cpu=work.sum()/max(1,int(counts.sum()))
    severity=counts.astype(float)+work/max(mean_cpu,1e-12)
    # Pre-allocate at least one random block per predeclared stratum.
    # Total high-risk slots are the 4 most severe in absolute physical time.
    ranks=sorted(range(300),key=lambda i:(-severity[i],-counts[i],i))
    certainty=set(ranks[:certainty_budget])
    remaining=budget-len(certainty)
    # Minimum one in each stratum. Weighted by number of non-certainty blocks.
    avail=[sum(i not in certainty for i in range(lo,hi)) for lo,hi in STRATA]
    if any(n==0 for n in avail):
        # Entire first stratum is a valid certainty-only stratum.
        pass
    eligible=[i for i,x in enumerate(avail) if x>0]
    if remaining < len(eligible):
        raise ValueError('Insufficient random samples for strata coverage')
    alloc=[0]*4
    for i in eligible:alloc[i]=1
    left=remaining-len(eligible)
    # Integer deterministic allocation using largest fractional remainders.
    while left:
        room=[max(0,avail[i]-alloc[i]) for i in range(4)]
        if not any(room):raise ValueError('Requested more samples than available blocks')
        slot=max(range(4),key=lambda i:(room[i]/max(1,avail[i]),room[i],-i))
        alloc[slot]+=1;left-=1
    rng=np.random.default_rng(np.random.SeedSequence([int(seed),int(period),300,24,certainty_budget]))
    w={i:1.0 for i in certainty}
    for k,(lo,hi) in enumerate(STRATA):
        avail_indices=[i for i in range(lo,hi) if i not in certainty]
        count=alloc[k]
        if count:
            for ix in rng.choice(avail_indices,size=count,replace=False):
                w[int(ix)]=len(avail_indices)/count
    selected=tuple(sorted(w))
    return RiskSamplingPlan(period,selected,tuple(sorted(certainty)),
                            tuple(float(w[i]) for i in selected),tape_hash,budget)


def estimate_with_plan(outcomes,plan,*,arrivals=None):
    """Estimate one macro period; risk audit ONLY, not causal queue state."""
    if len(outcomes)!=300 or set(x.block for x in outcomes)!=set(range(300)):
        raise ValueError('Must supply 300 correctly identified 24-second blocks')
    if arrivals is not None and canonical_tape(arrivals)!=plan.tape_sha256:
        raise ValueError('Risk plan exogenous tape digest mismatch')
    observed=[(outcomes[i],w) for i,w in zip(plan.selected,plan.weights)]
    n=sum(b.n*w for b,w in observed)
    failed=sum(b.failures*w for b,w in observed)
    total=sum(b.delay_sum*w for b,w in observed)
    if not n:
        return dict(requests_estimate=0.,penalized_mean_seconds=None,
                    timeout_fraction=None,p99_penalized_seconds=None,
                    reliable=False,warning='Zero sampled requests; no training permission')
    samples=[(v,w) for b,w in observed for v in b.delays]
    mean=total/n; frac=failed/n
    # Conditional linearization diagnostic only. No distribution-free guarantees.
    def se(target,get):
        var=0.
        certainty=set(plan.certainty)
        for lo,hi in STRATA:
            eligible=[i for i in range(lo,hi) if i not in certainty]
            chosen=[i for i in plan.selected if lo<=i<hi and i not in certainty]
            H=len(eligible);m=len(chosen)
            if not H:continue
            if m<2:return None
            y=np.array([get(outcomes[i])-target*outcomes[i].n for i in chosen])
            var += H*H*(1-m/H)*np.var(y,ddof=1)/m
        return sqrt(max(0.,var))/n
    return dict(requests_estimate=float(n),timed_out_estimate=float(failed),
                penalized_mean_seconds=float(mean),timeout_fraction=float(frac),
                p99_penalized_seconds=weighted_quantile(samples,.99),
                mean_se=se(mean,lambda b:b.delay_sum),
                timeout_fraction_se=se(frac,lambda b:b.failures),
                certainty_count=len(plan.certainty),blocks_sampled=plan.budget,
                reliable=False,training_authorized=False,
                warning='STATISTICS ONLY; real physical sample-opening states absent')
