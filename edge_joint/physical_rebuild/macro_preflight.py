"""Exogenous-only burst preflight over a complete 7200-second arrival tape.

This screens work in time bins that the six short physical probes may miss.
It never changes a legal placement, modifies the physical workload, alters an
S action, or supplies future request outcomes to D/T policy observations.
Signals are diagnostics, NOT a proof that all other trajectories are safe.
"""
from __future__ import annotations

from math import sqrt
import numpy as np

BIN_SECONDS=40.
MACRO_SECONDS=7200.
GLOBAL_RATIO=2.0
REGION_SERVICE_RATIO=3.0
GLOBAL_SIGMAS=6.0
REGION_SERVICE_SIGMAS=6.0
MIN_CELL_COUNT=40
NECESSARY_RESOURCE_PRESSURE=0.90


def _as_positive_float(x,label):
    value=float(x)
    if not np.isfinite(value) or value<=0:
        raise ValueError(label+" must be strictly positive and finite")
    return value


def inspect_full_tape(env, layout, tape, *, period, score_windows,
                      scheduler_mode='frozen_stateless', bin_seconds=BIN_SECONDS):
    """Policy-blind scan; no counterfactual outcomes and no RL label leakage.

    No sampled event is simulated. Input must be complete and sorted by time.
    First evaluate *exogenous offered work*, then necessary CPU capacity
    constraints against the executed full legal placement.

    This preflight can detect a burst located entirely between sampled windows.
    It cannot guarantee a low-traffic case is safe for an arbitrary S policy.
    """
    width=_as_positive_float(bin_seconds,'bin_seconds')
    if abs(MACRO_SECONDS/width-round(MACRO_SECONDS/width))>1e-9:
        raise ValueError('Physical bin width must divide 7200 exactly')
    start=MACRO_SECONDS*int(period)
    end=start+MACRO_SECONDS
    c=env.c
    n=len(c.nodes)
    k=len(c.stages)
    services=len(c.services)
    mat=np.asarray(layout,dtype=bool)
    if mat.shape!=(k,n) or not mat.any(axis=1).all():
        raise ValueError('Invalid 28x32 placement shape or stage coverage')
    if np.any(mat.T@env.spec>env.capacity+1e-8):
        raise ValueError('Placement violates storage capacity')
    nbin=int(round(MACRO_SECONDS/width))
    counts=np.zeros(nbin,dtype=np.int64)
    cpu_work=np.zeros(nbin,dtype=float)
    region_service=np.zeros((nbin,c.regions,services),dtype=np.int64)
    service_count=np.zeros((nbin,services),dtype=np.int64)
    last=-float('inf')
    by_service=np.array([sum(float(c.stages[stage][0]) for stage in chain)
                         for chain in c.services])
    for request in tape:
        t=float(request.time)
        if not (start<=t<end) or t<last:
            raise ValueError('Full sorted arrival tape required within the exact GS interval')
        last=t
        a=int(request.access)
        s=int(request.service)
        if not (0<=a<n and 0<=s<services):
            raise ValueError('Invalid access node or service in arrival tape')
        b=min(nbin-1,int((t-start)/width))
        counts[b]+=1
        cpu_work[b]+=by_service[s]
        region_service[b,int(env.w.regions[a]),s]+=1
        service_count[b,s]+=1

    sample_covered=np.zeros(nbin,dtype=bool)
    for win in score_windows:
        lo=float(win['start']);hi=float(win['end'])
        if not (start<=lo<hi<=end):
            raise ValueError('Scored window lies outside registered macro')
        b0=int((lo-start)//width)
        b1=min(nbin-1,int((hi-start-1e-9)//width))
        sample_covered[max(0,b0):b1+1]=True
    # Sampling windows may straddle fixed 40s bin boundaries. This conservatively
    # treats both bins as covered; complete external requests still count.
    unseen=~sample_covered

    flags=[]
    def mark(reason,bin_,value,reference,*,region=None,service=None):
        flags.append(dict(reason=reason,time_start_seconds=start+int(bin_)*width,
            bin=int(bin_),value=float(value),reference=float(reference),
            missed_by_registered_windows=bool(unseen[bin_]),
            region=None if region is None else int(region),
            service=None if service is None else int(service)))

    mean_count=float(counts.mean())
    mean_work=float(cpu_work.mean())
    if len(tape):
        for b in range(nbin):
            if counts[b] >= max(GLOBAL_RATIO*mean_count,
                                mean_count+GLOBAL_SIGMAS*sqrt(mean_count+1.)):
                mark('GLOBAL_UNEXPECTED_ARRIVAL_BURST',b,counts[b],mean_count)
            if cpu_work[b] >= max(GLOBAL_RATIO*mean_work,
                                  mean_work+GLOBAL_SIGMAS*sqrt(
                                      max(1.,mean_work)*max(1.,by_service.mean()))):
                mark('GLOBAL_OFFERED_CPU_WORK_BURST',b,cpu_work[b],mean_work)

    # Region×service spikes can occur even when global rate is constant.
    cellmeans=region_service.mean(axis=0)
    for b in range(nbin):
        for reg in range(c.regions):
            for s in range(services):
                val=int(region_service[b,reg,s])
                mu=float(cellmeans[reg,s])
                if val >= max(MIN_CELL_COUNT, REGION_SERVICE_RATIO*mu,
                              mu+REGION_SERVICE_SIGMAS*sqrt(mu+1.)):
                    mark('REGION_SERVICE_DEMAND_BURST',b,val,mu,
                         region=reg,service=s)

    # Lower bound on CPU feasibility. A stage can only execute on resident
    # nodes; for each window, offered work exceeding their TOTAL capability
    # is necessarily unsustainable (the real S may be worse).
    capacities=np.asarray(c.nodes,dtype=float)[:,0]
    stage_work=np.asarray(c.stages,dtype=float)[:,0]
    stage_load=np.zeros((nbin,k))
    for s,chain in enumerate(c.services):
        stage_load[:,chain] = service_count[:,s,None]*stage_work[chain][None,:]
    replica_cpu=mat@capacities
    if np.any(replica_cpu<=0):
        raise AssertionError('Invalid deployment with no CPU capacity')
    offered=stage_load/(width*replica_cpu[None,:])
    worst=np.max(offered,axis=1)
    for b in np.flatnonzero(worst>=NECESSARY_RESOURCE_PRESSURE):
        mark('STAGE_NECESSARY_CPU_PRESSURE',b,float(worst[b]),
             NECESSARY_RESOURCE_PRESSURE,
             service=int(c.services.index([k for k in c.services if
                      c.stages.index(c.stages[np.argmax(offered[b])]) in k])
                      ) if False else None)
    # The conservative lower bound of unavoidable colocated single-copy
    # stages. This is NOT a hard action mask or feasibility rejection.
    forced=np.zeros((nbin,n))
    for stage in range(k):
        resident=np.flatnonzero(mat[stage])
        if len(resident)==1:
            forced[:,resident[0]]+=stage_load[:,stage]
    forced_ratio=forced/(width*capacities[None,:])
    for b in np.flatnonzero(np.max(forced_ratio,axis=1)>=NECESSARY_RESOURCE_PRESSURE):
        mark('MANDATORY_SINGLE_COPY_NODE_CPU_PRESSURE',b,
             float(np.max(forced_ratio[b])),NECESSARY_RESOURCE_PRESSURE)
    mode_ok=scheduler_mode=='frozen_stateless'
    if not mode_ok:
        flags.append(dict(reason='UNVERIFIED_STATEFUL_OR_LEARNED_S_POLICY',
            time_start_seconds=start,bin=None,value=None,reference=None,
            missed_by_registered_windows=None,region=None,service=None))
    top=sorted(flags,key=lambda z:(z['bin'] is None,
        -float(z['value'] or 0),z['reason']))[:32]
    reason_counts={}
    for f in flags:reason_counts[f['reason']]=reason_counts.get(f['reason'],0)+1
    return dict(schema='FULL_TAPE_EXOGENOUS_PREFLIGHT_V1',
        physical_period=int(period),score_sampling_window_count=len(score_windows),
        complete_input_request_count=len(tape),
        analyzed_bin_count=nbin,bin_seconds=width,
        bins_not_covered_by_scores=int(unseen.sum()),
        flagged_bin_count=len({f['bin'] for f in flags if f['bin'] is not None}),
        flags_in_unscored_bins=sum(f['missed_by_registered_windows'] is True for f in flags),
        requires_full_physics=bool(flags),
        reasons=reason_counts,examples=top,
        global_mean_request_count_per_bin=mean_count,
        global_max_request_count_per_bin=int(counts.max()),
        estimated_offered_work_per_sec=float(cpu_work.sum()/MACRO_SECONDS),
        scheduler_mode=scheduler_mode,
        uses_only_exogenous_current_period_demand_and_declared_placement=True,
        policy_is_not_allowed_to_observe_future_request_realizations=True,
        no_guarantee_when_not_flagged=True)
