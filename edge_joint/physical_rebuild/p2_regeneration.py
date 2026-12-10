"""P2 exact live-queue reconstruction after a certified idle gap.

Supports a frozen identity-insensitive S with zero background/migration work
and no mid-period D/T layout changes. It rebuilds the LIVE foreground workload
and resource rates at the macro boundary, NOT cumulative request history,
Reward, original request IDs, background, or a P1 checkpoint.

A gap >= maximum request TTL between two consecutive arrivals guarantees the
system is empty before the latter arrival, regardless of older congestion,
provided all prior jobs are cancellable realtime requests.
"""
from __future__ import annotations
from dataclasses import dataclass
import math
import numpy as np


@dataclass(frozen=True)
class RegenerationCertificate:
    from_seconds:float
    boundary_seconds:float
    skipped_arrival_count:int
    suffix_arrival_count:int
    maximum_ttl_seconds:float
    complete_traffic_sha256:str
    proof:str
    complete_reward_available:bool=False
    drop_in_p1_snapshot_compatible:bool=False


def choose_regeneration(arrivals,*,start,end,max_ttl,complete_arrival_tape,
                        background_present=False,migration_present=False,
                        initial_realtime_state_empty=False):
    if not complete_arrival_tape:raise RuntimeError('Regeneration requires a complete exogenous tape')
    if background_present or migration_present:
        raise RuntimeError('Regeneration invalid while long-lived resource work exists')
    if not all(math.isfinite(x) for x in (start,end,max_ttl)) or not 0<max_ttl<end-start:
        raise ValueError('Invalid physical horizon or maximum deadline')
    seq=sorted(arrivals,key=lambda a:(a.time,a.user,a.access,a.service))
    times=[float(a.time) for a in seq]
    if any(not start<=t<end for t in times):
        raise ValueError('Incomplete/mis-scoped arrivals outside declared interval')
    # A quiet END is known to be empty even with unknown starting foreground.
    if not times or end-times[-1]>=max_ttl:
        regen=end
    else:
        regen=None
        for before,after in zip(times[:-1],times[1:]):
            if after-before>=max_ttl:
                regen=after  # all earlier work expired before this arrival
        if regen is None and initial_realtime_state_empty and times[0]-start>=max_ttl:
            regen=times[0]
        if regen is None:
            raise RuntimeError('No certified idle gap: a full queue state is required')
    skip=sum(t<regen for t in times)
    from .macro_reference import arrival_tape_digest
    return RegenerationCertificate(float(regen),float(end),skip,len(times)-skip,
          float(max_ttl),arrival_tape_digest(seq),
          'No arrivals for >= max TTL, and all prior foreground expires; no background/migration.',
          False,False)


def rebuild_live_queue(env,layout,scheduler,arrivals,certificate,*,service_timeouts,
                       deterministic_request_id_independent_scheduler):
    """Rebuild active resources only, not the original full macro ledger.

    Synthetic locally indexed request IDs may change RNG behavior. We strictly
    reject any scheduler not explicitly declared ID-independent and frozen.
    The caller must verify that the demand/world state for this time interval
    matches the reference model; the helper does not guess demand innovations.
    """
    if not deterministic_request_id_independent_scheduler:
        raise RuntimeError('Regeneration needs an ID-insensitive frozen S')
    if not certificate or certificate.drop_in_p1_snapshot_compatible:
        raise ValueError('Expected a workload-only regeneration certificate')
    from .cancellable import CancellablePeriodSimulator, _validate_deadlines
    from .macro_reference import arrival_tape_digest
    from .p2_exact_cache import _frozen_scheduler_fingerprint
    _frozen_scheduler_fingerprint(scheduler)  # cache/rebuild accepts no hidden mutable S
    timeouts=_validate_deadlines(service_timeouts,len(env.c.services))
    if max(timeouts)>certificate.maximum_ttl_seconds+1e-8:
        raise RuntimeError('Actual service TTL exceeds certified regeneration horizon')
    if arrival_tape_digest(sorted(arrivals,key=lambda a:(a.time,a.user,a.access,a.service)))!=certificate.complete_traffic_sha256:
        raise RuntimeError('Regeneration traffic tape identity differs')
    end=certificate.boundary_seconds;start=certificate.from_seconds
    if hasattr(env.w,'t'):env.w.t=start
    sim=CancellablePeriodSimulator(env,layout,scheduler,1,0,False,
                                    request_timeout_seconds=service_timeouts)
    filtered=[a for a in arrivals if start<=a.time<end]
    if len(filtered)!=certificate.suffix_arrival_count:
        raise RuntimeError('Suffix traffic does not match regeneration certificate')
    sim.add_arrivals(filtered)
    sim.run_until(end)
    sim.verify()
    return sim


def live_work_signature(sim):
    """Match only active work and allocation; intentionally drop local IDs/counters."""
    entries=[]
    for q in sim.requests:
        if q.lifecycle_status!='ACTIVE':continue
        kind,node,jid=q.current_handle
        res,j=sim._resource(q.current_handle)
        job=res.jobs[j]
        entries.append((float(q.arrival.time),int(q.arrival.user),int(q.arrival.access),
                        int(q.arrival.service),int(q.index),kind,int(node),
                        float(res.outstanding()),float(job.remaining-job.rate*(sim.now-res.last)),
                        float(job.rate)))
    return sorted(entries)
