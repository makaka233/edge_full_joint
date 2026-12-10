"""P4 guarded successor acceleration: exact regeneration proof or FAIL CLOSED.

Finite request timeouts alone do not imply that the entire prior history can be
replayed from an empty queue.  They DO imply a genuinely empty queue after a
verified arrival-free interval of at least max(timeout), if there are no
background/migration jobs. This module uses that limited *causal* reset.

The result only certifies active foreground work state; it does NOT compute
request rewards for the skipped prefix and MUST NOT be used as a training step.
"""
from __future__ import annotations
from dataclasses import dataclass
from math import isfinite
from copy import deepcopy
import numpy as np

from .p4_streaming import StreamingFastPeriodSimulator,RequestIndex


class NotCertified(RuntimeError):
    pass


@dataclass(frozen=True)
class CausalCertificate:
    code: str
    cut_seconds: float
    macro_start: float
    macro_end: float
    timeout_upper_bound: float
    skipped_arrivals: int
    replayed_arrivals: int
    preceding_idle_gap_seconds: float
    synthetic_historical_counters: bool = True
    reward_available: bool = False


def guarded_last_clear_gap(arrivals,*,start,end,max_timeout):
    """Find the latest physically guaranteed empty time based on arrival gaps.

    A prior carry-over foreground request has at most max_timeout remaining
    lifetime.  The first valid cut must lie after start+max_timeout.
    """
    if not all(isfinite(float(x)) for x in (start,end,max_timeout)) or not (0<max_timeout<end-start):
        raise ValueError('Invalid macro clock or timeout')
    ordered=sorted(arrivals,key=lambda a:(a.time,a.user,a.access,a.service))
    if any(not start<=a.time<end for a in ordered):
        raise ValueError('Arrival outside certified macro interval')
    points=[start]+[float(a.time) for a in ordered]+[end]
    candidates=[]
    # If [points[i],points[i+1]] contains no arrivals and has duration
    # >= timeout, all requests from before points[i] have terminated.
    for i in range(len(points)-1):
        lo,hi=points[i:i+2]
        cut=lo+max_timeout
        if hi-lo>=max_timeout and cut>=start+max_timeout-1e-9 and cut<=end+1e-9:
            prefix_count=i if i else 0
            candidates.append((cut,prefix_count,hi-lo))
    if not candidates:
        raise NotCertified('No certified arrival-free regenerative interval; exact full simulation required')
    return max(candidates,key=lambda x:(x[0],x[1])),ordered


def certified_queue_suffix(env,deployment,scheduler,arrivals,*,start,end,
                           global_id_at_start,request_timeout_seconds,
                           background_absent_all_period=False,
                           deployment_static_all_period=False,
                           scheduler_stateless=False,
                           model_has_no_other_persistent_work=False):
    """Return an exact causal suffix active-job state under stated conditions.

    This is not a replacement for P1 scores: all skipped arrivals and their
    penalties are UNKNOWN to the returned simulator.  Returning this object as
    a full reward or checkpoint is a contract violation.
    """
    if not (background_absent_all_period and deployment_static_all_period
            and scheduler_stateless and model_has_no_other_persistent_work):
        raise NotCertified('Unproven background/migration/policy invariants: FULL required')
    services=len(env.c.services)
    if isinstance(request_timeout_seconds,(int,float)):
        timeouts=[float(request_timeout_seconds)]*services
    else:
        timeouts=list(map(float,request_timeout_seconds))
    if len(timeouts)!=services or min(timeouts)<=0:
        raise ValueError('Bad service-specific timeout contract')
    maximum=max(timeouts)
    (cut,prefix_count,gap),ordered=guarded_last_clear_gap(arrivals,start=start,end=end,max_timeout=maximum)
    # Do NOT mutate the caller's demand or real simulator; this is an isolated
    # physical execution of the post-regeneration suffix only.
    environment=deepcopy(env)
    environment.w.t=float(start)
    sim=StreamingFastPeriodSimulator(environment,deployment,scheduler,0,0,False,
                                      request_timeout_seconds=timeouts)
    sim.now=float(cut)
    sim.start=float(cut)
    sim.activity_last=float(cut)
    sim.cohort_last=float(cut)
    for resource in sim.resources:
        resource.last=float(cut)
    logical_prefix=int(global_id_at_start)+int(prefix_count)
    if logical_prefix<0:raise ValueError('Negative global request identity')
    sim.requests=RequestIndex(next_id=logical_prefix,archived_count=logical_prefix)
    # Synthetic summary counters satisfy bookkeeping but they are NOT an
    # accurate historical resource/event/score ledger.  Only active jobs are
    # certified by this object.
    sim.physical_completions=logical_prefix
    sim.add_arrivals(ordered[prefix_count:])
    sim.run_until(float(end))
    sim.verify()
    cert=CausalCertificate('CERTIFIED_FOREGROUND_QUEUE_ONLY',cut,float(start),float(end),
                           maximum,prefix_count,len(ordered)-prefix_count,gap)
    return sim,cert


def foreground_work_state(sim):
    """Compare policy-visible active request and residual work (NOT counters)."""
    out={}
    for r in sim.requests:
        if r.lifecycle_status!='ACTIVE':continue
        kind,index,jid=r.current_handle
        resource={'cpu':sim.cpu,'wired':sim.wired,'wireless':sim.wireless}[kind][index]
        job=resource.jobs[jid]
        # The resource may not have been settled to sim.now yet.
        outstanding=max(0.,float(job.remaining-job.rate*(sim.now-resource.last)))
        out[r.id]=(kind,index,int(r.index),int(r.source),int(r.destination),
                   float(r.deadline),float(outstanding),float(job.rate))
    return out


def assert_same_work_state(a,b,*,atol=1e-8):
    x,y=foreground_work_state(a),foreground_work_state(b)
    if x.keys()!=y.keys():raise AssertionError('Active identities differ')
    for rid in x:
        p,q=x[rid],y[rid]
        if p[:5]!=q[:5] or not np.allclose(p[5:],q[5:],rtol=0,atol=atol):
            raise AssertionError(f'Active work state differs at request {rid}: {p}, {q}')
    if not np.array_equal(a.deployment,b.deployment):
        raise AssertionError('Deployment matrix differs')
    return dict(active_requests=len(x),max_numerical_tolerance=atol)
