"""Callback-free, checksummed physical snapshots of the ACTUAL 28-stage event engine.

No closure/cloudpickle serialization. A snapshot contains live resource jobs and
scheduled events plus request-stage continuation contracts. World/demand RNG and
future arrivals are caller-owned; external_fingerprint pins those separately.
Snapshots are exact only when the same exogenous tape and scheduler are supplied.
"""
from __future__ import annotations
from collections import defaultdict
from dataclasses import asdict
from hashlib import sha256
import heapq
import json
from pathlib import Path
import numpy as np

from edge_d._engine.edge_rl.model import Arrival
from edge_d._engine.edge_rl.physics import Job, Request, STransition
from .cancellable import CancellablePeriodSimulator, EVENT_PRIORITY

VERSION='physical-28-stage-timeout-v1'


def _canonical(value):
    return json.dumps(value,ensure_ascii=False,sort_keys=True,separators=(',',':'),allow_nan=False)


def _digest(value):
    return sha256(_canonical(value).encode('utf-8')).hexdigest()


def _array(value):
    if value is None:return None
    array=np.asarray(value)
    return dict(dtype=str(array.dtype),shape=list(array.shape),values=array.tolist())


def _unarray(d):
    if d is None:return None
    arr=np.asarray(d['values'],dtype=d['dtype']).reshape(d['shape'])
    return arr


def _arrival(value):
    return [float(value.time),int(value.user),int(value.access),int(value.service)]


def _unarrival(value):
    return Arrival(float(value[0]),int(value[1]),int(value[2]),int(value[3]))


def _pending(p):
    if p is None:return None
    obs,mask,action,ready,stage=p
    return dict(obs=_array(obs),mask=_array(mask),action=int(action),ready=float(ready),stage=int(stage))


def _unpending(p):
    if p is None:return None
    return (_unarray(p['obs']),_unarray(p['mask']),int(p['action']),float(p['ready']),int(p['stage']))


def _transition(t):
    return dict(obs=_array(t.obs),mask=_array(t.mask),action=int(t.action),reward=float(t.reward),
                next_obs=_array(t.next_obs),next_mask=_array(t.next_mask),terminated=bool(t.terminated),
                truncated=bool(t.truncated),version=int(t.version),collection_step=int(t.collection_step),
                request_id=int(t.request_id),stage_index=int(t.stage_index),window_index=int(t.window_index))


def _untransition(d):
    return STransition(_unarray(d['obs']),_unarray(d['mask']),d['action'],d['reward'],
                       _unarray(d['next_obs']),_unarray(d['next_mask']),d['terminated'],d['truncated'],
                       d['version'],d['collection_step'],d['request_id'],d['stage_index'],d['window_index'])


def _world_id(env):
    c=env.c
    d=dict(nodes=np.asarray(env.w.nodes).tolist(),stages=np.asarray(env.w.stages).tolist(),
           links=c.links,services=c.services,cpu_allocator=getattr(c,'cpu_allocator','kkt'),
           s_competition_context=bool(getattr(c,'s_competition_context',False)),
           s_structured_context=bool(getattr(c,'s_structured_context',False)),
           s_reservation_context=bool(getattr(c,'s_reservation_context',False)),
           s_system_credit=bool(getattr(c,'s_system_credit',False)),
           s_resource_credit=bool(getattr(c,'s_resource_credit',False)),
           latency_ref_seconds=float(c.latency_ref_seconds),
           censor_penalty_seconds=float(c.censor_penalty_seconds))
    return _digest(d)


def _request(req):
    return dict(id=req.id,arrival=_arrival(req.arrival),index=req.index,source=req.source,
                ready=req.ready,destination=req.destination,pending=_pending(req.pending),
                finish=req.finish,trace=req.trace,stage_credit=req.stage_credit,
                first_ready=req.first_ready,lifecycle_status=req.lifecycle_status,
                deadline=req.deadline,timed_out_at=req.timed_out_at,
                discarded_work=req.discarded_work,
                current_handle=list(req.current_handle) if req.current_handle is not None else None)


def _resource_snapshot(res,idx,sim):
    return dict(capacity=res.capacity,kind=res.kind,last=res.last,generation=res.generation,
                submitted=res.submitted,served=res.served,discarded=sim.discarded_by_resource[idx],
                max_capacity_error=res.max_capacity_error,count_integral=res.count_integral,
                busy_seconds=res.busy_seconds,peak_active=res.peak_active,
                count_seconds=[[int(n),float(v)] for n,v in res.count_seconds.items()],
                jobs=[dict(job_id=jid,remaining=j.remaining,rate=j.rate,stage_id=j.stage_id,
                           credit_owner=None if j.credit_owner is None else j.credit_owner.id,
                           spec=sim.job_specs[jid]) for jid,j in res.jobs.items()])


def _event(record,sim):
    when,priority,serial,kind,payload=record
    if kind=='resource':
        res,generation=payload
        detail=[sim.resources.index(res),int(generation)]
    elif kind=='arrival':detail=_arrival(payload)
    elif kind=='deadline':detail=int(payload)
    else:raise ValueError(f'Unsupported physical event callback in portable snapshot: {kind}')
    return [when,priority,serial,kind,detail]


def snapshot(sim:CancellablePeriodSimulator, *, external_fingerprint:str):
    """Build an exact live-event snapshot (not a 2h fast approximation)."""
    if not external_fingerprint or not isinstance(external_fingerprint,str):
        raise ValueError('Pin exogenous tape/demand identity before snapshot')
    for r in sim.resources:r.settle()
    sim.verify()
    state=dict(version=VERSION,external_fingerprint=external_fingerprint,
               world_id=_world_id(sim.env),now=sim.now,start=sim.start,
               deployment=_array(sim.deployment),timeouts=list(sim.timeouts),
               serial=sim.serial,job_counter=sim.job_counter,events=sim.events,
               stale_events=sim.stale_events,decisions=sim.decisions,
               active_requests=sim.active_requests,active_integral=sim.active_integral,
               activity_last=sim.activity_last,peak_requests=sim.peak_requests,
               arrival_cpu_work=sim.arrival_cpu_work,physical_completions=sim.physical_completions,
               timed_out_requests=sim.timed_out_requests,
               version_s=sim.version,collection_step=sim.collection_step,
               window_index=sim.window_index,collect=sim.collect,
               trace_enabled=sim.trace_enabled,
               profile=dict(sim.profile),
               requests=[_request(r) for r in sim.requests],
               resources=[_resource_snapshot(r,i,sim) for i,r in enumerate(sim.resources)],
               event_heap=[_event(r,sim) for r in sorted(sim.heap)],
               background=[dict(id=k,**{name: (list(value) if name=='handle' and value is not None else value)
                                        for name,value in v.items()}) for k,v in sim.background.items()],
               transitions=[_transition(t) for t in sim.transitions],
               local_transitions=[_transition(t) for t in sim.local_transitions],
               dispatch_tags=[[list(key),list(value)] for key,value in sim.dispatch_tags.items()] if sim.dispatch_tags is not None else None,
               cpu_requests=sorted(sim.cpu_requests) if sim.cpu_requests is not None else None,
               inflight_cpu=_array(getattr(sim,'inflight_cpu',None)),
               inflight_forced=_array(getattr(sim,'inflight_forced',None)),
               stage_inflight=_array(getattr(sim,'stage_inflight',None)))
    # P4 keeps only current/recent physical requests in RAM.  Sparse global
    # IDs and tombstone archival flags are explicit opt-in snapshot metadata;
    # legacy P0 checkpoints retain their unchanged schema and semantics.
    from .p4_streaming import RequestIndex
    if isinstance(sim.requests, RequestIndex):
        state['p4_sparse_ledger'] = dict(next_id=len(sim.requests),
                                         archived_count=sim.requests.archived_count)
        for rec, req in zip(state['requests'], sim.requests):
            rec['p4_archived'] = bool(getattr(req,'_p4_archived',False))
    return dict(payload=state,sha256=_digest(state))


def _bind_callback(sim,rec,owner,callback):
    if rec['owner']=='request':
        req=sim.requests[int(rec['id'])]
        kind=callback['call']
        if kind=='ready':return lambda req=req:sim.ready(req)
        if kind=='finish_stage':return lambda req=req:sim.finish_stage(req)
        if kind=='transmit':
            route=tuple(int(x) for x in callback['route'])
            hop=int(callback['hop'])
            return lambda req=req,route=route,hop=hop:sim.transmit(req,route,hop)
    elif rec['owner']=='background' and callback['call']=='background_complete':
        bgid=rec['id']
        return lambda bgid=bgid:sim._complete_background(bgid)
    raise ValueError('Unknown callback schema in request job')


def restore(checkpoint,env,scheduler,*,external_fingerprint):
    """Restore an event-exact simulator under the same environment and tape.

    No new arrivals are generated here. The supplied scheduler must be the
    same frozen policy/version used to generate the checkpoint.
    """
    if not isinstance(checkpoint,dict) or 'payload' not in checkpoint:
        raise ValueError('Not a physical checkpoint')
    s=checkpoint['payload']
    if _digest(s)!=checkpoint.get('sha256'):
        raise ValueError('Physical checkpoint checksum mismatch')
    if s['version']!=VERSION:
        raise ValueError('Unsupported physical snapshot schema')
    if s['external_fingerprint']!=external_fingerprint:
        raise ValueError('Exogenous request tape/demand identity mismatch')
    if s['world_id']!=_world_id(env):
        raise ValueError('Network/resource physics differs from snapshot')
    if hasattr(env.w,'t'):env.w.t=s['now']
    compact=s.get('p4_sparse_ledger')
    if compact is not None:
        from .p4_streaming import StreamingFastPeriodSimulator
        klass=StreamingFastPeriodSimulator
    else:
        klass=CancellablePeriodSimulator
    sim=klass(env,_unarray(s['deployment']),scheduler,
              s['collection_step'],s['version_s'],s['collect'],
              request_timeout_seconds=s['timeouts'],
              track_dispatch=s['dispatch_tags'] is not None,
              observe_placement=s['cpu_requests'] is not None)
    sim.now=s['now'];sim.start=s['start']
    for key in ('serial','job_counter','events','stale_events','decisions','active_requests',
                'active_integral','activity_last','peak_requests','arrival_cpu_work',
                'physical_completions','timed_out_requests','window_index','trace_enabled'):
        setattr(sim,key,s[key])
    sim.profile=s['profile']
    if compact is None:
        sim.requests=[]
    else:
        from .p4_streaming import RequestIndex
        sim.requests=RequestIndex(next_id=int(compact['next_id']),
                                  archived_count=int(compact['archived_count']))
    for rec in s['requests']:
        req=Request(rec['id'],_unarrival(rec['arrival']),rec['index'],rec['source'],
                    rec['ready'],rec['destination'],_unpending(rec['pending']),
                    rec['finish'],rec['trace'],rec['stage_credit'],rec['first_ready'])
        req.lifecycle_status=rec['lifecycle_status'];req.deadline=rec['deadline']
        req.timed_out_at=rec['timed_out_at'];req.discarded_work=rec['discarded_work']
        req.current_handle=tuple(rec['current_handle']) if rec['current_handle'] is not None else None
        if compact is None:
            if req.id!=len(sim.requests):raise ValueError('Non-contiguous foreground request IDs')
            sim.requests.append(req)
        else:
            req._p4_archived=bool(rec.get('p4_archived',False))
            sim.requests.restore_record(req)
    sim.background={rec['id']:{k:v for k,v in rec.items() if k!='id'} for rec in s['background']}
    for state in sim.background.values():
        if state['handle'] is not None:state['handle']=tuple(state['handle'])
    sim.job_specs={}
    for res_id,(res,rec) in enumerate(zip(sim.resources,s['resources'],strict=True)):
        if res.kind!=rec['kind'] or res.capacity!=rec['capacity']:
            raise ValueError('Resource identity/capacity mismatch')
        for key in ('last','generation','submitted','served','max_capacity_error',
                    'count_integral','busy_seconds','peak_active'):
            setattr(res,key,rec[key])
        res.count_seconds=defaultdict(float,{int(k):float(v) for k,v in rec['count_seconds']})
        sim.discarded_by_resource[res_id]=float(rec['discarded'])
        res.jobs={}
        for job in rec['jobs']:
            jid=int(job['job_id']);spec=job['spec']
            if jid in sim.job_specs:raise ValueError('Duplicate resource job ID')
            if job['credit_owner'] is not None:
                owner=sim.requests[int(job['credit_owner'])]
            else:owner=None
            callback=_bind_callback(sim,spec,owner,spec['callback'])
            res.jobs[jid]=Job(job['remaining'],job['rate'],callback,owner,job['stage_id'])
            sim.job_specs[jid]=spec
    sim.heap=[]
    for when,priority,serial,kind,detail in s['event_heap']:
        if priority!=EVENT_PRIORITY[kind]:raise ValueError('Invalid event priority')
        if kind=='resource':payload=(sim.resources[detail[0]],detail[1])
        elif kind=='arrival':payload=_unarrival(detail)
        elif kind=='deadline':payload=int(detail)
        else:raise ValueError('Unsupported portable event kind')
        sim.heap.append((when,priority,serial,kind,payload))
    if any(event[0] < sim.now-1e-8 for event in sim.heap):
        raise ValueError('Scheduled event in the past')
    heapq.heapify(sim.heap)
    sim.transitions=[_untransition(x) for x in s['transitions']]
    sim.local_transitions=[_untransition(x) for x in s['local_transitions']]
    sim.dispatch_tags={tuple(k):tuple(v) for k,v in s['dispatch_tags']} if s['dispatch_tags'] is not None else None
    sim.cpu_requests=set(s['cpu_requests']) if s['cpu_requests'] is not None else None
    for attr in ('inflight_cpu','inflight_forced','stage_inflight'):
        if s[attr] is not None:setattr(sim,attr,_unarray(s[attr]))
    sim.verify()
    return sim


def serialize(checkpoint):
    return _canonical(checkpoint)+'\n'


def save_checkpoint(checkpoint,path):
    p=Path(path);p.parent.mkdir(parents=True,exist_ok=True)
    p.write_text(serialize(checkpoint),encoding='utf-8')


def load_checkpoint(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))
