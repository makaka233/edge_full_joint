"""Deadline cancellation on the REAL edge_rl event engine (28x32; original KKT).

This opt-in subclass deliberately leaves the original Simulator and PeriodSimulator
untouched.  A deadline is relative to each *arrival*, never a sample window end.
Background work is a real Resource job, not a fictitious capacity reduction.
"""
from __future__ import annotations
from collections import Counter
from dataclasses import dataclass
import heapq
import math
import time
import numpy as np

from edge_d._engine.edge_rl.physics import STransition
from edge_joint.adaptive_physics import PeriodSimulator

EVENT_PRIORITY = {'resource': 0, 'callback': 0, 'deadline': 1, 'arrival': 2}


def _validate_deadlines(timeouts, service_count):
    if isinstance(timeouts, (float, int)):
        values = (float(timeouts),) * service_count
    elif isinstance(timeouts, (tuple, list)):
        values = tuple(float(x) for x in timeouts)
    else:
        raise ValueError('Provide one timeout (seconds) or one per service')
    if len(values) != service_count or any(not math.isfinite(x) or x <= 0 for x in values):
        raise ValueError('Each service requires a finite positive timeout (seconds)')
    return values


class CancellablePeriodSimulator(PeriodSimulator):
    """Production-resource extension with independent request deadlines.

    The source engine's normal event semantics are unchanged unless this class
    is explicitly selected as the simulator factory.  Application cancellation
    and long-running resource jobs are accounted separately.

    Prepared future arrivals are external inputs (a traffic tape). This class
    never manufactures new arrivals when running a snapshot forward.
    """
    def __init__(self, env, initial, scheduler, step, version, collect, *,
                 request_timeout_seconds, track_dispatch=False, observe_placement=False):
        self.timeouts = _validate_deadlines(request_timeout_seconds, len(env.c.services))
        self.discarded_by_resource = {}
        self.job_specs = {}  # job_id -> serializable callback contract
        self.background = {}
        self.timed_out_requests = 0
        self.last_timeout_score_count = 0
        super().__init__(env, initial, scheduler, step, version, collect,
                         track_dispatch=track_dispatch, observe_placement=observe_placement)
        self._counts_completion_in_base = hasattr(self,'physical_completions')
        if not self._counts_completion_in_base:
            self.physical_completions = 0
        if self.system_credit:
            # S-system-credit has a separate active-cohort trace and requires
            # its own cancellation integration; do not silently corrupt it.
            raise NotImplementedError('System-cohort S credit is not yet supported with deadlines')
        self.discarded_by_resource = {i: 0. for i in range(len(self.resources))}

    def push(self, when, kind, payload):
        if kind not in EVENT_PRIORITY:
            raise ValueError(f'Unsupported event kind: {kind}')
        if when < self.now - 1e-8:
            raise ValueError('Event in the past')
        self.serial += 1
        heapq.heappush(self.heap, (float(when), EVENT_PRIORITY[kind], self.serial, kind, payload))

    def _resource(self, handle):
        kind, index, jid = handle
        array = {'cpu': self.cpu, 'wired': self.wired, 'wireless': self.wireless}[kind]
        return array[index], jid

    def _resource_index(self, resource):
        if resource.kind == 'cpu':
            return self.cpu.index(resource)
        if resource.kind == 'wired':
            return self.wired.index(resource)
        if resource.kind == 'wireless':
            return self.wireless.index(resource)
        raise ValueError('Unknown physical resource')

    def _tag_job(self, request, kind, index, call):
        jid = self.job_counter
        resource = {'cpu': self.cpu, 'wired': self.wired, 'wireless': self.wireless}[kind][index]
        if jid not in resource.jobs:
            raise RuntimeError('Submitted request job missing')
        request.current_handle = (kind, index, jid)
        self.job_specs[jid] = dict(owner='request', id=request.id, callback=call)

    def _retire_previous(self, request):
        old = getattr(request, 'current_handle', None)
        if old is not None:
            self.job_specs.pop(old[2], None)
            request.current_handle = None

    def arrive(self, arrival):
        super().arrive(arrival)
        req = self.requests[-1]
        req.lifecycle_status = 'ACTIVE'
        req.deadline = float(arrival.time) + self.timeouts[arrival.service]
        req.timed_out_at = None
        req.discarded_work = 0.
        req.current_handle = None
        self._tag_job(req, 'wireless', arrival.access, dict(call='ready'))
        self.push(req.deadline, 'deadline', req.id)

    def ready(self, request, previous=None):
        if getattr(request, 'lifecycle_status', 'ACTIVE') != 'ACTIVE':
            return
        self._retire_previous(request)
        super().ready(request, previous)

    def transmit(self, request, route, hop):
        if getattr(request, 'lifecycle_status', 'ACTIVE') != 'ACTIVE':
            return
        self._retire_previous(request)
        super().transmit(request, route, hop)
        if hop == len(route):
            self._tag_job(request, 'cpu', request.destination, dict(call='finish_stage'))
        else:
            self._tag_job(request, 'wired', int(route[hop]),
                          dict(call='transmit', route=list(route), hop=int(hop + 1)))

    def finish_stage(self, request):
        if getattr(request, 'lifecycle_status', 'ACTIVE') != 'ACTIVE':
            return
        self._retire_previous(request)
        super().finish_stage(request)
        if request.finish is not None:
            if not self._counts_completion_in_base:
                self.physical_completions += 1
            request.lifecycle_status = 'COMPLETED'
            request.current_handle = None

    def cancel_request(self, request_id):
        """Cancel exactly one ACTIVE request; idempotent, no callback execution.

        A job's work already served is retained. Only its remaining work is
        discarded, then KKT is recomputed for the surviving jobs.
        """
        req = self.requests[int(request_id)]
        if getattr(req, 'lifecycle_status', 'ACTIVE') != 'ACTIVE':
            return False
        if getattr(req, 'current_handle', None) is None:
            raise AssertionError('Active request has no live physical resource job')
        res, jid = self._resource(req.current_handle)
        if jid not in res.jobs:
            raise AssertionError('Request resource handle refers to no job')
        res.settle()
        remaining = max(0., float(res.jobs.pop(jid).remaining))
        i = self.resources.index(res)
        self.discarded_by_resource[i] += remaining
        res.allocate()  # invalidates old generation / completion events
        self.job_specs.pop(jid, None)
        req.discarded_work += remaining
        current_kind = req.current_handle[0]
        req.current_handle = None
        if self.competition_context and req.pending is not None and current_kind == 'wired':
            stage = self.c.services[req.arrival.service][req.index]
            size = self.c.stages[stage][0]
            node = req.destination
            self.inflight_cpu[node] -= size
            if self.inflight_cpu[node] < -1e-7:
                raise AssertionError('Cancelled in-flight CPU reservation underflow')
            self.inflight_cpu[node] = max(self.inflight_cpu[node], 0.)
            if self.structured_context:
                self.stage_inflight[stage, node] -= size
                if self.stage_inflight[stage, node] < -1e-7:
                    raise AssertionError('Cancelled structured reservation underflow')
                self.stage_inflight[stage,node] = max(0., self.stage_inflight[stage,node])
            if self.reservation_context and self.single_stage[stage]:
                self.inflight_forced[node] -= size
                if self.inflight_forced[node] < -1e-7:
                    raise AssertionError('Cancelled forced reservation underflow')
                self.inflight_forced[node] = max(0., self.inflight_forced[node])
        if self.cpu_requests is not None and current_kind == 'cpu':
            self.cpu_requests.remove(req.id)
        self.settle_activity()
        self.active_requests -= 1
        req.lifecycle_status = 'TIMED_OUT'
        req.timed_out_at = float(self.now)
        self.timed_out_requests += 1
        if req.pending is not None:
            prior = req.pending
            self.record(req, prior, np.zeros_like(prior[0]), np.ones(self.c.n, bool), True)
            # Only the final pending stage receives the timeout penalty; it is
            # separate from the full-request penalized metric / macro Reward.
            target = self.local_transitions if self.system_credit else self.transitions
            if self.collect and target:
                target[-1].reward -= self.c.censor_penalty_seconds/self.c.latency_ref_seconds
            req.pending = None
        if self.trace_enabled:
            req.trace.append((req.index,'timeout',self.now,-1))
        return True

    def end_replay(self):
        """Reject synthetic episode termination while requests are still live.

        A macro boundary is NOT a true physical terminal. Save the state and
        continue in the next real-time segment; do not manufacture truncated
        S transitions that would later be duplicated on actual completion.
        """
        if any(r.lifecycle_status=='ACTIVE' for r in self.requests):
            raise RuntimeError('Cannot end S replay while physical requests remain active; '
                               'save a checkpoint and continue to completion/timeout')

    def structured_tokens(self, request):
        """Keep existing stage identity, without mislabelling background jobs.

        Stage-specific channels count foreground stages only. Background work
        remains visible through CPU queue totals already in S's base observation.
        """
        if not self.structured_context:
            return super().structured_tokens(request)
        assigned=self.stage_inflight.copy()
        for node,res in enumerate(self.cpu):
            for job in res.jobs.values():
                if job.stage_id >= 0:
                    assigned[job.stage_id,node] += max(
                        0.,job.remaining-job.rate*(self.now-res.last))
        future=np.zeros(self.c.k)
        for r in self.requests:
            if r.lifecycle_status != 'ACTIVE':
                continue
            chain=self.c.services[r.arrival.service]
            idx=r.index+1 if (r is request or r.pending is not None) else r.index
            for stage in chain[idx:]:
                future[stage] += self.w.stages[stage,0]
        cap=self.w.nodes[:,0]
        tokens=np.stack([
            self.deployment.T.astype(float),
            np.broadcast_to(np.log1p(self.stage_pressure)[None,:],(self.c.n,self.c.k)),
            np.log1p(assigned.T/cap[:,None]),
            np.broadcast_to(np.log1p(future/20.)[None,:],(self.c.n,self.c.k))],axis=-1)
        return tokens.astype(np.float32)

    def add_background(self, background_id, resource_kind, resource_index, work):
        """Submit a long-lived non-request job into the very same KKT resource."""
        if background_id in self.background:
            raise ValueError('Duplicate background identity')
        array={'cpu':self.cpu, 'wired':self.wired, 'wireless':self.wireless}[resource_kind]
        res=array[resource_index]
        if resource_kind not in ('cpu','wired'):
            raise ValueError('Background work only allowed on cpu or wired links')
        state=dict(status='ACTIVE',kind=resource_kind,index=resource_index,handle=None,
                   completed_at=None)
        self.background[background_id]=state
        res.add(work, lambda bid=background_id: self._complete_background(bid))
        jid=self.job_counter
        state['handle']=(resource_kind,resource_index,jid)
        self.job_specs[jid]=dict(owner='background',id=background_id,callback=dict(call='background_complete'))
        return jid

    def _complete_background(self, background_id):
        state=self.background[background_id]
        if state['status']!='ACTIVE':return
        self.job_specs.pop(state['handle'][2],None)
        state['handle']=None
        state['status']='COMPLETED'
        state['completed_at']=self.now

    def run_until(self, end):
        tick = time.perf_counter()
        if end < self.now - 1e-8:
            raise ValueError('Cannot run physical time backwards')
        while self.heap and self.heap[0][0] <= end:
            self.now, priority, _, kind, payload = heapq.heappop(self.heap)
            self.events += 1
            if priority != EVENT_PRIORITY[kind]:
                raise ValueError('Corrupted physical event ordering')
            if kind == 'arrival':
                self.arrive(payload)
            elif kind == 'resource':
                payload[0].complete(payload[1])
            elif kind == 'deadline':
                self.cancel_request(payload)
            elif kind == 'callback':
                payload()
            else:
                raise ValueError(kind)
        self.now = float(end)
        self.profile['physical_seconds'] += time.perf_counter()-tick

    def verify(self):
        self.validate_deployment()
        if len(self.requests) != self.physical_completions+self.timed_out_requests+self.active_requests:
            raise AssertionError('Requests are not partitioned into completed, cancelled and active')
        if len(self.requests) != sum(getattr(q,'lifecycle_status','ACTIVE') in ('COMPLETED','TIMED_OUT','ACTIVE') for q in self.requests):
            raise AssertionError('Request in unknown state')
        # Only active foreground requests occupy resources; background jobs have
        # their own IDs and are not counted as requests.
        active = [q for q in self.requests if getattr(q,'lifecycle_status','ACTIVE')=='ACTIVE']
        jobs=set()
        for q in active:
            if not getattr(q,'current_handle',None):
                raise AssertionError('Active request missing work handle')
            resource,jid=self._resource(q.current_handle)
            if jid not in resource.jobs:
                raise AssertionError('Active request missing resource job')
            jobs.add(jid)
        if len(jobs)!=len(active):
            raise AssertionError('Duplicate foreground job handle')
        for res in self.resources:
            res.settle()
        all_jobs={jid for res in self.resources for jid in res.jobs}
        if len(all_jobs)!=len(jobs)+sum(q['status']=='ACTIVE' for q in self.background.values()):
            raise AssertionError('Untracked resource jobs')
        if all_jobs!=set(self.job_specs):
            raise AssertionError('Incomplete or stale live job metadata')
        error=max(abs(res.submitted-res.served-self.discarded_by_resource[i]-sum(job.remaining for job in res.jobs.values()))
                  for i,res in enumerate(self.resources))
        cap=max(res.max_capacity_error for res in self.resources)
        if error>1e-6 or cap>1e-8:
            raise AssertionError(f'Physical conservation/capacity failure: {error}, {cap}')
        return error,cap


def timed_request_metrics(requests, failure_penalty=10.):
    """One result per ARRIVED request; not the old window-end+8s batch score."""
    vals=[];finished=[];failed=0
    for r in requests:
        status=getattr(r,'lifecycle_status',None)
        if status=='COMPLETED':
            delay=r.finish-r.arrival.time
            finished.append(delay);vals.append(delay)
        elif status=='TIMED_OUT':
            vals.append(r.deadline-r.arrival.time+failure_penalty)
            failed+=1
        else:
            raise ValueError('Cannot score an unterminal request before its deadline')
    return dict(requests=len(vals),completed=len(finished),timed_out=failed,
                e2e_penalized=float(np.mean(vals)) if vals else None,
                e2e_completed=float(np.mean(finished)) if finished else None,
                p99_penalized=float(np.quantile(vals,.99)) if vals else None,
                scores=vals)
