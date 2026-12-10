"""O(log active jobs) *continuously updated* sqrt-KKT processor sharing.

For each CPU/wired resource of capacity C and job remaining work W_i:
  f_i(t) = C sqrt(W_i(t))/sum_j sqrt(W_j(t)).
Let y_i = sqrt(W_i). Since dy_i/dt = -C/(2 sum_j y_j), all active jobs
share the same virtual decrease dx. Store y_i + x at admission, and a
min-heap of the virtual finish points. Updating one resource membership costs
O(log n); advancing between membership changes costs O(1).

This is an EXACT SOLVER for the continuously updated KKT differential law.
It is NOT mathematically identical to the historical Simulator.Resource,
which holds allocated job rates constant between membership events. The two
engines require separate physical-model IDs and independent validation.

Wireless uses egalitarian processor sharing, with y_i = work remaining and
virtual decrease dx/dt = C/n (exact under the original equal sharing rule).
"""
from __future__ import annotations
from collections import defaultdict
from collections.abc import Mapping
from dataclasses import dataclass
import heapq
import math
import time
from typing import Callable
import numpy as np


@dataclass
class _InternalJob:
    birth_finish: float
    callback: Callable
    credit_owner: object
    stage_id: int


class JobProxy:
    __slots__=('resource','id')
    def __init__(self,resource,id):
        self.resource=resource
        self.id=id
    @property
    def _item(self):
        return self.resource._entries[self.id]
    @property
    def remaining(self):
        r=self.resource
        return r._remaining(self._item.birth_finish)
    @property
    def rate(self):
        r=self.resource
        y=max(self._item.birth_finish-r.x,0.)
        if not r._entries:return 0.
        if r.kind=='wireless':return r.capacity/len(r._entries)
        return r.capacity*y/r.sum_y if r.sum_y>0 else 0.
    @property
    def callback(self):return self._item.callback
    @property
    def credit_owner(self):return self._item.credit_owner
    @property
    def stage_id(self):return self._item.stage_id
    @stage_id.setter
    def stage_id(self,value):self._item.stage_id=int(value)


class LazyJobView(Mapping):
    """Original Simulator-compatible read-only job mapping.

    Iteration performs one O(1) virtual-time settlement and then yields live
    properties; no materialization of all job work/rates on each event.
    """
    def __init__(self,resource):self.resource=resource
    def __len__(self):return len(self.resource._entries)
    def __iter__(self):return iter(self.resource._entries)
    def __getitem__(self,k):
        self.resource.settle()
        if k not in self.resource._entries:raise KeyError(k)
        return JobProxy(self.resource,k)
    def values(self):
        self.resource.settle()
        for k in self.resource._entries:yield JobProxy(self.resource,k)
    def items(self):
        self.resource.settle()
        for k in self.resource._entries:yield k,JobProxy(self.resource,k)


class VirtualKKTResource:
    """Native callback contract, new analytic resource service model."""
    physical_model='continuously_reallocated_sqrt_KKT_virtual_time_v1'
    def __init__(self,sim,capacity,kind):
        if not math.isfinite(capacity) or capacity<=0 or kind not in ('cpu','wired','wireless'):
            raise ValueError('Invalid virtual KKT resource')
        if getattr(sim,'resource_credit',False):
            raise ValueError('Per-job historical resource-credit law not yet implemented')
        self.sim=sim
        self.capacity=float(capacity)
        self.kind=kind
        self.last=float(sim.now)
        self.x=0.
        self.sum_y=0.
        self.total_work=0.
        self.submitted=0.
        self.served=0.
        self._entries={}
        self._heap=[]
        self.jobs=LazyJobView(self)
        self.generation=0
        self.peak_active=0
        self.count_integral=0.
        self.busy_seconds=0.
        self.count_seconds=defaultdict(float)
        self.max_capacity_error=0.
        self._scheduled_at=None

    def _remaining(self,birth):
        y=max(0.,birth-self.x)
        return y if self.kind=='wireless' else y*y

    def _next_virtual_distance(self):
        if not self._heap:return None
        return max(0.,self._heap[0][0]-self.x)

    def _time_to_completion(self):
        dy=self._next_virtual_distance()
        if dy is None:return None
        n=len(self._entries)
        if n==1:
            return self.total_work/self.capacity
        if self.kind=='wireless':return n*dy/self.capacity
        return max(0.,(2*self.sum_y*dy-n*dy*dy)/self.capacity)

    def _advance(self,dt):
        if dt<=0 or not self._entries:return
        n=len(self._entries)
        if self.kind=='wireless':
            dy=self.capacity*dt/n
        else:
            disc=self.sum_y*self.sum_y-n*self.capacity*dt
            if disc < -1e-8*max(1.,self.sum_y*self.sum_y):
                raise ArithmeticError('Virtual KKT missed an earlier completion')
            dy=self.capacity*dt/(self.sum_y+math.sqrt(max(0.,disc)))
        next_dy=self._next_virtual_distance()
        # Avoid catastrophic cancellation near a finish (discriminant ≈0).
        # The pending resource event was scheduled analytically at this time;
        # snap its virtual progress to the heap key instead of leaving a
        # 1e-8 sqrt-work remainder from floating-point subtraction.
        at_finish=(self._scheduled_at is not None and
                   abs(float(self.sim.now)-self._scheduled_at)<=1e-9 and
                   next_dy is not None)
        if at_finish:
            dy=next_dy
        if next_dy is not None and dy>next_dy+1e-7*max(1.,next_dy):
            raise ArithmeticError('KKT time step jumped over a completion')
        dy=min(dy,next_dy) if next_dy is not None else dy
        work=min(self.total_work,self.capacity*dt)
        self.x+=dy
        self.sum_y=max(0.,self.sum_y-n*dy)
        self.total_work=max(0.,self.total_work-work)
        self.served+=work

    def settle(self):
        dt=float(self.sim.now-self.last)
        if dt < -1e-8:raise ArithmeticError('Virtual physics ran backward')
        if dt<=0:return
        n=len(self._entries)
        self.count_integral+=n*dt
        if n:self.busy_seconds+=dt
        self.count_seconds[n]+=dt
        if n:self._advance(dt)
        self.last=float(self.sim.now)

    def outstanding(self):
        self.settle()
        return float(self.total_work)

    def allocate(self):
        """Schedule next *single* finish without scanning active jobs."""
        tick=time.perf_counter()
        self.generation+=1
        self._scheduled_at=None
        if self._entries:
            dt=self._time_to_completion()
            if dt is None or not math.isfinite(dt) or dt<0:
                raise ArithmeticError('KKT finish time is invalid')
            self._scheduled_at=self.sim.now+dt
            self.sim.push(self._scheduled_at,'resource',(self,self.generation))
        if hasattr(self.sim,'profile'):
            self.sim.profile['kkt_seconds']+=time.perf_counter()-tick

    def add(self,amount,callback,credit_owner=None,stage_id=-1):
        if not math.isfinite(amount) or amount<=0:raise ValueError('Work must be positive')
        self.settle()
        self.sim.job_counter+=1
        key=self.sim.job_counter
        y=amount if self.kind=='wireless' else math.sqrt(amount)
        finish=self.x+y
        self._entries[key]=_InternalJob(finish,callback,credit_owner,int(stage_id))
        heapq.heappush(self._heap,(finish,key))
        self.sum_y+=y
        self.total_work+=amount
        self.submitted+=amount
        self.peak_active=max(self.peak_active,len(self._entries))
        self.allocate()
        return key

    def complete(self,generation):
        if generation!=self.generation:
            if hasattr(self.sim,'stale_events'):self.sim.stale_events+=1
            return
        self.settle()
        done=[]
        # Equal virtual completion keys finish at identical physical time.
        threshold=self.x+1e-10
        while self._heap and self._heap[0][0]<=threshold:
            _,key=heapq.heappop(self._heap)
            item=self._entries.pop(key)
            done.append(item)
        if not done:
            raise ArithmeticError('Native event occurred without a virtual finish')
        self.sum_y=max(0.,self.sum_y)
        if not self._entries:
            # Rebase the virtual coordinate at an empty epoch. This prevents
            # loss of precision after long-running chains of completions and
            # avoids carrying a microscopic residual into a future arrival.
            if abs(self.total_work)>1e-7*max(1.,self.submitted):
                raise ArithmeticError('KKT drained queue has nonzero work')
            self.x=0.
            self.sum_y=0.
            self.total_work=0.
        self.allocate()
        # Release all simultaneous jobs before callback, matching native order.
        for item in done:
            item.callback()

    def snapshot_work(self):
        self.settle()
        return dict(active=len(self._entries),remaining=self.total_work,
                    submitted=self.submitted,served=self.served,
                    max_capacity_error=self.max_capacity_error)


def convert_empty_native_resources(sim):
    """Switch resource mechanics BEFORE first arrival; never hot-swap jobs.

    Keeps original callback/event machinery and service-chain routing unchanged.
    No claim of old piecewise-fixed KKT equivalence.
    """
    if getattr(sim,'active_requests',0) or getattr(sim,'heap',[]):
        raise ValueError('Virtual KKT must be installed before first physical event')
    if getattr(sim,'cpu_allocator','kkt')!='kkt':
        raise ValueError('Virtual KKT requires original sqrt-KKT CPU model')
    if any(len(r.jobs) for r in sim.resources):
        raise ValueError('Cannot convert nonempty native KKT queues')
    sim.cpu=[VirtualKKTResource(sim,r.capacity,'cpu') for r in sim.cpu]
    sim.wired=[VirtualKKTResource(sim,r.capacity,'wired') for r in sim.wired]
    sim.wireless=[VirtualKKTResource(sim,r.capacity,'wireless') for r in sim.wireless]
    return sim
