"""P4: bounded-retention request ledger for the REAL 28-stage simulator.

Never renumber a request: a global ID continues to increase after its Python
object is archived.  The original P0 engine, KKT and event contracts remain
unchanged.  Only opt-in P4 uses this container.
"""
from __future__ import annotations
from collections import OrderedDict
import math
import time

from .p3_exact_fast import FastExactPeriodSimulator, EmptyFastResource


class SingleJobFastResource(EmptyFastResource):
    """Same one-job rates as original allocation without allocating NumPy arrays.

    Multiple competing jobs use the untouched original KKT/finish_pf code.
    The job member set and completion timestamps are unchanged.
    """
    def allocate(self):
        if len(self.jobs) != 1:
            return super().allocate()
        start=time.perf_counter()
        self.generation += 1
        job=next(iter(self.jobs.values()))
        job.rate=float(self.capacity)
        self.max_capacity_error=max(self.max_capacity_error, 0.)
        delay=job.remaining/job.rate
        self.sim.push(self.sim.now+max(delay,1e-10), 'resource', (self,self.generation))
        self.sim.profile['kkt_seconds']+=time.perf_counter()-start


class RequestIndex:
    """Logical global ID space with physically retained active/recent requests.

    ``len(index)`` is the number of all requests EVER admitted: required by
    the source Simulator.arrive() and P1's request_cursor, not RAM occupancy.
    Iteration yields retained records only.  A missing archived ID is an error,
    except that the parent P0 timer is not allowed to use a retired deadline.
    """
    def __init__(self, next_id=0, archived_count=0):
        self.next_id = int(next_id)
        self.archived_count = int(archived_count)
        self.live = OrderedDict()
        self.high_water = 0

    def __len__(self):
        return self.next_id

    def __iter__(self):
        return iter(self.live.values())

    @property
    def retained_count(self):
        return len(self.live)

    def __getitem__(self, index):
        if isinstance(index, slice):
            start, stop, step = index.indices(self.next_id)
            if step != 1:
                raise ValueError('Nonsequential request slices unsupported')
            return [self[i] for i in range(start, stop)]
        pos = int(index)
        if pos < 0:
            pos += self.next_id
        try:
            return self.live[pos]
        except KeyError as exc:
            raise IndexError(f'Unknown or archived request ID {pos}') from exc

    def append(self, request):
        if request.id != self.next_id:
            raise AssertionError('Append cannot reuse or reorder global request identities')
        self.live[request.id] = request
        self.next_id += 1
        self.high_water = max(self.high_water, len(self.live))

    def restore_record(self, request):
        if request.id in self.live or request.id >= self.next_id:
            raise ValueError('Invalid sparse request checkpoint record')
        self.live[request.id] = request
        self.high_water = max(self.high_water, len(self.live))

    def retire(self, request_id, now):
        req=self[request_id]
        if req.lifecycle_status=='ACTIVE':
            raise RuntimeError('Cannot retire an active request')
        if not getattr(req, '_p4_archived', False):
            raise RuntimeError('Cannot retire before durable archival')
        # A COMPLETED request still has a future timeout heap event.  Do not
        # retire it until that event has actually been processed.
        if req.deadline > now + 1e-9:
            return False
        del self.live[request_id]
        self.archived_count += 1
        return True

    def validate(self):
        if self.next_id < self.archived_count or self.archived_count+len(self.live)!=self.next_id:
            raise AssertionError('Sparse request ledger lost an identity')
        if any(k != v.id for k,v in self.live.items()):
            raise AssertionError('Sparse request table key/identity mismatch')


class StreamingFastPeriodSimulator(FastExactPeriodSimulator):
    """Opt-in P4 executor: P3 exact physics + streaming request table.

    A callback can commit settled request facts every fixed amount of physical
    time; it is not called mid-resource-event.  No approximate queue updates.
    """
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        if self.collect or self.trace_enabled:
            raise ValueError('P4 bounded frozen executor does not run replay/trace collection')
        self.requests = RequestIndex()
        for resource in self.resources:
            resource.__class__ = SingleJobFastResource
        self.on_stream_boundary = None
        self.stream_chunk_seconds = 24.0
        self._stream_inside = False
        self._stream_suppressed = False

    def cancel_request(self, request_id):
        # No request may be retired while its deadline event is still active.
        return super().cancel_request(request_id)

    def run_until(self, end):
        if self.on_stream_boundary is None or self._stream_suppressed or self._stream_inside:
            return super().run_until(end)
        if not math.isfinite(float(end)) or self.stream_chunk_seconds <= 0:
            raise ValueError('Invalid physical streaming limit')
        self._stream_inside = True
        try:
            # Absolute chunks avoid changing KKT/event timing. run_until() does
            # not insert any event and simply moves the simulator's clock.
            while self.now + self.stream_chunk_seconds < end - 1e-9:
                nxt = self.now + self.stream_chunk_seconds
                super().run_until(nxt)
                self.on_stream_boundary(self)
            super().run_until(end)
            self.on_stream_boundary(self)
        finally:
            self._stream_inside = False

    def verify(self):
        """P0 conservation with globally counted, sparsely retained requests."""
        self.requests.validate()
        if len(self.requests) != self.physical_completions+self.timed_out_requests+self.active_requests:
            raise AssertionError('Cumulative request terminal/active accounting mismatch')
        active=[r for r in self.requests if r.lifecycle_status=='ACTIVE']
        if len(active)!=self.active_requests:
            raise AssertionError('Active sparse request count mismatch')
        handles=set()
        for r in active:
            if r.current_handle is None:
                raise AssertionError('Active request missing physical work')
            res,jid=self._resource(r.current_handle)
            if jid not in res.jobs:
                raise AssertionError('Active request has no physical job')
            handles.add(jid)
        if len(handles)!=len(active):
            raise AssertionError('Duplicate request resource handle')
        for res in self.resources:
            res.settle()
        all_jobs={jid for res in self.resources for jid in res.jobs}
        if all_jobs!=set(self.job_specs):
            raise AssertionError('Untracked resource job in sparse executor')
        if len(all_jobs)!=len(handles)+sum(b['status']=='ACTIVE' for b in self.background.values()):
            raise AssertionError('Background/foreground resource identity mismatch')
        error=max(abs(res.submitted-res.served-self.discarded_by_resource[i]
                      -sum(job.remaining for job in res.jobs.values()))
                  for i,res in enumerate(self.resources))
        cap=max(res.max_capacity_error for res in self.resources)
        if error>1e-6 or cap>1e-8:
            raise AssertionError(f'Physical conservation/capacity failed: {error}, {cap}')
        return error,cap
