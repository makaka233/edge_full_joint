"""Original event engine in streaming evaluation mode: same physical callbacks.

Unlike the fluid model, this retains every *active* native Request and Job.
Completed requests and stale versioned KKT heap entries may be released without
altering future physical service. Active jobs CANNOT be compressed exactly.
Safety limits therefore fail closed instead of fabricating long-horizon reward.
"""
from __future__ import annotations

from dataclasses import dataclass
import heapq
import math
import time
from typing import Any
import numpy as np

from .protocol import ValidationError
from .native_checkpoint import NativeCheckpoint, layout_digest


class PhysicalBudgetExceeded(ValidationError):
    """The exact trajectory could not complete within configured resources."""


@dataclass(frozen=True)
class StreamStats:
    time: float
    total_arrivals: int
    completed: int
    active: int
    retained_requests: int
    pruned_requests: int
    heap_entries: int
    pruned_stale_events: int
    exact_native_state: bool = True


class ExactStreamingMixin:
    """Drop-in mixin before PeriodSimulator in the MRO.

    Restrictions: collect=False, no in-memory trajectory-wide trace. Clients
    must consume any event-level metrics through on-native-arrival/finish hooks.
    The original per-resource KKT and event order remain authoritative.
    """

    def __init__(self, *args: Any, max_active: int = 100_000,
                 max_heap: int = 250_000, max_events_per_window: int = 5_000_000,
                 stream_training: bool = False, max_buffered_transitions: int = 50_000,
                 **kwargs: Any):
        if any(not isinstance(x, int) or x <= 0 for x in
               (max_active, max_heap, max_events_per_window)):
            raise ValueError('Native event limits must be positive integers')
        self.stream_training = bool(stream_training)
        if not isinstance(max_buffered_transitions,int) or max_buffered_transitions<=0:
            raise ValueError("Invalid S transition buffer cap")
        self.max_buffered_transitions=max_buffered_transitions
        self.max_active = max_active
        self.max_heap = max_heap
        self.max_events_per_window = max_events_per_window
        self._streaming_initialized = False
        super().__init__(*args, **kwargs)
        if getattr(self, 'collect', True) and not self.stream_training:
            raise ValidationError('Collecting native S transitions requires explicit stream_training=True')
        if getattr(self, 'trace_enabled', False):
            raise ValidationError('Exact streaming compaction is not compatible with full trace')
        self.next_request_id = len(self.requests)
        self.total_native_arrivals = len(self.requests)
        self.total_native_completions = sum(r.finish is not None for r in self.requests)
        self.pruned_requests = self.pruned_stale_events = 0
        self.completed_observer = None
        self.arrival_observer = None
        self._streaming_initialized = True

    def arrive(self, arrival):
        super().arrive(arrival)
        if not self._streaming_initialized:
            return
        r = self.requests[-1]
        # Native creates id=len(self.requests); after compacting completed jobs
        # this is not globally unique. Preserve unique identity for callbacks.
        r.id = self.next_request_id
        self.next_request_id += 1
        self.total_native_arrivals += 1
        if self.arrival_observer is not None:
            self.arrival_observer(r)
        if self.active_requests > self.max_active:
            raise PhysicalBudgetExceeded(
                f'Exact active requests {self.active_requests} exceed {self.max_active}')

    def finish_stage(self, request):
        before = request.finish
        super().finish_stage(request)
        if self._streaming_initialized and before is None and request.finish is not None:
            self.total_native_completions += 1
            if self.completed_observer is not None:
                self.completed_observer(request)

    def prune_stale_heap(self):
        """Remove ONLY already-invalid resource-generation events.

        Never remove arrivals, callbacks, or completion events for current
        resource generations. Resource.complete already ignores stale events.
        """
        if not self._streaming_initialized:
            return 0
        kept = []
        removed = 0
        for entry in self.heap:
            _, _, kind, payload = entry
            if kind == 'resource':
                res, generation = payload
                if generation != res.generation:
                    removed += 1
                    continue
            kept.append(entry)
        if removed:
            heapq.heapify(kept)
            self.heap = kept
            self.pruned_stale_events += removed
        return removed

    def push(self, when, kind, payload):
        super().push(when, kind, payload)
        if self._streaming_initialized and len(self.heap) > self.max_heap:
            self.prune_stale_heap()
            if len(self.heap) > self.max_heap:
                raise PhysicalBudgetExceeded('Exact pending events exceed configured heap capacity')

    def run_until(self, end):
        """Native event loop, with a guard on real callback work.

        Future arrivals and current KKT completion events retain their exact
        positions and serial ordering. The guard is intentionally checked *per
        processed event*, not only after a 7200-second call returns.
        """
        if not self._streaming_initialized:
            return super().run_until(end)
        if not math.isfinite(end) or end < self.now:
            raise ValueError('Time must advance monotonically')
        tick = time.perf_counter()
        processed = 0
        try:
            while self.heap and self.heap[0][0] <= end:
                if processed >= self.max_events_per_window:
                    raise PhysicalBudgetExceeded('Exact processed event limit exceeded')
                self.now, _, kind, payload = heapq.heappop(self.heap)
                self.events += 1
                processed += 1
                if kind == 'arrival':
                    self.arrive(payload)
                elif kind == 'resource':
                    payload[0].complete(payload[1])
                elif kind == 'callback':
                    payload()
                else:
                    raise RuntimeError(f'Unexpected native event {kind}')
            self.now = float(end)
        finally:
            if hasattr(self, 'profile'):
                self.profile['physical_seconds'] += time.perf_counter() - tick

    def consume_s_transitions(self, consumer, gs: int):
        """S replay ingest once per small native interval, WITHOUT a terminal.

        Consumers may add transitions to historical SReplay; they must not
        retain original Request objects. The caller owns optimizer cadence.
        """
        if not self.collect or not self.stream_training:
            raise ValidationError('S transition extraction is not enabled')
        if consumer is None or not callable(consumer):
            raise ValidationError('Missing real S replay consumer')
        if getattr(self,'local_transitions',None):
            raise ValidationError('Original local credit transitions need separate accounting')
        new=tuple(self.transitions)
        consumer(new,gs)
        self.transitions.clear()
        return len(new)

    def record(self, *args, **kwargs):
        result=super().record(*args, **kwargs)
        if self._streaming_initialized and self.collect and self.stream_training:
            if len(self.transitions)>self.max_buffered_transitions:
                raise PhysicalBudgetExceeded('Native S transition buffer exceeded; shorten observation windows')
        return result

    def compact(self):
        """Release completed objects, retain every active request and callback."""
        if (self.collect and not self.stream_training) or getattr(self,'trace_enabled',False):
            raise ValidationError('Cannot compact unresolved native training/trace collections')
        if getattr(self, 'transitions', ()) or getattr(self, 'local_transitions', ()):
            raise ValidationError('Consume all training transitions before exact compaction')
        old = len(self.requests)
        self.requests = [r for r in self.requests if r.finish is None]
        removed = old - len(self.requests)
        self.pruned_requests += removed
        self.prune_stale_heap()
        if len(self.requests) != self.active_requests:
            raise ArithmeticError('Physical active requests disagree with retained objects')
        if self.total_native_arrivals != self.total_native_completions + self.active_requests:
            raise ArithmeticError('Streaming request conservation failed')
        self.verify()
        return removed

    def stream_stats(self):
        if self.total_native_arrivals != self.total_native_completions + self.active_requests:
            raise ArithmeticError('Streaming request conservation failed')
        return StreamStats(float(self.now), int(self.total_native_arrivals),
            int(self.total_native_completions), int(self.active_requests),
            len(self.requests), int(self.pruned_requests), len(self.heap),
            int(self.pruned_stale_events))

    def stream_checkpoint(self) -> NativeCheckpoint:
        """Use cumulative counters instead of len(requests) (which is compacted)."""
        if self.total_native_arrivals != self.total_native_completions + self.active_requests:
            raise ArithmeticError('Invalid live native counts')
        error, capacity_error = self.verify()
        ages = np.asarray([self.now - r.arrival.time for r in self.requests
                           if r.finish is None], dtype=float)
        resources = self.resources
        return NativeCheckpoint(
            time=float(self.now), deployment_digest=layout_digest(self.deployment),
            policy_version=int(self.version), active_requests=int(self.active_requests),
            completed_requests=int(self.total_native_completions),
            resource_work=np.asarray([r.outstanding() for r in resources], dtype=float),
            active_age_seconds=ages, total_requests=int(self.total_native_arrivals),
            conservation_error=float(error), capacity_error=float(capacity_error),
            resource_capacities=np.asarray([r.capacity for r in resources], dtype=float),
            source='exact_native_streaming_checkpoint')


def streaming_simulator_type(native_cls):
    """Create a streaming subclass using the original concrete physical engine."""
    if not isinstance(native_cls, type):
        raise TypeError('Expected original physical Simulator type')
    return type('ExactStreaming' + native_cls.__name__,
                (ExactStreamingMixin, native_cls),
                {'__module__': __name__})
