"""Read-only resource/age projection from a continuously running native engine.

IMPORTANT: the projection is a diagnostic *comparison*, not an exact conversion
from a fluid state to a native event heap. It reads the exact original
Simulator's active requests and Resource.outstanding() at a real checkpoint.
Call only on native instances advanced from a known physical initial state.
"""
from dataclasses import dataclass
import hashlib
import math
import numpy as np


@dataclass(frozen=True)
class NativeCheckpoint:
    time: float
    deployment_digest: str
    policy_version: int
    active_requests: int
    completed_requests: int
    resource_work: np.ndarray
    active_age_seconds: np.ndarray
    total_requests: int
    conservation_error: float
    capacity_error: float
    resource_capacities: np.ndarray | None = None
    source: str = 'exact_native_live_simulator_projection'

    def __post_init__(self):
        if (not math.isfinite(self.time) or self.time < 0 or
                self.active_requests < 0 or self.completed_requests < 0 or
                self.total_requests < self.active_requests+self.completed_requests or
                np.any(~np.isfinite(self.resource_work)) or
                np.any(self.resource_work < -1e-7) or
                np.any(~np.isfinite(self.active_age_seconds)) or
                np.any(self.active_age_seconds < -1e-7)):
            raise ValueError('Invalid native checkpoint')
        if self.resource_capacities is not None:
            caps = np.asarray(self.resource_capacities,dtype=float)
            if (caps.shape != self.resource_work.shape or
                    np.any(caps <= 0) or not np.isfinite(caps).all()):
                raise ValueError('Invalid physical resource capacity identity')
            object.__setattr__(self,'resource_capacities',caps.copy())
            self.resource_capacities.setflags(write=False)
        object.__setattr__(self,'resource_work',self.resource_work.copy())
        object.__setattr__(self,'active_age_seconds',self.active_age_seconds.copy())
        self.resource_work.setflags(write=False)
        self.active_age_seconds.setflags(write=False)

    def pending_over_age(self, threshold_seconds: float) -> int:
        if not math.isfinite(threshold_seconds) or threshold_seconds < 0:
            raise ValueError('Invalid overdue threshold')
        return int(np.count_nonzero(self.active_age_seconds >= threshold_seconds))


def layout_digest(layout):
    arr=np.asarray(layout,dtype=np.bool_)
    if arr.ndim != 2:
        raise ValueError('Layout must be a two-dimensional matrix')
    h=hashlib.sha256()
    h.update(np.asarray(arr.shape,dtype='<i8').tobytes())
    h.update(np.packbits(arr.reshape(-1)).tobytes())
    return h.hexdigest()


def capture_native_checkpoint(sim, *, strict=True, max_requests=250_000):
    """Read native resource work, active ages and exact count at one real time.

    Resources must be in original CPU -> directed wired -> wireless order.
    This matches NativeSparseFluid.capacities; no future/external state is read.
    """
    if max_requests <= 0 or len(sim.requests) > max_requests:
        raise MemoryError('Exact reference trajectory exceeds checkpoint safety limit')
    error, cap_error = sim.verify() if strict else (0.,0.)
    active=[r for r in sim.requests if r.finish is None]
    completed=sum(r.finish is not None for r in sim.requests)
    if len(active) != sim.active_requests:
        raise ArithmeticError('Native active request count is inconsistent')
    ages=np.asarray([sim.now - r.arrival.time for r in active],dtype=float)
    work=np.asarray([r.outstanding() for r in sim.resources],dtype=float)
    capacities=np.asarray([r.capacity for r in sim.resources],dtype=float)
    if abs(work.sum()) > 1e60:
        raise ArithmeticError('Invalid resource work magnitude')
    if error > 1e-6 or cap_error > 1e-8:
        raise ArithmeticError('Original exact event simulator failed conservation')
    return NativeCheckpoint(float(sim.now),layout_digest(sim.deployment),
                            int(sim.version),len(active),completed,work,ages,
                            len(sim.requests),float(error),float(cap_error),capacities)
