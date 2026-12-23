"""Typed boundary to the existing simulation DLL; no queue or scheduling logic."""
import ctypes as ct
from dataclasses import dataclass
from pathlib import Path

import numpy as np

DoublePtr = ct.POINTER(ct.c_double)
BytePtr = ct.POINTER(ct.c_ubyte)
CURRENT_ENGINE = Path(__file__).resolve().parents[1] / "tests/fixtures/edge/engine.dll"
OBSERVER = CURRENT_ENGINE.with_name("observer.dll")


@dataclass(frozen=True)
class Catalog:
    nodes: np.ndarray   # CPU, RAM, SSD
    links: np.ndarray   # source, destination, bandwidth (in engine order)
    stages: np.ndarray  # service, position, length, work, input, output, RAM, SSD


@dataclass(frozen=True)
class Report:
    time: float
    arrived: int
    completed: int
    pending: int
    delay: float
    age: float
    done: bool

    @property
    def area(self):
        return self.delay + self.age


def checked(status):
    if status < 0:
        raise RuntimeError(f"simulation DLL error {status}")
    return status


def load_library(path=None):
    """Use the current deployment engine unless replaying an explicit build."""
    current = path is None
    if current:
        path = CURRENT_ENGINE
    dll = ct.CDLL(str(Path(path).resolve()))
    if current and (not hasattr(dll, "rebuild111_capacity_version")
                    or dll.rebuild111_capacity_version() != 111):
        raise RuntimeError("expected the current REBUILD111 node quotas")
    handle, size = ct.c_void_p, ct.c_size_t
    dll.rebuild04_catalog.argtypes = [DoublePtr, size] * 3
    dll.rebuild03_create.argtypes = [ct.c_uint64, ct.c_int]
    dll.rebuild03_create.restype = handle
    dll.rebuild03_destroy.argtypes = [handle]
    dll.rebuild03_destroy.restype = None
    dll.rebuild03_step.argtypes = [handle, BytePtr, size]
    if current or hasattr(dll, "rebuild110_validate"):
        dll.rebuild110_validate.argtypes = [handle, BytePtr, size]
    if hasattr(dll, "rebuild58_risk"):
        dll.rebuild58_risk.argtypes = [handle, DoublePtr, size]
    for fn in (dll.rebuild03_report, dll.rebuild03_observe):
        fn.argtypes = [handle, DoublePtr, size]
    if hasattr(dll, "rebuild10_observe"):
        dll.rebuild10_observe.argtypes = [handle, DoublePtr, size]
        dll.rebuild10_audit.argtypes = [handle, ct.POINTER(ct.c_int64), DoublePtr,
                                        size, ct.POINTER(ct.c_uint64)]
    if hasattr(dll, "rebuild32_routes"):
        dll.rebuild32_routes.argtypes = [DoublePtr, size]
        dll.rebuild30_resources.argtypes = [handle, DoublePtr, size]
        dll.rebuild25_audit.argtypes = [handle, DoublePtr, size]
    if hasattr(dll, "rebuild138_read"):
        dll.rebuild95_read.argtypes = [handle, DoublePtr, size]
        dll.rebuild138_read.argtypes = [handle, DoublePtr, size]
    for fn in (dll.rebuild03_save, dll.rebuild03_restore):
        fn.argtypes = [handle, ct.c_char_p]
    return dll


def read_catalog(dll):
    rows = [np.empty(shape) for shape in ((32, 3), (104, 3), (22, 8))]
    args = []
    for array in rows:
        args.extend((array.ctypes.data_as(DoublePtr), array.size))
    checked(dll.rebuild04_catalog(*args))
    return Catalog(*rows)


def read_routes(dll):
    routes = np.empty((32, 32, 104))
    checked(dll.rebuild32_routes(routes.ctypes.data_as(DoublePtr), routes.size))
    if not np.array_equal(routes.sum(-1) == 0, np.eye(32, dtype=bool)):
        raise ValueError("inconsistent path incidence")
    return routes


class Environment:
    def __init__(self, dll, seed, periods, *, occupancy=False):
        self.periods = periods
        self.occupancy = occupancy
        self._observe = dll.rebuild10_observe if occupancy else dll.rebuild03_observe
        self.dll = dll
        self.handle = dll.rebuild03_create(seed, periods)
        if not self.handle:
            raise RuntimeError("environment creation failed")

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.dll.rebuild03_destroy(self.handle)
        self.handle = None

    def observe(self):
        obs = np.empty(13160 if self.occupancy else 7016)
        n = checked(self._observe(self.handle, obs.ctypes.data_as(DoublePtr), obs.size))
        return obs, n

    def audit(self):
        counts, delay, marks = (ct.c_int64 * 8)(), (ct.c_double * 8)(), (ct.c_uint64 * 2)()
        checked(self.dll.rebuild10_audit(self.handle, counts, delay, 8, marks))
        return dict(counts=list(counts), delay=list(delay), marks=marks[0], fingerprint=marks[1])

    def resources(self):
        frame = np.empty(157)
        checked(self.dll.rebuild30_resources(self.handle, frame.ctypes.data_as(DoublePtr), frame.size))
        return frame

    def breakdown(self):
        stats = np.empty(5 + 2*136)
        checked(self.dll.rebuild25_audit(self.handle, stats.ctypes.data_as(DoublePtr), stats.size))
        return dict(parts=stats[:4].tolist(), peak=int(stats[4]))

    def risk(self):
        out = (ct.c_double * 4)()
        reason = checked(self.dll.rebuild58_risk(self.handle, out, 4))
        return dict(reason=reason, area=out[0], high=out[1], pending=int(out[2]), time=out[3])

    def resource_times(self):
        """Cumulative busy and shared seconds, read after an action for audit only."""
        out = np.empty(5+2*136)
        checked(self.dll.rebuild25_audit(self.handle, out.ctypes.data_as(DoublePtr), out.size))
        return out[5:].reshape(2, 136)

    def traffic_totals(self):
        """Cumulative dispatch and link entry counts. Only the observer DLL exports these."""
        dispatch, links = np.empty(704+272), np.empty(22*104+1)
        for fn, buf in [(self.dll.rebuild95_read, dispatch), (self.dll.rebuild138_read, links)]:
            checked(fn(self.handle, buf.ctypes.data_as(DoublePtr), buf.size))
        return (self.report().time, dispatch[:704].reshape(22, 32),
                links[:-1].reshape(22, 104), self.resource_times()[1])

    def _layout_args(self, layout):
        if layout.shape != (22, 32) or layout.dtype != np.uint8 or not layout.flags.c_contiguous:
            raise ValueError("expected contiguous stage-major byte matrix")
        return self.handle, layout.ctypes.data_as(BytePtr), layout.size

    def validate_layout(self, layout):
        """Check the current frame's placement constraints without advancing time."""
        checked(self.dll.rebuild110_validate(*self._layout_args(layout)))

    def step(self, layout):
        return bool(checked(self.dll.rebuild03_step(*self._layout_args(layout))))

    def report(self):
        out = (ct.c_double * 7)()
        done = checked(self.dll.rebuild03_report(self.handle, out, len(out)))
        return Report(out[0], int(out[1]), int(out[2]), int(out[3]), out[4], out[5], bool(done))

    def save(self, path):
        checked(self.dll.rebuild03_save(self.handle, str(path).encode("utf-8")))

    def restore(self, path):
        checked(self.dll.rebuild03_restore(self.handle, str(path).encode("utf-8")))
