"""Typed boundary to the existing simulation DLL; no queue or scheduling logic."""
import ctypes as ct
from dataclasses import dataclass
from pathlib import Path

import numpy as np

DoublePtr = ct.POINTER(ct.c_double)
BytePtr = ct.POINTER(ct.c_ubyte)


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


def load_library(path):
    dll = ct.CDLL(str(Path(path).resolve()))
    handle, size = ct.c_void_p, ct.c_size_t
    dll.rebuild04_catalog.argtypes = [DoublePtr, size] * 3
    dll.rebuild03_create.argtypes = [ct.c_uint64, ct.c_int]
    dll.rebuild03_create.restype = handle
    dll.rebuild03_destroy.argtypes = [handle]
    dll.rebuild03_destroy.restype = None
    dll.rebuild03_step.argtypes = [handle, BytePtr, size]
    for fn in (dll.rebuild03_report, dll.rebuild03_observe):
        fn.argtypes = [handle, DoublePtr, size]
    if hasattr(dll, "rebuild10_observe"):
        dll.rebuild10_observe.argtypes = [handle, DoublePtr, size]
        dll.rebuild10_audit.argtypes = [handle, ct.POINTER(ct.c_int64), DoublePtr,
                                        size, ct.POINTER(ct.c_uint64)]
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

    def step(self, layout):
        if layout.shape != (22, 32) or layout.dtype != np.uint8 or not layout.flags.c_contiguous:
            raise ValueError("expected contiguous stage-major byte matrix")
        return bool(checked(self.dll.rebuild03_step(
            self.handle, layout.ctypes.data_as(BytePtr), layout.size)))

    def report(self):
        out = (ct.c_double * 7)()
        done = checked(self.dll.rebuild03_report(self.handle, out, len(out)))
        return Report(out[0], int(out[1]), int(out[2]), int(out[3]), out[4], out[5], bool(done))

    def save(self, path):
        checked(self.dll.rebuild03_save(self.handle, str(path).encode("utf-8")))

    def restore(self, path):
        checked(self.dll.rebuild03_restore(self.handle, str(path).encode("utf-8")))
