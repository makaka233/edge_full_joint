"""REBUILD179 live branches, exact cohort boundaries and observed latency quantiles."""

import ctypes as ct
import math
from pathlib import Path

import numpy as np

from simulation.agentd175_env import build_engine
from training.environment import checked
from training.flow178 import World as _PhysicalWorld, PERIOD

ROOT = Path(__file__).resolve().parents[1] / "runs" / "results" / "REBUILD179"
SCENARIOS = ("base", "demand", "resource", "joint")
_U64 = ct.POINTER(ct.c_uint64)
_MIN_EXP = -20
_MAX_EXP = 24
_BITS = 10
_BINS = ((_MAX_EXP - _MIN_EXP + 1) << _BITS) + 2


def engine():
    return build_engine(output_dir=ROOT, study179=True)


def _bounds(index):
    """Inclusive lower, exclusive upper endpoint in seconds."""
    if index == 0:
        return 0., 2.**_MIN_EXP
    if index == _BINS - 1:
        return 2.**(_MAX_EXP+1), math.inf
    exponent, mantissa = divmod(index-1, 1 << _BITS)
    width = 2.**(exponent + _MIN_EXP - _BITS)
    lo = width*((1 << _BITS) + mantissa)
    return lo, lo+width


def quantiles(histogram):
    """Compute nearest-rank quantile brackets from pooled request counts.

    No averaging of percentiles. For each ordinary bucket the reported upper
    endpoint exceeds the observed quantile by at most 1/1024 in relative terms.
    """
    pairs = sorted((int(k), int(n)) for k, n in histogram.items())
    if any(not 0 <= k < _BINS or n < 0 for k, n in pairs):
        raise ValueError("invalid latency histogram")
    count = sum(n for _, n in pairs)
    result = dict(count=count, mantissa_bits=_BITS, method="nearest-rank upper endpoint")
    for key, per_mille in (("p95_s", 950), ("p99_s", 990), ("p999_s", 999)):
        result[key] = result[key + "_lower"] = None
        if not count:
            continue
        rank = (count*per_mille+999)//1000
        for idx, n in pairs:
            rank -= n
            if rank <= 0:
                lo, hi = _bounds(idx)
                result[key + "_lower"] = lo
                result[key] = hi if math.isfinite(hi) else None
                break
    return result


class World(_PhysicalWorld):
    """One native environment. The cohort endpoint is an absolute period index."""

    def __init__(self, dll, seed, periods, scenario="base"):
        mode = SCENARIOS.index(scenario)
        super().__init__(dll, seed, periods)
        self.scenario = scenario
        self._bind()
        checked(self._sim.native.dll.agentd179_configure(self._sim.native.handle, mode))

    def _bind(self):
        api = self._sim.native.dll
        api.agentd179_configure.argtypes = [ct.c_void_p, ct.c_int]
        api.agentd179_shorten.argtypes = [ct.c_void_p, ct.c_int]
        api.rebuild160_latency_read.argtypes = [ct.c_void_p, _U64, ct.c_size_t,
                                                _U64, ct.c_size_t]
        api.rebuild160_latency_schema.argtypes = [ct.POINTER(ct.c_int64), ct.c_size_t]
        schema = (ct.c_int64*7)()
        checked(api.rebuild160_latency_schema(schema, len(schema)))
        if tuple(schema) != (160, 1, 8, _BINS, _MIN_EXP, _MAX_EXP, _BITS):
            raise RuntimeError("incompatible latency counter layout")

    def metrics(self):
        r = self._sim.native.report()
        return dict(arrived=r.arrived, completed=r.completed, pending=r.pending,
                    delay=r.delay, age=r.age, area=self._sim.area, time=r.time,
                    t=self._sim.t, periods=self._sim.periods, done=r.done)

    def fork(self, periods=None):
        """Copy a live boundary. Only the child's score horizon may be shortened."""
        endpoint = self._sim.periods if periods is None else int(periods)
        if not self._sim.t < endpoint <= self._sim.periods:
            raise ValueError("expected a live future endpoint within the source window")
        copy = object.__new__(World)
        copy.scenario = self.scenario
        copy._sim = self._sim.fork()
        copy._bind()
        copy._boundary = None
        if endpoint != copy._sim.periods:
            native = copy._sim.native
            try:
                checked(native.dll.agentd179_shorten(native.handle, endpoint))
                copy._sim.periods = endpoint
            except BaseException:
                copy.close()
                raise
        return copy

    def save(self, path):
        """Write physical and .demand files. Caller's checkpoint commits them as a pair."""
        self._sim.save(path)

    @classmethod
    def load(cls, dll, path):
        with Path(str(path)+".demand").open("rb") as f:
            tag, seed, horizon, end, mode = f.readline(256).decode("ascii").split()
        if tag != "AGENTD179v1" or not 0 <= int(mode) < len(SCENARIOS):
            raise ValueError("incompatible physical snapshot")
        world = cls(dll, int(seed), int(horizon), SCENARIOS[int(mode)])
        try:
            world._sim.restore(path)
            if world._sim.t*PERIOD != int(end):
                raise ValueError("restored time mismatch")
        except BaseException:
            world.close()
            raise
        return world

    def latencies(self):
        """All scored completions since the original start, including the natural tail."""
        native = self._sim.native
        counts = np.empty((8, _BINS), dtype=np.uint64)
        meta = np.empty(10, dtype=np.uint64)
        checked(native.dll.rebuild160_latency_read(
            native.handle, counts.ctypes.data_as(_U64), counts.size,
            meta.ctypes.data_as(_U64), meta.size))
        if (meta[9] or not np.array_equal(counts.sum(1), meta[:8])
                or int(meta[8]) != int(counts.sum())
                or int(meta[8]) != native.report().completed):
            raise RuntimeError("scored completion histogram does not conserve requests")
        total = counts.sum(0)
        hist = {str(i): int(total[i]) for i in np.flatnonzero(total)}
        return dict(histogram=hist, **quantiles(hist))
