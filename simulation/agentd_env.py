"""Online Agent-D bridge to the project's native, open-arrival edge simulator."""
import ctypes as ct
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys

import numpy as np

from training.environment import (DoublePtr, Environment, checked, load_library,
                                  read_catalog, read_routes)


NATIVE = Path(__file__).resolve().parent / "native"
OUTPUT = NATIVE.parents[1] / "runs" / "results" / "REBUILD173"
PERIOD = 7200
DEFINES = (
    "AGENTD173", "REBUILD25_ACCEPTANCE", "REBUILD29_ACCEPTANCE",
    "REBUILD30_ACCEPTANCE", "REBUILD47_CAPACITY", "REBUILD51_OPEN",
    "REBUILD58", "REBUILD60", "REBUILD61", "REBUILD110", "REBUILD111",
    "REBUILD120_EXCEPTION", "REBUILD121_AUDIT", "REBUILD121_EXACT",
)


def build_engine(output_dir=OUTPUT):
    """Compile the physical engine, keyed by source contents, compiler and flags."""
    out = Path(output_dir).resolve()
    out.mkdir(exist_ok=True, parents=True)
    ext = ".dll" if os.name == "nt" else ".dylib" if sys.platform == "darwin" else ".so"
    zig = "zig.exe" if os.name == "nt" else "zig"
    local = OUTPUT / "toolchain" / "ziglang" / zig
    cxx = os.environ.get("CXX") or (str(local) if local.is_file() else None)
    cxx = cxx or shutil.which("g++") or shutil.which("clang++") or shutil.which(zig)
    if not cxx:
        raise FileNotFoundError("Set CXX to a C++17 compiler, or install ziglang==0.14.1 "
                                f"into {local.parent.parent}")
    compiler = [cxx]
    if Path(cxx).name.lower() in {"zig", "zig.exe"}:
        compiler.append("c++")
    flags = ["-std=c++17", "-O3", "-DNDEBUG", "-shared", *("-D" + f for f in DEFINES)]
    if os.name != "nt":
        flags.append("-fPIC")
    elif Path(cxx).name.endswith("g++.exe"):
        flags += ["-static-libgcc", "-static-libstdc++"]
    env = os.environ.copy()
    env.update(ZIG_GLOBAL_CACHE_DIR=str(out / "zig-cache"),
               ZIG_LOCAL_CACHE_DIR=str(out / "zig-local"))
    version = subprocess.check_output([*compiler, "--version"], env=env, text=True)
    sources = {p.name: hashlib.sha256(p.read_bytes()).hexdigest()
               for p in sorted(NATIVE.iterdir()) if p.suffix in {".hpp", ".cpp"}}
    info = dict(compiler=compiler, version=version, flags=flags, sources=sources)
    sig = hashlib.sha256(json.dumps(info, sort_keys=True).encode()).hexdigest()[:16]
    binary = out / f"agentd173_{sig}{ext}"
    manifest = binary.with_suffix(".json")
    if binary.is_file() and manifest.is_file():
        if json.loads(manifest.read_text("utf8"))["sha256"] == hashlib.sha256(binary.read_bytes()).hexdigest():
            return binary
    cmd = [*compiler, *flags, str(NATIVE / "native_api.cpp"), "-o", str(binary)]
    with binary.with_suffix(".log").open("w", encoding="utf8") as log:
        subprocess.run(cmd, check=True, env=env, stdout=log, stderr=subprocess.STDOUT)
    info["sha256"] = hashlib.sha256(binary.read_bytes()).hexdigest()
    info["command"] = cmd
    manifest.write_text(json.dumps(info, indent=2), encoding="utf8")
    return binary


class AgentDEnv:
    """One physical task. Only the last scored step settles the original cohort."""

    def __init__(self, dll_path, seed, periods=168):
        dll = load_library(dll_path)
        dll.agentd173_feedback.argtypes = [ct.c_void_p, DoublePtr, ct.c_size_t]
        dll.rebuild120_exception.restype = ct.c_char_p
        self.catalog = read_catalog(dll)
        self.routes = read_routes(dll)
        self.native = Environment(dll, seed, periods)
        self.t = 0
        self.periods = periods
        self.area = 0.0

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.native.__exit__(*exc)

    def observe(self):
        """Newest bin first, in requests/s. Missing bins have their own mask."""
        if self.t >= self.periods:
            raise RuntimeError("the original cohort has settled")
        raw, n = self.native.observe()
        history = raw[:6144].reshape(24, 32, 8)
        previous = raw[6144:6848].reshape(22, 32)
        if (n != min(24, self.t * 8) or not np.isfinite(history[:n]).all()
                or not np.isnan(history[n:]).all() or not np.isfinite(raw[6848:]).all()):
            raise RuntimeError("invalid physical observation")
        history[n:] = 0.0
        if self.t == 0:
            if not np.isnan(previous).all():
                raise RuntimeError("unexpected initial placement")
            previous[:] = 0
        elif not np.isin(previous, [0, 1]).all():
            raise RuntimeError("invalid previous placement")
        frame = self.native.resources()
        nodes = frame[:96].reshape(3, 32).T.copy()
        stages = self.catalog.stages.copy()
        stages[:, 3] = frame[112:134]
        stages[:, 4] = frame[134:156]
        # An intermediate stage's full output is the following stage's input.
        inter = np.flatnonzero(stages[:, 1] + 1 < stages[:, 2])
        stages[inter, 5] = stages[inter + 1, 4]
        return dict(history=history, valid=np.arange(24) < n, previous=previous,
                    residual=raw[6848:], nodes=nodes, links=self.catalog.links,
                    routes=self.routes, stages=stages, alpha=frame[96:104],
                    beta=frame[104:112], t=self.t)

    def _advance(self, layout):
        try:
            self.native.step(layout)
        except RuntimeError as exc:
            details = self.native.dll.rebuild120_exception()
            if details:
                raise RuntimeError(details.decode(errors="replace")) from exc
            raise
        report = self.native.report()
        clock = self.native.risk()
        if (clock["reason"] or report.pending != clock["pending"] or report.time != clock["time"]
                or not math.isclose(clock["area"], report.area, abs_tol=1.e-5, rel_tol=1.e-7)):
            raise RuntimeError("physical accounting mismatch or interrupted observation")
        return report, clock["area"]

    def step(self, layout):
        """Execute the unmodified binary matrix. Terminal cost includes all tail area."""
        if self.t >= self.periods:
            raise RuntimeError("no action after the last scored deployment")
        layout = np.asarray(layout)
        if layout.shape != (22, 32) or not np.isin(layout, [0, 1]).all():
            raise ValueError("expected a binary 22 by 32 matrix")
        layout = np.ascontiguousarray(layout, dtype=np.uint8)
        self.native.validate_layout(layout)
        report, area = self._advance(layout)
        self.t += 1
        if report.time != self.t * PERIOD:
            raise RuntimeError("incomplete scored period")
        feedback = np.empty(3296)
        checked(self.native.dll.agentd173_feedback(
            self.native.handle, feedback.ctypes.data_as(DoublePtr), feedback.size))
        dispatch = feedback[:704].reshape(22, 32)
        if (not np.isfinite(feedback).all() or np.any(feedback < 0)
                or np.any(dispatch[layout == 0]) or np.any(feedback[2992:3128] > PERIOD+1.e-6)):
            raise RuntimeError("invalid physical feedback")
        scored_area = area
        pending_at_boundary = report.pending
        # Keep the physical process open, with the exact last matrix and no new actor call.
        while self.t == self.periods and not report.done:
            report, area = self._advance(layout)
        cost = area - self.area
        self.area = area
        if cost < 0 or (report.done and report.pending):
            raise RuntimeError("inconsistent scored cohort")
        return dict(feedback=feedback, cost=cost, time=report.time, arrived=report.arrived,
                    completed=report.completed, pending=report.pending, age=report.age,
                    delay=report.delay, done=report.done, tail=area-scored_area,
                    boundary_pending=pending_at_boundary)
