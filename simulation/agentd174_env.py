"""REBUILD174 physical bridge. The scheduler and all active state live in C++."""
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

from simulation.agentd_env import AgentDEnv as PhysicalEnv, DEFINES, NATIVE, PERIOD
from training.environment import DoublePtr, checked


OUTPUT = NATIVE.parents[1] / "runs" / "results" / "REBUILD174"


def _sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def build_engine(output_dir=OUTPUT, *, reference=False):
    """Build the native simulator. The reference switch is for P3 regression only."""
    directory = Path(output_dir).resolve()
    directory.mkdir(parents=True, exist_ok=True)
    zig = "zig.exe" if os.name == "nt" else "zig"
    # Reuse the locally installed compiler, never an earlier DLL or its cache.
    tool = directory.parent / "REBUILD173" / "toolchain" / "ziglang" / zig
    cc = (os.environ.get("CXX") or (str(tool) if tool.is_file() else None)
          or shutil.which("g++") or shutil.which("clang++") or shutil.which(zig))
    if not cc:
        raise RuntimeError("CXX must name a C++17 compiler")
    compiler = [cc] + (["c++"] if Path(cc).name in ("zig", "zig.exe") else [])
    env = dict(os.environ, ZIG_GLOBAL_CACHE_DIR=str(directory / "zig-cache"),
               ZIG_LOCAL_CACHE_DIR=str(directory / "zig-local"))
    flags = ["-std=c++17", "-O3", "-DNDEBUG", "-shared", "-DAGENTD174"]
    flags.extend("-D" + key for key in DEFINES)
    if reference:
        flags.append("-DAGENTD174_REFERENCE")
    if os.name != "nt":
        flags.append("-fPIC")
    elif cc.endswith("g++.exe"):
        flags.extend(["-static-libgcc", "-static-libstdc++"])
    version = subprocess.check_output(compiler + ["--version"], env=env, text=True)
    sources = {p.name: _sha(p) for p in sorted(NATIVE.iterdir())
               if p.suffix in {".cpp", ".hpp"}}
    info = dict(compiler=compiler, flags=flags, version=version, sources=sources)
    sig = hashlib.sha256(json.dumps(info, sort_keys=True).encode()).hexdigest()[:16]
    ext = ".dll" if os.name == "nt" else ".dylib" if sys.platform == "darwin" else ".so"
    target = directory / ("agentd174_" + sig + ext)
    manifest = target.with_suffix(".json")
    if (target.exists() and manifest.exists()
            and json.loads(manifest.read_text("utf8"))["sha256"] == _sha(target)):
        return target
    command = compiler + flags + [str(NATIVE / "native_api.cpp"), "-o", str(target)]
    with target.with_suffix(".log").open("wb") as log:
        subprocess.run(command, env=env, check=True, stdout=log, stderr=subprocess.STDOUT)
    manifest.write_text(json.dumps(dict(info, command=command, sha256=_sha(target)),
                                   indent=2), "utf8")
    return target


class AgentDEnv(PhysicalEnv):
    """Reuse only the physical observation and accounting interface."""

    def __init__(self, dll_path, seed, periods=168):
        super().__init__(dll_path, seed, periods)
        self.seed = int(seed)
        self.dll_path = Path(dll_path)
        dll = self.native.dll
        dll.agentd174_fork.argtypes = [ct.c_void_p]
        dll.agentd174_fork.restype = ct.c_void_p
        dll.agentd174_dwell.argtypes = [ct.c_void_p, DoublePtr, ct.c_size_t]
        dll.agentd174_fingerprint.argtypes = [
            ct.c_void_p, ct.POINTER(ct.c_uint64), ct.c_size_t]

    def fork(self):
        child = AgentDEnv(self.dll_path, self.seed, self.periods)
        child.close()
        child.native.handle = self.native.dll.agentd174_fork(self.native.handle)
        if not child.native.handle:
            raise RuntimeError("unable to fork the native physical boundary")
        child.t, child.area = self.t, self.area
        return child

    def fingerprint(self):
        values = (ct.c_uint64 * 4)()
        checked(self.native.dll.agentd174_fingerprint(self.native.handle, values, 4))
        return tuple(values)

    def save(self, path):
        self.native.save(path)

    def restore(self, path):
        self.native.restore(path)
        risk = self.native.risk()
        self.t = int(risk["time"] // PERIOD)
        self.area = risk["area"]
        return self

    def close(self):
        if self.native.handle:
            self.native.__exit__(None, None, None)

    def __exit__(self, *exc):
        self.close()

    def step(self, layout):
        result = super().step(layout)
        dwell = np.empty(3024, dtype=np.float64)
        checked(self.native.dll.agentd174_dwell(
            self.native.handle, dwell.ctypes.data_as(DoublePtr), dwell.size))
        # The event integral and the resource visit sum are independently
        # accumulated. Account for subtracting two large cumulative areas.
        tolerance = max(1.e-6, 16 * math.ulp(self.area))
        if (not np.isfinite(dwell).all() or (dwell < 0.).any()
                or not math.isclose(float(dwell.sum()), result["cost"],
                                    rel_tol=2.e-9, abs_tol=tolerance)):
            raise RuntimeError(f"resource residence {dwell.sum()} != cost {result['cost']}")
        result["dwell"] = dwell
        return result
