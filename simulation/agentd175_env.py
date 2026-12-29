"""REBUILD175 physical bridge. The scheduler and all active state live in C++."""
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

from simulation.agentd_env import DEFINES, NATIVE
from simulation.agentd174_env import AgentDEnv as PhysicalEnv
from training.environment import DoublePtr, checked


OUTPUT = NATIVE.parents[1] / "runs" / "results" / "REBUILD175"


def _sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def build_engine(output_dir=OUTPUT, *, reference=False, study179=False, study181=False,
                 finite181=False, study182=False, study183=False, p3_183=False):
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
    flags = ["-std=c++17", "-O3", "-DNDEBUG", "-shared", "-DAGENTD174", "-DAGENTD175"]
    flags.extend("-D" + key for key in DEFINES)
    if p3_183 and not study183:
        raise ValueError('p3_183 is reserved for the synthetic 183 comparison')
    if study183:
        study182 = True
    if study182:
        study181 = finite181 = True
    if study179 or study181:
        flags.extend(["-DAGENTD179", "-DREBUILD160_LATENCY_AUDIT"])
    if study181:
        flags.append("-DAGENTD181")
    if finite181:
        if not study181:
            raise ValueError('finite settlement belongs to the 181B environment')
        flags.append("-DAGENTD181_FINITE")
    if study182:
        flags.append("-DAGENTD182")
    if study183:
        flags.append("-DAGENTD183")
        if p3_183:
            flags.append("-DAGENTD183_P3")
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
    prefix = "agentd182_" if study182 else "agentd181_" if study181 else "agentd179_" if study179 else "agentd175_"
    if study183:
        prefix = "agentd183p3_" if p3_183 else "agentd183_"
    target = directory / (prefix + sig + ext)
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



_FIELDS = (
    ("od", (22, 32, 32)),
    ("completed_stage", (22, 32)),
    ("served", (22, 136)),
    ("interference", (136, 22, 2)),
    ("columns", (136, 2)),
    ("bins", (8, 136)),
    ("boundary_dwell", (3024,)),
)


class AgentDEnv(PhysicalEnv):
    """Ordinary 7200 s event measurements plus the original scored cost and dwell."""

    def __init__(self, dll_path, seed, periods=168):
        super().__init__(dll_path, seed, periods)
        dll = self.native.dll
        dll.agentd175_count.argtypes = [ct.c_void_p]
        dll.agentd175_feedback.argtypes = [ct.c_void_p, DoublePtr, ct.c_size_t]
        dll.agentd175_carry.argtypes = [ct.c_void_p, DoublePtr, ct.c_size_t]

    def fork(self):
        child = AgentDEnv(self.dll_path, self.seed, self.periods)
        child.close()
        child.native.handle = self.native.dll.agentd174_fork(self.native.handle)
        if not child.native.handle:
            raise RuntimeError("unable to fork the native physical boundary")
        child.t, child.area = self.t, self.area
        return child

    def observe(self):
        """Stage x resource x (live count, remaining s, in-flight count, committed s)."""
        state = super().observe()
        carry = np.empty((22, 136, 4), dtype=np.float64)
        checked(self.native.dll.agentd175_carry(
            self.native.handle, carry.ctypes.data_as(DoublePtr), carry.size))
        if not np.isfinite(carry).all() or np.any(carry < 0):
            raise RuntimeError("invalid physical carry")
        state["carry"] = carry
        return state

    def step(self, layout):
        """The added fields always end at 7200 s. Only cost and dwell include settlement.

        od[i,a,b] counts assignments from a to b, completed_stage[i,b] stage exits.
        served[i,r] records allocated resource seconds. interference[r,i,c] tracks
        integral (N_i - 1[i=j]) p_j dt where j=columns[r,c] and p_j is its share.
        bins[b,r] is dwell in the b-th 900 s bin, oldest first. p3 rows contain
        stage, origin, destination, work, Mbit, 32 queued seconds and 32 route
        counts just before scheduling, with non-candidate hosts masked to zero.
        """
        result = super().step(layout)
        dll, handle = self.native.dll, self.native.handle
        count = dll.agentd175_count(handle)
        if count < 0:
            raise RuntimeError("invalid event sample count")
        fields = (*_FIELDS, ("p3", (count, 69)))
        data = np.empty(sum(math.prod(shape) for _, shape in fields), dtype=np.float64)
        checked(dll.agentd175_feedback(handle, data.ctypes.data_as(DoublePtr), data.size))
        if not np.isfinite(data).all() or np.any(data < 0):
            raise RuntimeError("invalid event measurements")
        pos = 0
        for key, shape in fields:
            stop = pos + math.prod(shape)
            value = data[pos:stop].reshape(shape)
            result[key] = value.astype(np.int64) if key == "columns" else value
            pos = stop
        return result
