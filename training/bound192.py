"""Post-run latency lower bound for a *complete* REBUILD192 exogenous tape.

Relax all placement and contention constraints, independently route each
request's stages to any host, and give it each resource's maximum rate over
the entire trace. The drain uses the last frame's rates. This is an optimistic
bound on the physical objective, not an executable deployment or reward.
"""
from functools import lru_cache
import ctypes as C
import hashlib
import os
from pathlib import Path
import shutil
import subprocess
import threading

import numpy as np
from simulation.catalog192 import AP, B, FIRST, M, key

_ROOT = Path(__file__).resolve().parents[1]
_OUT = _ROOT / "runs/results/REBUILD192/bound"
_LOCK = threading.Lock()

# Replay only the marked Poisson input and common per-request multiplier.
# Keep the same scalar libm, operation order and uint64 overflow as the native
# engine so the time-in-microseconds digest can also be required to match.
# No action, trained model, queue, clipping or fitted parameters enter here.
_REPLAY = r"""
#include <algorithm>
#include <cmath>
#include <cstdint>
using U = std::uint64_t;
static U mix(U x) {
    x=(x^(x>>30))*0xbf58476d1ce4e5b9ULL;
    x=(x^(x>>27))*0x94d049bb133111ebULL;
    return x^(x>>31);
}
static double uniform(U x) {return ((mix(x)>>12)+0.5)*0x1p-52;}
#ifdef _WIN32
#define EXPORTED extern "C" __declspec(dllexport)
#else
#define EXPORTED extern "C"
#endif
EXPORTED int replay(U source, int windows, const double* flow, const std::int32_t* counts,
                    double* mass, U* digest) {
    constexpr int K=32*8;
    constexpr U step=0x9e3779b97f4a7c15ULL;
    long double weight[K]={};
    U id=0, hash=0;
    for(int f=0; f<windows; ++f) {
        const double* cdf=flow+K*f;
        const double total=cdf[K-1];
        U rng=source^mix(f+31);
        const double end=(f+1)*900.;
        double now=f*900.;
        std::int32_t seen[K]={};
        while(total>0) {
            now-=std::log(uniform(rng+=step))/total;
            if(now>=end)break;
            const double pos=uniform(rng+=step)*total;
            const int mark=int(std::upper_bound(cdf,cdf+K,pos)-cdf);
            if(mark==K || seen[mark]>=counts[K*f+mark])return f+1;
            ++seen[mark];
            hash=mix(hash^mix(id+mark)^mix(U(now*1e6)));
            weight[mark]+=.5+uniform(source^mix(id+877));
            ++id;
        }
        for(int i=0;i<K;++i)if(seen[i]!=counts[K*f+i])return f+1;
    }
    for(int i=0;i<K;++i)mass[i]=double(weight[i]);
    *digest=hash;
    return 0;
}
"""


@lru_cache(maxsize=1)
def _kernel():
    zig = _OUT.parents[1] / "REBUILD173/toolchain/ziglang/zig.exe"
    if zig.is_file():
        compiler = [str(zig), "c++"]
    else:
        path = os.getenv("CXX") or shutil.which("g++") or shutil.which("clang++")
        if not path:
            raise RuntimeError("C++17 compiler required for exact arrival replay")
        compiler = [path]
    flags = ["-std=c++17", "-O3", "-DNDEBUG", "-shared"]
    if os.name != "nt":
        flags.append("-fPIC")
    version = subprocess.check_output(compiler + ["--version"])
    tag = hashlib.sha256(version + repr(flags).encode() + _REPLAY.encode()).hexdigest()[:24]
    with _LOCK:
        _OUT.mkdir(parents=True, exist_ok=True)
        lib = _OUT / (tag + (".dll" if os.name == "nt" else ".so"))
        if not lib.exists():
            cpp = _OUT / f"replay_{tag}_{os.getpid()}.cpp"
            cpp.write_text(_REPLAY, encoding="ascii")
            tmp = cpp.with_suffix(lib.suffix)
            env = dict(os.environ, ZIG_LOCAL_CACHE_DIR=str(_OUT / "local"),
                       ZIG_GLOBAL_CACHE_DIR=str(_OUT / "global"),
                       TMP=str(_OUT), TEMP=str(_OUT))
            subprocess.run(compiler + flags + [str(cpp), "-o", str(tmp)],
                           check=True, cwd=_ROOT, env=env)
            try:
                tmp.rename(lib)
            except FileExistsError:  # concurrent reader finished the same build
                if not lib.is_file():
                    raise
        f = C.CDLL(str(lib)).replay
        f.restype = C.c_int
        f.argtypes = [C.c_uint64, C.c_int] + [C.c_void_p] * 4
        return f


def request_mass(s, history, cdf, digest=None):
    """Actual sum of size multipliers per AP/business, with O(AP*B) replay state."""
    counts = np.asarray(history)
    if (counts.ndim != 3 or counts.shape[1:] != (AP, B) or not len(counts)
            or len(counts) > np.iinfo(np.int32).max // (AP*B)
            or counts.dtype.kind not in "iu" or counts.min() < 0
            or counts.max() > np.iinfo(np.int32).max):
        raise ValueError("expected full nonnegative W x AP x business counts")
    flow = np.ascontiguousarray(cdf, dtype=np.float64)
    if (flow.shape != (len(counts), AP*B) or not np.isfinite(flow).all()
            or (flow[:, 0] < 0).any() or (np.diff(flow, axis=1) < 0).any()):
        raise ValueError("invalid arrival CDF")
    counts = np.ascontiguousarray(counts, dtype=np.int32)
    mass = np.empty((AP, B), dtype=np.float64)
    actual = C.c_uint64()
    status = _kernel()(key(s.split, s.index, "arrival"), len(counts), flow.ctypes.data,
                       counts.ctypes.data, mass.ctypes.data, C.byref(actual))
    if status:
        raise ValueError(f"arrival counts differ in frame {status-1}")
    if digest is not None and actual.value != int(np.asarray(digest).item()):
        raise ValueError("arrival digest differs")
    return mass


def unit_seconds(s, peak):
    """Minimum unit-scale service seconds for each AP and business."""
    n = s.n
    peak = np.asarray(peak, dtype=np.float64)
    if (peak.shape != (n+s.edges+AP,) or not np.isfinite(peak).all()
            or (peak <= 0).any()):
        raise ValueError("invalid maximum supply")
    cpu = s.work / peak[:n]
    wire = np.einsum("ije,e->ij", s.paths, 1. / peak[n:n+s.edges])
    radio = 1. / peak[n+s.edges:]
    result = np.empty((AP, B), dtype=np.float64)
    for b, (start, stop) in enumerate(zip(FIRST[:-1], FIRST[1:])):
        # A path is the engine's fixed set of directed hops. Stage input
        # travels between the previous host and the newly chosen one.
        dist = cpu[start] + s.mb[start] * wire[s.entry]
        for i in range(start+1, stop):
            dist = (dist[:, :, None] + s.mb[i] * wire[None, :, :]).min(axis=1) + cpu[i]
        returned = (dist + s.mb[M+b] * wire[:, s.entry].T).min(axis=1)
        result[:, b] = returned + radio * (s.mb[start] + s.mb[M+b])
    return result


def lower(s, history, digest=None, *, density=1., tape=None):
    """Return seconds/request using complete cold-start history and exact input tape.

    Pass the original tape=(cdf, caps) if it was supplied to World, otherwise
    the original density. Every hop and CPU stage of request k is scaled by
    the same positive factor, so this commutes with the per-request minimum.
    The minimum relaxes every executable host sequence. Actual resource
    sharing and time-varying supply can only increase the corresponding cost.
    """
    cdf, caps = s.exogenous(len(history), density=density) if tape is None else tape
    mass = request_mass(s, history, cdf, digest)
    caps = np.asarray(caps)
    if (caps.shape != (len(history), s.n+s.edges+AP) or not np.isfinite(caps).all()
            or (caps <= 0).any()):
        raise ValueError("invalid supply tape")
    count = int(np.sum(history, dtype=np.int64))
    if not count:
        raise ValueError("empty request population")
    return float(np.sum(unit_seconds(s, caps.max(axis=0))*mass) / count)
