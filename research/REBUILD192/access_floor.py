"""Optimistic access work bound, independent of D/S/T, for recorded 192 carry streams.

From the checkout root:
python -B -m research.REBUILD192.access_floor --run active_joint_b --systems 800 801 802 803

Each request must transmit its input and response on the same AP. Relax the
response release time to birth, let that AP work whenever possible and remove
all CPU, route and activation requirements. Its unserved Mbit W is at most
the work still owed by real requests. W / largest possible Mbit per request
bounds their number from below. Sum across disjoint APs and integrate through
natural settlement. The result bounds total end-to-end latency, not just time
charged to the radio. Input alone supplies a second, weaker diagnostic. These
bounds overlap and must not be added to one another or to CPU/route delays.
"""
import argparse
import ctypes as ct
from dataclasses import replace
from hashlib import sha256
import json
import os
from pathlib import Path
import shutil
import subprocess

import numpy as np
from simulation import catalog192 as catalog


ROOT = Path(__file__).resolve().parents[2]
RUNS = ROOT / "runs/results/REBUILD192"
OUT = RUNS / "access_floor"
F, AP, B = 900, 32, 8
# 192-C only lifts the unchanged duty constant and adds the opt-in provision()
# function. No 192-B trace may use it, even on a newer checkout.
CATALOG_B = "0882ca855f1be1a1e8439271b27ab8cea2a0d0306017d4999d9aafb02b76597b"
CATALOG_C = "f69d6545ee8d639e74194a441819dc151f7143ae7b1637e574659b34fcb6630c"

# Independent replay of the external Poisson clock only. Compiled locally to
# preserve the engine's log/rounding and the sequential arrival fingerprint.
SOURCE = r"""
#include <math.h>
#include <stdint.h>
#ifdef _WIN32
#define API extern "C" __declspec(dllexport)
#else
#define API extern "C"
#endif
using U = uint64_t;
static U mix(U x) {
    x=(x^(x>>30))*0xbf58476d1ce4e5b9ULL;
    x=(x^(x>>27))*0x94d049bb133111ebULL;
    return x^(x>>31);
}
static double uniform(U x) { return ((mix(x)>>12)+0.5)*0x1p-52; }

struct Access {
    long double debt[2]{}, integral[2]{};
    double last=0;
    void serve(double t, double rate) {
        for (int k=0;k<2;k++) {
            long double w=debt[k], dt=t-last;
            long double rem=w>dt*rate?w-dt*rate:0;
            integral[k]+=(w+rem)*(w-rem)/(2*rate);
            debt[k]=rem;
        }
        last=t;
    }
};

API U replay(U key, int frames, const double* cdf, const double* rate,
             const double* bits, int64_t* by_ap, double* stats) {
    U fingerprint=0, ordinal=0;
    Access ap[32];
    for (int f=0;f<frames;f++) {
        double t=f*900., end=t+900.;
        U state=key^mix(U(f)+31);
        while (cdf[255]>0) {
            state+=0x9e3779b97f4a7c15ULL;
            t-=log(uniform(state))/cdf[255];
            if (t>=end) break;
            state+=0x9e3779b97f4a7c15ULL;
            double u=cdf[255]*uniform(state);
            int mark=0;
            for (int bit=128;bit;bit/=2)
                if (u>=cdf[mark+bit-1]) mark+=bit;
            ++by_ap[mark];
            fingerprint=mix(fingerprint^mix(ordinal+mark)^mix(U(t*1e6)));
            double factor=.5+uniform(key^mix(ordinal+877));
            ++ordinal;
            int a=mark/8;
            ap[a].serve(t,rate[a]);
            for (int k=0;k<2;k++) {
                double work=factor*bits[(mark%8)*2+k];
                ap[a].debt[k]+=work;
                stats[a*6+k*3]+=work;
            }
        }
        for (int a=0;a<32;a++) {
            ap[a].serve(end,rate[a]);
            for (int k=0;k<2;k++) {
                double* out=stats+a*6+k*3;
                long double w=ap[a].debt[k];
                out[1]=w;
                out[2]=ap[a].integral[k];
                if (f==frames-1) out[2]+=w*w/(2*rate[a]);
                ap[a].integral[k]=0;
            }
        }
        cdf+=256; rate+=32; by_ap+=256; stats+=192;
    }
    return fingerprint;
}
"""


def check(ok, reason):
    if not ok:
        raise ValueError(reason)


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


def build():
    zig = RUNS.parent / "REBUILD173/toolchain/ziglang/zig.exe"
    compiler = [str(zig), "c++"] if zig.exists() else [os.getenv("CXX") or shutil.which("g++")]
    flags = ["-std=c++17", "-shared", "-O3"]
    if os.name != "nt":
        flags.append("-fPIC")
    version = subprocess.check_output(compiler + ["--version"])
    token = sha256(SOURCE.encode() + version + str(flags).encode()).hexdigest()[:16]
    folder = OUT / ("build_" + token)
    folder.mkdir(parents=True, exist_ok=True)
    source = folder / "replay.cpp"
    dll = folder / ("replay.dll" if os.name == "nt" else "replay.so")
    stamp = folder / "fingerprint"
    if not stamp.exists():
        source.write_bytes(SOURCE.encode())
        env = dict(os.environ, ZIG_GLOBAL_CACHE_DIR=str(folder / "global"),
                   ZIG_LOCAL_CACHE_DIR=str(folder / "local"), TEMP=str(folder), TMP=str(folder))
        subprocess.run(compiler + flags + [str(source), "-o", str(dll)],
                       cwd=folder, check=True, env=env)
        stamp.write_text(digest(dll), encoding="ascii")
    check(source.read_bytes() == SOURCE.encode() and stamp.read_text() == digest(dll), "stale replay binary")
    fn = ct.CDLL(str(dll)).replay
    fn.argtypes = [ct.c_uint64, ct.c_int] + [ct.c_void_p] * 5
    fn.restype = ct.c_uint64
    return fn, token


def manifest(folder):
    run = read(folder / "run.json")
    argv, rev = run["argv"], run["revision"]
    check(argv[1:3] == ["study192", "carry"] and argv[argv.index("--run")+1] == folder.name,
          "expected a recorded carry run")
    check(len(rev) == 40 and all(c in "0123456789abcdef" for c in rev), "invalid revision")
    for name, code in run["hashes"].items():
        check(Path(name).name == name, "invalid source path")
        parent = ("simulation" if name in ("catalog192.py", "world192.py") else
                  "training" if name.endswith(".py") else "simulation/edge192")
        data = subprocess.check_output(["git", "show", f"{rev}:{parent}/{name}"], cwd=ROOT)
        lf = data.replace(b"\r\n", b"\n")
        check(code in (sha256(lf).hexdigest(), sha256(lf.replace(b"\n", b"\r\n")).hexdigest()),
              f"run source not verified at {rev}: {name}")
    now, old = digest(Path(catalog.__file__)), run["hashes"]["catalog192.py"]
    check(old == now or (old == CATALOG_B and now == CATALOG_C and "--planned" not in argv),
          "use a checkout matching the recorded exogenous generator")
    return run


def audit(folder, run, index, replay):
    argv = run["argv"]
    def arg(key, default):
        return argv[argv.index(key)+1] if key in argv else default
    start = int(arg("--start", 0))
    check(start <= index < start + int(arg("--systems", 8)), "system outside manifest")
    mode = arg("--mode", "joint")
    tag = f"{index:04d}_{mode}_0"
    record, tape = folder / (tag+".json"), folder / (tag+".npz")
    info = read(record)
    frames = 8 * int(arg("--steps", 1))
    s = replace(catalog.draw("physics", index), sessions="--sessions" in argv)
    if "--planned" in argv:
        s = catalog.provision(s)
    check(info["index"] == index and info["tag"] == tag and info["mode"] == mode
          and info["nodes"] == s.n and info["steps"]*8 == frames, "wrong system")
    with np.load(tape, allow_pickle=False) as z:
        history, rows, ap = z["by_ap"], z["records"], z["resources"][-AP:]
        n = int(history.sum())
        check(n > 0 and n == info["requests"] == rows[:, 1].sum() == z["hist"].sum()
              and rows[-1, 23] == 0 and rows[-1, 19] >= F*frames, "not settled")
        np.testing.assert_allclose([rows[:, 2].sum(), rows[:, 3].sum(), rows[-1, 20],
                                    rows[-1, 21], rows[-1, 22], info["delay"] * n],
                                   info["total"], rtol=1e-8)
        np.testing.assert_array_equal(rows[:, 18], np.arange(1, frames+1)*F)
    cdf, capacity = s.exogenous(frames, density=float(arg("--density", 1)))
    radio = np.ascontiguousarray(capacity[:, -AP:])
    inp = s.mb[catalog.FIRST[:-1]]
    bits = np.stack((inp, inp + s.mb[catalog.M:]), axis=1)
    counts = np.zeros((frames, AP, B), np.int64)
    stats = np.zeros((frames, AP, 2, 3))
    check(cdf.shape == (frames, AP*B) and radio.shape == (frames, AP)
          and bits.shape == (B, 2) and np.all(radio > 0)
          and all(x.flags.c_contiguous and x.dtype == np.float64 for x in (cdf, radio, bits)),
          "incompatible replay geometry")
    actual = replay(catalog.key("physics", index, "arrival"), frames,
                    *(x.ctypes.data for x in (cdf, radio, bits, counts, stats)))
    check(actual == info["hash"], f"arrival hash mismatch in {tag}")
    np.testing.assert_array_equal(counts, history)
    np.testing.assert_array_equal(counts.sum((1, 2)), rows[:, 0])
    np.testing.assert_array_equal(2 * counts.sum((0, 2)), ap[:, 0])
    observed = stats[:, :, 1, 0].sum(0)
    np.testing.assert_allclose(observed, ap[:, 1], rtol=1e-9, atol=1e-8)
    result = dict(index=index, requests=n, arrival_hash=actual, frames=frames,
                  record_sha256=digest(record), trace_sha256=digest(tape),
                  max_work_error_mbit=float(abs(observed-ap[:, 1]).max()),
                  actual_delay_s=info["delay"], actual_radio_s=float(ap[:, 2].sum()/n),
                  actual_peak_boundary=info["backlog"])
    for k, name in enumerate(("input", "input_plus_response")):
        limit = 1.5 * bits[:, k].max()
        ratio = stats[:, :, k, 0] / (F*radio)
        boundary = stats[:, :, k, 1] / limit
        mean = stats[:, :, k, 2].sum(0) / (n*limit)
        peak = boundary.sum(1).argmax()
        check(mean.sum() <= info["delay"] + 1e-8, "invalid floor")
        check(np.all(boundary.sum(1) <= rows[:, 4] + 1e-7), "boundary floor exceeds recorded count")
        result[name] = dict(max_request_mbit=float(limit), floor_s=float(mean.sum()),
                            peak_boundary_lower=float(boundary[peak].sum()), peak_frame=int(peak),
                            aps=[dict(ap=i, floor_s=float(mean[i]), overloaded_frames=int((ratio[:, i]>1).sum()),
                                      max_offered_ratio=float(ratio[:, i].max()),
                                      max_ratio_frame=int(ratio[:, i].argmax()),
                                      peak_boundary_lower=float(boundary[:, i].max()),
                                      peak_frame=int(boundary[:, i].argmax())) for i in range(AP)])
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", required=True, help="existing carry directory name under runs/results/REBUILD192")
    parser.add_argument("--systems", type=int, required=True, nargs="+")
    parser.add_argument("--tag", default="audit", help="unique output label for repeats")
    args = parser.parse_args()
    check(args.run.isidentifier() and args.tag.isidentifier() and
          len(args.systems) == len(set(args.systems)), "invalid inputs")
    folder = RUNS / args.run
    run = manifest(folder)
    replay, token = build()
    for index in args.systems:
        row = audit(folder, run, index, replay)
        row.update(run=args.run, run_revision=run["revision"], manifest_sha256=digest(folder/"run.json"),
                   script_sha256=digest(Path(__file__)), generator_sha256=digest(Path(catalog.__file__)),
                   replay_build=token)
        path = OUT / f"{args.run}_{index:04d}_{args.tag}.json"
        with path.open("x", encoding="utf8") as f:
            json.dump(row, f, indent=2, allow_nan=False)
        b = row["input_plus_response"]
        print(index, row["requests"], "actual", row["actual_delay_s"], "floor", b["floor_s"],
              "peak lower", b["peak_boundary_lower"], "file", path, flush=True)


if __name__ == "__main__":
    main()
