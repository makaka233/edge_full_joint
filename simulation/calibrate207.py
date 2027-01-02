"""Local synthetic FP32 operator timings for REBUILD207. Run from the project root."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
import time
from datetime import datetime, timezone

import numpy as np


ROOT = Path("runs/results/REBUILD207/transactions")
ROWS = (2048, 3072, 4096)
WIDTHS = (512, 768, 1024)
FANOUTS = (2, 4, 8)
TABLE_ROWS = 16384
WARMUPS = 2


def environment():
    model = platform.processor()
    if sys.platform == "win32":
        import winreg
        with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE,
                            r"HARDWARE\DESCRIPTION\System\CentralProcessor\0") as key:
            model = winreg.QueryValueEx(key, "ProcessorNameString")[0]
    blas = np.__config__.show(mode="dicts")["Build Dependencies"]["blas"]
    return dict(cpu=model, logical_cpus=os.cpu_count(), os=platform.platform(),
                python=sys.version, numpy=np.__version__,
                blas={k: blas.get(k) for k in ("name", "version", "openblas configuration")},
                thread_env={k: os.getenv(k) for k in
                            ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS")},
                clock=str(time.get_clock_info("perf_counter")))


def peak_rss_bytes():
    if sys.platform != "win32":
        import resource
        rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        return int(rss) * (1 if sys.platform == "darwin" else 1024)
    import ctypes as c
    # PROCESS_MEMORY_COUNTERS, including the OS-recorded peak working set.
    class Counters(c.Structure):
        _fields_ = [("cb", c.c_uint32), ("faults", c.c_uint32),
                    ("peak", c.c_size_t), ("other", c.c_size_t * 7)]
    mem = Counters()
    mem.cb = c.sizeof(mem)
    get = c.windll.psapi.GetProcessMemoryInfo
    get.argtypes = [c.c_void_p, c.POINTER(Counters), c.c_uint32]
    if not get(c.c_void_p(-1), c.byref(mem), mem.cb):
        raise c.WinError()
    return int(mem.peak)


def summarize(samples, n, d, op, fanout=0, flops=0):
    seconds = np.asarray(samples, dtype=np.float64) / 1e9
    p10, median, p90 = np.percentile(seconds, [10, 50, 90])
    result = dict(op=op, rows=n, width=d, ns=samples, median_s=median,
                  p10_s=p10, p90_s=p90, mad_s=np.median(abs(seconds-median)),
                  s_per_input_row=median/n)
    if fanout:
        payload = 4 * n * d * fanout
        result.update(table_bytes=4*TABLE_ROWS*d, fanout=fanout, logical_fetch_bytes=payload,
                      s_per_vector=median/(n*fanout), s_per_logical_fetch_byte=median/payload)
    if flops:
        result.update(gemm_flops=flops, effective_gflops_s=flops/median/1e9)
    return result


def shape_case(seed, n, d, repeat):
    """Rotate operator order within a shape, but do not time setup or validation."""
    rng = np.random.default_rng([seed, n, d])
    def matrix(rows, cols):
        return rng.standard_normal((rows, cols), dtype=np.float32)

    table = matrix(TABLE_ROWS, d)
    query = matrix(n, d)
    packed = matrix(d, 3*d)
    up, down = matrix(d, 2*d), matrix(2*d, d)
    qkv, hidden, ffn = (np.empty((n, k*d), np.float32) for k in (3, 2, 1))
    storage = np.empty((n*max(FANOUTS), d), np.float32)
    scores = np.empty(n*max(FANOUTS), np.float32)
    winners = np.empty(n, np.intp)

    def project():
        np.matmul(query, packed, out=qkv)

    def feed_forward():
        np.matmul(query, up, out=hidden)
        np.maximum(hidden, 0, out=hidden)
        np.matmul(hidden, down, out=ffn)

    def gather():
        np.take(table, ids[1], axis=0, out=storage[:n], mode="clip")

    def scan(f):
        candidates = storage[:n*f].reshape(n, f, d)
        dots = scores[:n*f].reshape(n, f)
        np.take(table, ids[f], axis=0, out=candidates, mode="clip")
        np.einsum("nfd,nd->nf", candidates, query, out=dots, optimize=False)
        np.argmax(dots, axis=1, out=winners)

    jobs = [(project, "qkv", 0, 6*n*d*d), (feed_forward, "ffn", 0, 8*n*d*d),
            (gather, "gather", 1, 0)]
    jobs.extend((lambda f=f: scan(f), "scan_dot_argmax", f, 0) for f in FANOUTS)
    samples = [[] for _ in jobs]
    for trial in range(repeat + WARMUPS):
        ids = {f: rng.integers(TABLE_ROWS, size=n if f == 1 else (n, f), dtype=np.intp)
               for f in (1, *FANOUTS)}
        for j in rng.permutation(len(jobs)):
            run, op, fanout, _ = jobs[j]
            start = time.perf_counter_ns()
            run()
            elapsed = time.perf_counter_ns() - start
            if trial >= WARMUPS:
                samples[j].append(elapsed)
            if trial == 0:
                if op == "gather":
                    np.testing.assert_array_equal(storage[:n], table[ids[1]])
                elif op == "scan_dot_argmax":
                    exact = table[ids[fanout][0]].astype(float) @ query[0].astype(float)
                    np.testing.assert_allclose(scores[:fanout], exact, atol=2e-4)
                    assert winners[0] == exact.argmax()
                elif op == "qkv":
                    reference = query[0].astype(float) @ packed[:, :8].astype(float)
                    np.testing.assert_allclose(qkv[0, :8], reference, atol=2e-4)
                elif op == "ffn":
                    reference = np.maximum(query[0].astype(float) @ up.astype(float), 0)
                    reference = reference @ down[:, :8].astype(float)
                    np.testing.assert_allclose(ffn[0, :8], reference, atol=.02)
    return [summarize(t, n, d, op, f, flops)
            for t, (_, op, f, flops) in zip(samples, jobs)]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=20711)
    parser.add_argument("--repeat", type=int, default=9)
    parser.add_argument("--run", type=int, default=1)
    args = parser.parse_args()
    if args.seed < 0 or args.repeat < 3 or args.run < 1:
        parser.error("require seed >= 0, repeat >= 3, run >= 1")
    ROOT.mkdir(parents=True, exist_ok=True)
    path = ROOT / f"transactions_seed{args.seed}_run{args.run}.json"
    if path.exists():
        parser.error(f"{path} exists, choose a new --run number")
    cases = [(n, d) for n in ROWS for d in WIDTHS]
    np.random.default_rng(args.seed).shuffle(cases)
    results = dict(
        scope="Synthetic local FP32 operator timings. No target edge fleet or application measurements.",
        command=f"python -m simulation.calibrate207 --seed {args.seed} --repeat {args.repeat} --run {args.run}",
        utc_start=datetime.now(timezone.utc).isoformat(),
        git_head=subprocess.check_output(["git","rev-parse","HEAD"], text=True).strip(),
        script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        environment=environment(), seed=args.seed, warmups=WARMUPS, repeat=args.repeat,
        table_rows=TABLE_ROWS, dtype="float32", case_order=cases,
        design=[
            "Uniform independent row indices with replacement from one in-memory table per shape.",
            "A new set of indices and shuffled operator order per trial. Constant queries and weights per shape.",
            "Timing includes calls and writes to preallocated outputs. Excludes allocation, input generation and checks.",
            "QKV is one packed d by 3d projection. FFN is d to 2d, ReLU, 2d to d. No attention or bias.",
            "Gather copies vectors with np.take. Scan includes batched gather, grouped dots and top-1 selection.",
            "Logical fetch bytes count 4*n*width*fanout including repeated IDs, not measured DRAM traffic.",
            "GEMM work counts two FLOPs per multiply-add. FFN timing also includes ReLU.",
            "Operator timings overlap in scope. Do not add gather to scan or charge matrix traffic twice.",
            "Peak working set is process wide. Cache residency, BLAS threads and other machine load may vary."
        ], measurements=[])
    for n, d in cases:
        results["measurements"].extend(shape_case(args.seed, n, d, args.repeat))
    results.update(utc_end=datetime.now(timezone.utc).isoformat(), peak_rss_bytes=peak_rss_bytes())
    with path.open("x", encoding="utf-8") as file:
        json.dump(results, file, allow_nan=False, indent=2)
    print(path, len(results["measurements"]), "measurements", results["peak_rss_bytes"], "peak bytes")


if __name__ == "__main__":
    main()
