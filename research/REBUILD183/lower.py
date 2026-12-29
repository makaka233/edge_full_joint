"""REBUILD183B, offline lower bound on the three held-out 168-period streams.

python -B research/REBUILD183/lower.py
python -B research/REBUILD183/lower.py --source main_G1_2048

No policy is loaded, no actions are drawn and no request is sent to a
scheduler. Cold-start clocks and hardware come from the frozen neutral DLL.
The offline generator emits counts and resource frames, never Actor inputs.
The cached results can later be paired without recompiling any native code.
"""
import argparse
import ctypes as ct
import hashlib
import json
import math
import os
from pathlib import Path
import re
import subprocess
import sys
from tempfile import TemporaryDirectory
from time import monotonic

if __name__ == "__main__":
    for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ[name] = "1"

import numpy as np

PROJECT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT))
from training import bound180, bound181, bound182
from training.flow183 import ROOT, World, digest

SEEDS = [183921, 183922, 183923]
MODE = 7
PERIODS = 168
OUT = ROOT / "LB_main"
CACHE = OUT / "replay.json"
DLL = ROOT / "agentd183_a066382d5f262638.dll"
DLL_SHA = "a6e90e2715f1bf0a0c90b90c8993ce7a34283ee13641ea4faf721f425a0fae7c"
NATIVE = PROJECT / "simulation" / "native"
MARGIN = bound180.MARGIN
sha = bound180.sha


GENERATOR = r"""
#include <cstdint>
#include <cstring>
#include <iomanip>
#include <iostream>
#include <string>
#include "resource_profile.hpp"
#if !defined(AGENTD183) || defined(AGENTD183_P3) || !defined(AGENTD181_FINITE) || !defined(REBUILD51_OPEN)
#error Expected neutral REBUILD183B finite open arrivals
#endif
template<class T> void fields(const T& a) {
    for (const auto& x:a) std::cout << ' ' << x;
}
int main(int argc, char** argv) {
    if (argc != 2) return 2;
    const auto seed=std::stoull(argv[1]);
    resource30::Profile profile;
    profile.change181_mode=7;
    profile.reset(seed);
    demand::Generator generator(seed);
    std::uint64_t fingerprint=14695981039346656037ULL;
    std::cout << std::setprecision(17);
    for (int j=0;j<168;++j) {
        const double end=7200.*(j+1);
        std::uint64_t counts[2][32][8]={};
        generator.until(end,[&](const demand::Arrival& a) {
            int access=a.source.access, service=a.service;
            change181::remap(seed,a.time,int(a.source.id),access,service);
            std::uint64_t bits;
            std::memcpy(&bits,&a.time,sizeof(bits));
            fingerprint=(fingerprint^bits)*1099511628211ULL;
            fingerprint=(fingerprint^std::uint64_t(a.source.id*256+access*8+service))*1099511628211ULL;
            ++counts[a.time>=end-900.][access][service];
        });
        std::cout << fingerprint;
        const auto& f=profile.frames.back();
        fields(f.cpu); fields(profile.ram); fields(profile.ssd);
        fields(f.alpha); fields(f.beta); fields(f.work); fields(f.input);
        for (const auto& bin:counts) for (const auto& area:bin) fields(area);
        std::cout << '\n';
        if (j+1<168) profile.advance();
    }
}
"""


def read(path):
    return json.loads(path.read_text("utf8"))


def pin_worker():
    # Apply only to this offline tool and the generator it spawns.
    if os.name == "nt":
        kernel = ct.WinDLL("kernel32", use_last_error=True)
        kernel.GetCurrentProcess.restype = ct.c_void_p
        handle = ct.c_void_p(kernel.GetCurrentProcess())
        allowed, system = ct.c_size_t(), ct.c_size_t()
        if not kernel.GetProcessAffinityMask(handle, ct.byref(allowed), ct.byref(system)):
            raise ct.WinError(ct.get_last_error())
        mask = allowed.value
        if not mask or not kernel.SetProcessAffinityMask(handle, ct.c_size_t(mask & -mask)):
            raise ct.WinError(ct.get_last_error())
    elif hasattr(os, "sched_getaffinity"):
        os.sched_setaffinity(0, {min(os.sched_getaffinity(0))})


def manifest():
    info = read(DLL.with_suffix(".json"))
    if (sha(DLL) != DLL_SHA or info["sha256"] != DLL_SHA
            or "-DAGENTD183" not in info["flags"] or "-DAGENTD183_P3" in info["flags"]):
        raise ValueError("expected the frozen neutral REBUILD183B DLL")
    return info


def compile_generator(work, info):
    # Snapshot only the manifest's original headers into the private build
    # directory. Reject drift before executing the independent generator.
    for name, expected in info["sources"].items():
        raw = (NATIVE/name).read_bytes()
        if hashlib.sha256(raw).hexdigest() != expected:
            raise ValueError(f"native source differs from the original DLL: {name}")
        if name.endswith(".hpp"):
            (work/name).write_bytes(raw)
    src = work / "source.cpp"
    src.write_text(GENERATOR, encoding="utf8")
    exe = work / "source.exe"
    env = dict(os.environ, ZIG_GLOBAL_CACHE_DIR=str(work/"cache"), ZIG_LOCAL_CACHE_DIR=str(work/"local"),
               TEMP=str(work), TMP=str(work), TMPDIR=str(work))
    compiler = info["compiler"]
    flags = [f for f in info["flags"] if f not in ("-shared", "-fPIC")]
    version = subprocess.check_output([*compiler, "--version"], cwd=work, env=env, text=True)
    if version != info["version"]:
        raise ValueError("different native compiler")
    subprocess.run([*compiler, *flags, str(src), "-o", str(exe)], env=env, cwd=work, check=True)
    return exe, dict(compiler=compiler, version=version, flags=flags, generator_sha256=sha(src),
                     executable_sha256=sha(exe))


def frames(raw, state):
    lines = raw.decode("ascii").splitlines()
    if len(lines) != PERIODS:
        raise ValueError("missing resource frames")
    stages = state["stages"].copy()
    factor = state["factor"]
    intermediate = np.flatnonzero(stages[:, 1]+1 < stages[:, 2])
    for j, line in enumerate(lines):
        fp, values = line.split(maxsplit=1)
        a = np.fromstring(values, sep=" ")
        if not np.isfinite(a).all() or a.size != 156 + 2*32*8:
            raise ValueError("malformed physical frame")
        nodes, alpha, beta, work, inputs, n = np.split(a, [96, 104, 112, 134, 156])
        nodes = nodes.reshape(3, 32).T
        stages[:, 3], stages[:, 4] = work, inputs
        stages[intermediate, 5] = inputs[intermediate+1]
        if (np.any(nodes[:, 0] < .5) or np.any(n < 0) or np.any(n != np.rint(n))
                or not np.array_equal(nodes[:, 1:], state["nodes"][:, 1:])):
            raise ValueError("invalid capacity or exogenous counts")
        fingerprint = digest(nodes, stages, alpha, beta, factor, state["kernel"], state["hardware"])
        if j == 0:
            for key, original in (("nodes", nodes), ("stages", stages), ("alpha", alpha), ("beta", beta)):
                np.testing.assert_array_equal(original, state[key])
        # Some 183B nodes have capacity below 1. The inherited relaxed()
        # routine validates CPU >= 1. Double BOTH work and capacity in binary
        # before division. This changes units exactly, without rounding up CPU.
        execution = work[:, None]*factor
        yield dict(fingerprint=int(fp), frame=fingerprint, cpu=nodes[:, 0], input=inputs,
                   work=2.*execution, counts=n.reshape(2, 32, 8).astype(np.int64))


def replay(exe, seed):
    started = monotonic()
    # Read the actual network paths, random RAM/SSD, service chains, opaque
    # IDs and audit-only factors from the original binary, before any action.
    with World(DLL, seed, PERIODS, mode=MODE) as world:
        state = world.observe()
        network, hardware, ids = world.network_digest, world.factor_digest, world.ids_digest
    stages, limits, factor = state["stages"], state["nodes"][:, 1:], state["factor"]
    links, routes = state["links"], state["routes"]
    if (not np.isin(factor, [.0625, .375, 1.]).all()
            or any(np.any((factor == f).sum(1) != 8) for f in (.0625, .375))
            or not np.isin(routes, [0., 1.]).all() or np.any(links[:, 2] <= 0)):
        raise ValueError("unexpected hardware or network")
    travel, hops = (routes/links[:, 2]).sum(2), routes.sum(2)
    chains = [np.flatnonzero(stages[:, 0] == k) for k in range(8)]
    if any(not len(c) or not np.array_equal(stages[c, 1], np.arange(len(c)))
           or not np.all(stages[c, 2] == len(c)) for c in chains):
        raise ValueError("service chain order")
    feasible = (limits >= stages[:, None, 6:8]).all(2)
    raw = subprocess.check_output([str(exe), str(seed)], cwd=exe.parent)
    data = list(frames(raw, state))
    inputs = hashlib.sha256()
    rows, arrived, rho = [], 0, 0.
    first = [c[0] for c in chains]
    for j, frame in enumerate(data):
        counts, cap = frame["counts"], frame["cpu"]
        arrived += int(counts.sum())
        draw = int(np.random.SeedSequence([183, seed, j, 3]).generate_state(1)[0])
        fp, frame_id = frame["fingerprint"], frame["frame"]
        inputs.update(f"{seed} {MODE} {j} {draw} {fp} {arrived} {frame_id} {network} {hardware}\n".encode())
        radio = np.maximum(0., frame["input"][first]/300. - MARGIN)
        # D < T permits at most the current frame (first 6300s, T=900)
        # or current and next frame (last 900s, T=7200). After the final
        # boundary rates are frozen. Otherwise D >= max(T, actual radio)
        # >= K + (1-rho)*radio for rho >= K/T. K is the non-radio DP.
        last = j+1 == PERIODS
        peak = cap if last else np.maximum(cap, data[j+1]["cpu"])
        downstream = 0.
        for n, speed, threshold in zip(counts, (cap, peak), (900., 7200.)):
            costs = bound180.relaxed(frame, 2.*speed, chains, feasible, travel, hops)
            if (costs + radio).max() >= threshold:
                raise ArithmeticError("short-request rate envelope exceeded")
            if not last:
                rho = max(rho, float(costs.max()/threshold))
            downstream += float((n * costs).sum())
        rows.append(dict(index=j, draw=draw, arrived=arrived, fingerprint=fp, frame=frame_id,
                         cpu_capacity=float(cap.sum()), cpu_min=float(cap.min()),
                         counts=counts.tolist(), by_service=counts.sum((0, 1)).tolist(),
                         downstream_s=downstream, min_radio_s=float((counts*radio).sum())))
    downstream = math.fsum(r["downstream_s"] for r in rows)
    radio = math.fsum(r["min_radio_s"] for r in rows)
    return dict(seed=seed, periods=PERIODS, mode=MODE, arrived=arrived, network=network, factor=hardware,
                ids=ids, inputs=inputs.hexdigest(), replay_sha256=hashlib.sha256(raw).hexdigest(),
                placement_limits=digest(limits), bandwidth=digest(links[:, 2]), rho=rho,
                downstream_s=downstream, min_radio_s=radio, lower_s=downstream+radio,
                lower_mean_s=(downstream+radio)/arrived, rows=rows, seconds=monotonic()-started)


def prepare(info, existing):
    identity = dict(mode=MODE, seeds=SEEDS, periods=PERIODS, dll=DLL.name, dll_sha256=DLL_SHA,
                    sources=info["sources"], visit_margin_s=MARGIN, code_sha256=sha(Path(__file__)),
                    dependencies={m.__name__:sha(Path(m.__file__)) for m in (bound180, bound181, bound182)})
    if CACHE.is_file():
        cache = read(CACHE)
        if (not cache["complete"] or any(cache.get(k) != v for k, v in identity.items())
                or [b["seed"] for b in cache["bounds"]] != SEEDS):
            raise ValueError("invalid or mismatched lower-bound cache")
        return cache
    if existing:
        raise FileNotFoundError("run lower.py without --source to build the original replay first")
    started = monotonic()
    OUT.mkdir(exist_ok=True)
    with TemporaryDirectory(dir=OUT) as folder:
        exe, build = compile_generator(Path(folder), info)
        bounds = []
        for seed in SEEDS:
            result = replay(exe, seed)
            print(seed, result["arrived"], result["lower_mean_s"], result["inputs"], flush=True)
            bounds.append(result)
    n = sum(b["arrived"] for b in bounds)
    aggregate = dict(arrived=n, lower_mean_s=math.fsum(b["lower_s"] for b in bounds)/n)
    cache = dict(**identity, complete=True, build=build, bounds=bounds, aggregate=aggregate,
                 generation_s=monotonic()-started)
    bound181.publish(CACHE, cache)
    return cache


def match(cache, name):
    if not re.fullmatch(r"[A-Za-z0-9_]+", name) or (ROOT/name).resolve().parent != ROOT.resolve():
        raise ValueError("invalid evaluation directory")
    folder = ROOT/name
    doc = read(folder/"summary.json")
    cfg = doc["config"]
    if (not doc["complete"] or cfg["command"] != "evaluate183" or cfg["run"] != name
            or cfg["seeds"] != SEEDS or cfg["periods"] != PERIODS or cfg["modes"] != [MODE]
            or doc["dll"] != DLL.name or doc["dll_sha256"] != DLL_SHA or doc["native"] != cache["sources"]
            or sorted(r["seed"] for r in doc["flows"]) != SEEDS):
        raise ValueError(f"different physical setup for {name}")
    paired = []
    for b in cache["bounds"]:
        flow = next(r for r in doc["flows"] if r["seed"] == b["seed"] and r["mode"] == MODE)
        r = bound182.compare(folder, flow, b)
        for line in (folder/r["log"]).read_text("utf8").splitlines():
            row = json.loads(line)
            if digest(np.asarray(row["stage_kernel"], np.int64), np.asarray(row["host_model"], np.int64)) != b["ids"]:
                raise ValueError(f"hardware ID mismatch for {name}")
        paired.append(r)
    n = sum(r["arrived"] for r in paired)
    cost, lower = (math.fsum(r[k] for r in paired) for k in ("request_s", "lower_s"))
    return dict(run=name, source=cfg["source"], step=cfg["step"], weight=doc["weight"],
                summary_sha256=sha(folder/"summary.json"), arrived=n, mean_s=cost/n,
                lower_mean_s=lower/n, savings_ceiling_mean_s=(cost-lower)/n), paired


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source", nargs="+", default=[], help="completed evaluation directories under REBUILD183")
    args = p.parse_args()
    if len(set(args.source)) != len(args.source):
        p.error("duplicate evaluation")
    pin_worker()
    cache = prepare(manifest(), bool(args.source))
    report = dict(complete=True, dll=DLL.name, dll_sha256=DLL_SHA, replay_sha256=sha(CACHE),
                  seeds=SEEDS, periods=PERIODS, independent=cache["aggregate"], panels=[], paired=[],
                  interpretation="A relaxation drops contention, shared placement constraints and uniform "
                                 "dispatch. A paired bound uses verified observed radio residence. The gap "
                                 "is an upper bound on possible savings, with no claim of attainability.")
    radios = {}
    for name in args.source:
        panel, rows = match(cache, name)
        for row in rows:
            if not math.isclose(radios.setdefault(row["seed"], row["access_s"]), row["access_s"],
                                rel_tol=2.e-8, abs_tol=1.e-5):
                raise ValueError("radio cost changed between policies")
        report["panels"].append(panel)
        report["paired"].extend(rows)
    output = OUT/("matched_"+"_".join(args.source)+".json" if args.source else "bound.json")
    if output.exists():
        if read(output) != report:
            raise FileExistsError(f"preserving conflicting evidence {output}")
    else:
        bound181.publish(output, report)
    print(output, report["independent"], report["panels"], flush=True)


if __name__ == "__main__":
    main()
