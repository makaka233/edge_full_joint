"""Offline lower bounds for cold, naturally settled REBUILD180 evaluation flows.

Example: python -B -m training.bound180 --run LB --seeds 180901 180902 --periods 168

Replay only the open arrival generator and resource frames. A backward shortest
path relaxes shared placement, routing decisions and queue competition. No
Actor, placement labels, checkpoint, or training data are read. Optional
comparisons use settled eval180 ledgers after verifying every input boundary.
The gap bounds *possible* savings from above, not the achievable optimum.
"""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import re
import shutil
import struct
import subprocess
import tempfile
from time import monotonic

import numpy as np

from simulation.agentd_env import DEFINES, NATIVE


ROOT = NATIVE.parents[1] / "runs" / "results" / "REBUILD180"
# take_due in virtual_queue.hpp permits 1e-8 seconds or 1e-8 work units.
# All rates exceed 1. Include extra numerical slack per visit for clock error.
MARGIN = 1.e-7

# Directly instantiate the project's C++ generators, without simulating
# scheduling, traffic queues, actions or reward. Only default scenario 0.
GENERATOR = r"""
#include <cstring>
#include <iomanip>
#include <iostream>
#include "resource_profile.hpp"
#ifndef REBUILD51_OPEN
#error Requires open arrivals
#endif
template <class T> void fields(const T& row) {
    for (auto v : row) std::cout << ' ' << +v;
}
int main(int argc, char** argv) {
    if (argc!=3) return 2;
    const uint64_t seed=std::stoull(argv[1]);
    const int periods=std::stoi(argv[2]);
    demand::Generator g(seed);
    resource30::Profile p;
    p.reset(seed);
    uint64_t fp=14695981039346656037ULL;
    std::cout << std::setprecision(17);
    fields(p.ram); fields(p.ssd);
    fields(model::START); fields(model::LEN); fields(model::STAGES);
    fields(model::STAGE_RAM); fields(model::STAGE_SSD);
    for (const auto& row : model::PATH_TIME) fields(row);
    for (const auto& row : model::ROUTE_L) fields(row);
    std::cout << '\n';
    for (int t=0;t<periods;t++) {
        const double end=7200.*(t+1);
        uint64_t n[2][32][8]={};
        g.until(end,[&](const demand::Arrival& a) {
            uint64_t bits;
            std::memcpy(&bits,&a.time,sizeof(bits));
            fp=(fp^bits)*1099511628211ULL;
            fp=(fp^uint64_t(a.source.id*256+a.source.access*8+a.service))*1099511628211ULL;
            ++n[a.time>=end-900.][a.source.access][a.service];
        });
        const auto& f=p.frames.back();
        std::cout << fp;
        fields(f.cpu); fields(f.work); fields(f.input);
        for (const auto& bin : n) for (const auto& row : bin) fields(row);
        std::cout << '\n';
        if (t+1<periods) p.advance();
    }
}
"""


def sha(file):
    return hashlib.sha256(file.read_bytes()).hexdigest()


def build(folder):
    # Use the simulator toolchain and macros. Random distributions and shuffle
    # depend on the compiler's standard library. Check that provenance below.
    zig = "zig.exe" if os.name == "nt" else "zig"
    tool = ROOT.parent / "REBUILD173" / "toolchain" / "ziglang" / zig
    cc = (os.environ.get("CXX") or (str(tool) if tool.is_file() else None)
          or shutil.which("g++") or shutil.which("clang++") or shutil.which(zig))
    if not cc:
        raise RuntimeError("CXX must name the simulator C++17 compiler")
    compiler = [cc] + (["c++"] if Path(cc).name in ("zig", "zig.exe") else [])
    defines = ["AGENTD174", "AGENTD175", *DEFINES, "AGENTD179", "REBUILD160_LATENCY_AUDIT"]
    flags = ["-std=c++17", "-O3", "-DNDEBUG", *("-D" + d for d in defines)]
    if os.name == "nt" and cc.endswith("g++.exe"):
        flags += ["-static-libgcc", "-static-libstdc++"]
    src = folder / "arrivals.cpp"
    exe = folder / ("arrivals.exe" if os.name == "nt" else "arrivals")
    src.write_text(GENERATOR, encoding="utf8")
    env = dict(os.environ, ZIG_GLOBAL_CACHE_DIR=str(folder / "cache"),
               ZIG_LOCAL_CACHE_DIR=str(folder / "local"), TEMP=str(folder),
               TMP=str(folder), TMPDIR=str(folder))
    version = subprocess.check_output([*compiler, "--version"], env=env, text=True)
    subprocess.run([*compiler, *flags, "-I", str(NATIVE), str(src), "-o", str(exe)],
                   env=env, cwd=folder, check=True)
    sources = {p.name: sha(p) for p in sorted(NATIVE.iterdir()) if p.suffix in {".cpp", ".hpp"}}
    return exe, dict(compiler=compiler, flags=flags, version=version, sources=sources,
                     generator_sha256=sha(src), executable_sha256=sha(exe))


def relaxed(frame, cpu, chains, feasible, travel, hops):
    """K[o,s] lower-bounds non-radio delay for service s from access node o.

    A request keeps its arrival frame's work and input even after a boundary.
    Every stage visits each directed link serially, then the CPU. No return hop.
    """
    if (np.any(cpu < 1.) or np.any(frame["work"] <= 0.) or np.any(frame["input"] <= 0.)):
        raise ValueError("Invalid CPU or request work")
    k = np.zeros((32, 8))
    for s, chain in enumerate(chains):
        for i in reversed(chain):
            service = np.maximum(0., frame["work"][i]/cpu - MARGIN)
            wire = np.maximum(0., frame["input"][i]*travel - MARGIN*hops)
            suffix = np.where(feasible[i], service + k[:, s], np.inf)
            k[:, s] = (wire + suffix[None, :]).min(1)
    if not np.isfinite(k).all():
        raise ValueError("No physically possible host")
    return k


def replay(exe, seed, periods):
    """Compute independent bounds on all scored arrivals including the last frame.

    A short request D<T sees one frame if it arrives before the final 900 s
    (T=900), at most two otherwise (T=7200). Use max CPU per node in the
    latter case. Final frame is frozen during settlement. Then D>=K+A where
    A is radio time. For D>=T, D>=max(T,A)>=K+(1-rho)*A if rho>=K/T.
    Also D>=K+input/300 (less tolerance) whenever that sum is <=T.
    """
    t0 = monotonic()
    raw = subprocess.check_output([str(exe), str(seed), str(periods)])
    lines = raw.decode("ascii").splitlines()
    if len(lines) != periods + 1:
        raise ValueError("Truncated demand replay")
    static = np.fromstring(lines[0], sep=" ")
    ram, ssd, starts, lengths, ids, mem, disk, travel, hops = np.split(
        static, [32, 64, 72, 80, 102, 124, 146, 1170])
    travel, hops = travel.reshape(32, 32), hops.reshape(32, 32)
    chains = [ids[int(a):int(a+b)].astype(int) for a, b in zip(starts, lengths)]
    if (not np.isfinite(static).all() or (travel < 0).any() or (hops < 0).any()
            or sorted(np.concatenate(chains)) != list(range(22))):
        raise ValueError("Invalid catalog")
    feasible = (ram >= mem[:, None]) & (ssd >= disk[:, None])
    frames = []
    for line in lines[1:]:
        fp, fields = line.split(maxsplit=1)
        nums = np.fromstring(fields, sep=" ")
        cpu, work, data, counts = np.split(nums, [32, 54, 76])
        if not np.isfinite(nums).all() or (counts < 0).any() or np.any(counts != np.rint(counts)):
            raise ValueError("Invalid frame")
        frames.append(dict(cpu=cpu, work=work, input=data, input_hash=int(fp),
                           counts=counts.reshape(2, 32, 8).astype(np.int64)))
    rows, arrived, rho = [], 0, 0.
    digest = hashlib.sha256()
    for j, f in enumerate(frames):
        n = f["counts"]
        arrived += int(n.sum())
        draw = int(np.random.SeedSequence([178, seed, j]).generate_state(1)[0])
        digest.update(struct.pack("<QQQQ", j, draw, arrived, f["input_hash"]))
        radio = np.maximum(0., f["input"][[c[0] for c in chains]]/300. - MARGIN)
        cap = f["cpu"]
        peak = np.maximum(cap, frames[j+1]["cpu"]) if j+1 < periods else cap
        work_s = 0.
        for counts, rate, limit in zip(n, (cap, peak), (900., 7200.)):
            k = relaxed(f, rate, chains, feasible, travel, hops)
            if np.max(k + radio) >= limit:
                raise ArithmeticError("Residence bound exceeds frame coverage")
            if j+1 < periods:
                rho = max(rho, float(k.max()/limit))
            work_s += float((counts*k).sum())
        rows.append(dict(index=j, draw=draw, arrived=arrived, input_hash=f["input_hash"],
                         by_service=n.sum((0, 1)).tolist(), final_bin=int(n[1].sum()),
                         downstream_s=work_s, min_radio_s=float((n*radio).sum())))
    if not arrived:
        raise ValueError("No requests")
    downstream = math.fsum(r["downstream_s"] for r in rows)
    radio = math.fsum(r["min_radio_s"] for r in rows)
    return dict(seed=seed, periods=periods, arrived=arrived, input_digest=digest.hexdigest(),
                replay_sha256=hashlib.sha256(raw).hexdigest(), rho=rho,
                downstream_s=downstream, min_radio_s=radio, lower_s=downstream+radio,
                lower_mean_s=(downstream+radio)/arrived, seconds=monotonic()-t0, rows=rows)


def compare(folder, flow, lb):
    """Use actual radio only after checking cohort identity and conservation.

    The open radio arrival stream has no feedback from placement or scheduling.
    Keep the independent pure service bound in addition to this tighter bound.
    """
    log = folder / f"step_{flow['step']:04d}_seed_{lb['seed']}.jsonl"
    if (flow["log"] != log.name or sha(log) != flow["log_sha256"]
            or not flow["complete"] or flow["pending"] or flow["periods"] != lb["periods"]
            or flow["arrived"] != lb["arrived"] or flow["completed"] != lb["arrived"]
            or flow["input_digest"] != lb["input_digest"]):
        raise ValueError(f"Unpaired flow {log}")
    records = [json.loads(line) for line in log.read_text("utf8").splitlines()]
    if len(records) != lb["periods"] or records[-1]["pending"] or records[-1]["completed"] != lb["arrived"]:
        raise ValueError(f"Incomplete settlement {log}")
    for i, (r, expected) in enumerate(zip(records, lb["rows"])):
        if (any(r[k] != expected[k] for k in ("index", "draw", "input_hash", "arrived"))
                or bool(r["settled"]) != (i+1 == lb["periods"])):
            raise ValueError(f"Demand mismatch at {log} period {i}")
    for k in ("request_s", "cpu_s", "wire_s", "access_s"):
        if not math.isclose(math.fsum(r[k] for r in records), flow[k], rel_tol=1.e-9):
            raise ValueError(f"Ledger mismatch in {log} field {k}")
    total, access, n = flow["request_s"], flow["access_s"], lb["arrived"]
    if (not math.isclose(total, flow["cpu_s"]+flow["wire_s"]+access, rel_tol=2.e-8, abs_tol=1.e-5)
            or not math.isclose(flow["mean_s"], total/n, rel_tol=1.e-9)
            or access < lb["min_radio_s"]):
        raise ValueError(f"Cost mismatch in {log}")
    bound = max(lb["lower_s"], lb["downstream_s"]+(1.-lb["rho"])*max(0., access-n*MARGIN))
    if bound > total:
        raise ValueError(f"Bound exceeds measured duration in {log}")
    return dict(run=folder.name, seed=lb["seed"], step=flow["step"], arrived=n,
                log=flow["log"], log_sha256=flow["log_sha256"], access_s=access,
                request_s=total, mean_s=total/n, lower_s=bound, lower_mean_s=bound/n,
                savings_ceiling_mean_s=(total-bound)/n)


def directory(name):
    if (not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", name) or name.endswith(".")
            or (ROOT/name).resolve().parent != ROOT.resolve()):
        raise ValueError(f"Invalid directory name {name!r}")
    return ROOT/name


def comparisons(runs, periods, bounds, build_info):
    folders = ([directory(name) for name in runs] if runs
               else sorted(p.parent for p in ROOT.glob("*/summary.json")))
    dlls = {}
    for manifest in ROOT.glob("agentd179_*.json"):
        doc = json.loads(manifest.read_text("utf8"))
        if (all(doc[k] == build_info[k] for k in ("sources", "version"))
                and [f for f in doc["flags"] if f not in ("-shared", "-fPIC")] == build_info["flags"]):
            dlls[doc["sha256"]] = manifest.name
    result, panels, access = [], [], {}
    for folder in folders:
        summary = json.loads((folder / "summary.json").read_text("utf8"))
        if (not summary.get("complete") or summary.get("periods") != periods
                or not set(bounds).intersection(summary.get("seeds", [])) or "flows" not in summary):
            if runs:
                raise ValueError(f"No matching evaluation in {folder}")
            continue
        if summary.get("dll_sha256") not in dlls:
            raise ValueError(f"Native implementation or toolchain mismatch in {folder}")
        for step in summary["steps"]:
            subset = []
            for f in summary["flows"]:
                if f["step"] == step and f["seed"] in bounds:
                    r = compare(folder, f, bounds[f["seed"]])
                    if not math.isclose(access.setdefault(r["seed"], r["access_s"]), r["access_s"],
                                        abs_tol=1.e-5, rel_tol=2.e-8):
                        raise ValueError("Radio residence differs across policies")
                    subset.append(r)
            if sorted(r["seed"] for r in subset) != sorted(set(bounds).intersection(summary["seeds"])):
                raise ValueError(f"Incomplete paired panel in {folder}")
            result.extend(subset)
            if len(subset) == len(bounds):
                n = sum(r["arrived"] for r in subset)
                total = math.fsum(r["request_s"] for r in subset)
                bound = math.fsum(r["lower_s"] for r in subset)
                panels.append(dict(run=folder.name, step=step, arrived=n, mean_s=total/n,
                                   lower_mean_s=bound/n, savings_ceiling_mean_s=(total-bound)/n,
                                   manifest=dlls[summary["dll_sha256"]]))
    return result, panels


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run", required=True)
    p.add_argument("--seeds", type=int, nargs="+", required=True)
    p.add_argument("--periods", type=int, default=168)
    p.add_argument("--eval-runs", nargs="+", help="Optional explicit eval180 directories, default auto-detect")
    args = p.parse_args()
    if (not 1 <= args.periods < 2**31 or len(set(args.seeds)) != len(args.seeds)
            or min(args.seeds) < 0 or max(args.seeds) >= 2**64):
        p.error("Expected distinct uint64 seeds and positive evaluation length")
    started = monotonic()
    out = directory(args.run)
    out.mkdir(parents=True, exist_ok=False)
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=NATIVE, text=True).strip()
    bounds = {}
    with tempfile.TemporaryDirectory(dir=out) as tmp:
        exe, info = build(Path(tmp))
        for seed in args.seeds:
            b = bounds[seed] = replay(exe, seed, args.periods)
            print(json.dumps({k: v for k, v in b.items() if k != "rows"}), flush=True)
    paired, panels = comparisons(args.eval_runs, args.periods, bounds, info)
    n = sum(b["arrived"] for b in bounds.values())
    aggregate = dict(arrived=n, lower_mean_s=math.fsum(b["lower_s"] for b in bounds.values())/n)
    report = dict(run=args.run, commit=commit, code_sha256=sha(Path(__file__)), build=info,
                  periods=args.periods, seeds=args.seeds, scenario=0, visit_margin_s=MARGIN,
                  bounds=list(bounds.values()), aggregate=aggregate, paired=paired, panels=panels,
                  interpretation="bounds use minimum radio service; paired and panels also use verified "
                                 "radio residence. Savings ceilings are upper bounds, not promises.",
                  complete=True, seconds=monotonic()-started)
    tmpfile = out / "bound.tmp"
    tmpfile.write_text(json.dumps(report, allow_nan=False, indent=2), encoding="utf8")
    tmpfile.rename(out / "bound.json")
    print(json.dumps(dict(aggregate=aggregate, panels=panels, paired=len(paired), seconds=report["seconds"])))


if __name__ == "__main__":
    main()
