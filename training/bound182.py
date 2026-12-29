"""Offline REBUILD182 hardware-aware lower bound for finite, cold-start flows.

For a request at node o before stage i, minimize over every host j with
enough RAM and SSD for i alone. Its execution time is at least nominal
work[i] * factor[i,j] / upper_cpu[j], apart from visit tolerance. Add the
fixed store-and-forward path time o->j and the best downstream time from j.
Dropping shared placement and contention can only lower the resulting cost.
The best value is not a realizable policy or a demonstrated improvement.

python -B -m training.bound182 --run LB_main --seeds 182921 182922 182923 --periods 168
Repeat with --eval-runs main_G1 main_L1 main_G2 main_L2 to reuse replay.json.
Only exogenous arrivals, network and resource frames are generated. No policy,
training trajectory or checkpoint is opened. Completed evaluations are read only.
"""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import re
import shutil
import subprocess
import tempfile
from time import monotonic

import numpy as np

from simulation.agentd_env import DEFINES, NATIVE
from training import bound180, bound181
from training.bound180 import MARGIN, relaxed, sha
from training.flow182 import ROOT, ALL, digest
from training.bound181 import publish


GENERATOR = r"""
#include <cstring>
#include <iomanip>
#include <iostream>
#include "network181.hpp"
#include "execution182.hpp"
#include "resource_profile.hpp"
#if !defined(AGENTD182) || !defined(AGENTD181_FINITE) || !defined(REBUILD51_OPEN)
#error Expected REBUILD182 finite open arrivals
#endif
template<class T> void fields(const T& xs) {
    for (auto x: xs) std::cout << ' ' << +x;
}
int main(int argc, char** argv) {
    if (argc!=4) return 2;
    const uint64_t seed=std::stoull(argv[1]);
    const int periods=std::stoi(argv[2]), mode=std::stoi(argv[3]);
    demand::Generator generator(seed);
    resource30::Profile p;
    p.change181_mode=mode;
    p.reset(seed);
    Network181 network;
    network.reset_network181(seed,mode&4);
    std::cout << std::setprecision(17);
    for (int e=0;e<104;++e) {
        fields(network.endpoints181[e]);
        std::cout << ' ' << network.BANDWIDTH[e];
    }
    std::cout << '\n';
    for (int i=0;i<32;++i) for (int j=0;j<32;++j) {
        int path[104]={};
        for (int h=0;h<network.ROUTE_L[i][j];++h) ++path[network.ROUTE[i][j][h]];
        fields(path);
    }
    std::cout << '\n';
    Execution182 execution;
    execution.reset(seed,mode!=0);
    for (const auto& row:execution.factor) fields(row);
    std::cout << '\n';
    uint64_t fp=14695981039346656037ULL;
    for (int t=0;t<periods;++t) {
        const double end=7200.*(t+1);
        uint64_t n[2][32][8]={};
        generator.until(end,[&](const demand::Arrival& a){
            int access=a.source.access, service=a.service;
            if (mode&1) change181::remap(seed,a.time,int(a.source.id),access,service);
            uint64_t bits;
            std::memcpy(&bits,&a.time,sizeof(bits));
            fp=(fp^bits)*1099511628211ULL;
            fp=(fp^uint64_t(a.source.id*256+access*8+service))*1099511628211ULL;
            ++n[a.time>=end-900.][access][service];
        });
        const auto& f=p.frames.back();
        std::cout << fp;
        for (int v=0;v<32;++v)
            std::cout << ' ' << f.cpu[v] << ' ' << p.ram[v] << ' ' << p.ssd[v];
        double stages[22][8]={};
        for (int s=0;s<8;++s) for (int j=0;j<model::LEN[s];++j) {
            const int k=model::STAGES[model::START[s]+j];
            const double output=j+1<model::LEN[s] ? f.input[k+1] : model::OUTPUT[k];
            const double values[]={double(s),double(j),double(model::LEN[s]),
                f.work[k],f.input[k],output,model::STAGE_RAM[k],model::STAGE_SSD[k]};
            std::copy_n(values,8,stages[k]);
        }
        for (const auto& stage: stages) fields(stage);
        fields(f.alpha); fields(f.beta);
        for (const auto& bin: n) for (const auto& row: bin) fields(row);
        std::cout << '\n';
        if (t+1<periods) p.advance();
    }
}
"""


def build(folder):
    """Mirror the DLL's toolchain, including the generator's standard library."""
    zig = "zig.exe" if os.name == "nt" else "zig"
    tool = ROOT.parent / "REBUILD173" / "toolchain" / "ziglang" / zig
    cc = (os.environ.get("CXX") or (str(tool) if tool.is_file() else None)
          or shutil.which("g++") or shutil.which("clang++") or shutil.which(zig))
    if not cc:
        raise RuntimeError("CXX must name the simulator compiler")
    compiler = [cc] + (["c++"] if Path(cc).name in ("zig", "zig.exe") else [])
    macros = ["AGENTD174", "AGENTD175", *DEFINES, "AGENTD179", "REBUILD160_LATENCY_AUDIT", "AGENTD181", "AGENTD181_FINITE", "AGENTD182"]
    flags = ["-std=c++17", "-O3", "-DNDEBUG", *("-D" + d for d in macros)]
    if os.name == "nt" and cc.endswith("g++.exe"):
        flags += ["-static-libgcc", "-static-libstdc++"]
    src = folder / "replay.cpp"
    exe = folder / ("replay.exe" if os.name == "nt" else "replay")
    src.write_text(GENERATOR, encoding="utf8")
    env = dict(os.environ, ZIG_GLOBAL_CACHE_DIR=str(folder/"cache"),
               ZIG_LOCAL_CACHE_DIR=str(folder/"local"), TEMP=str(folder),
               TMP=str(folder), TMPDIR=str(folder))
    version = subprocess.check_output([*compiler, "--version"], env=env, cwd=folder, text=True)
    subprocess.run([*compiler, *flags, "-I", str(NATIVE), str(src), "-o", str(exe)],
                   env=env, cwd=folder, check=True)
    return exe, dict(compiler=compiler, flags=flags, version=version,
                     generator_sha256=sha(src), executable_sha256=sha(exe))


def replay(exe, seed, periods, mode):
    """Apply the per-request relaxation to the exact hardware-adjusted workload.

    In the first 6300 seconds a request of duration D<900 sees only its own
    CPU frame. In the last 900 seconds D<7200 sees at most two. The last
    frame stays fixed during natural settlement. At larger D, D>=max(T,A)
    implies D>=K+(1-rho)A for rho>=K/T and radio residence A. Both bounds
    keep the arrival catalog. RAM and SSD feasibility is per host and stage.
    """
    start = monotonic()
    raw = subprocess.check_output([str(exe), str(seed), str(periods), str(mode)])
    lines = raw.decode("ascii").splitlines()
    if len(lines) != periods+3:
        raise ValueError("Truncated physical input replay")
    links = np.fromstring(lines[0], sep=" ").reshape(104, 3)
    paths = np.fromstring(lines[1], sep=" ").reshape(32, 32, 104)
    if not np.all(links[:, 2] >= 1.) or not np.isin(paths, [0., 1.]).all():
        raise ValueError("Invalid physical network")
    factor = np.fromstring(lines[2], sep=" ").reshape(22, 32)
    if (not np.isin(factor, [.25, .625, 1.]).all()
            or np.any((factor == .25).sum(1) != (8 if mode else 0))
            or np.any((factor == .625).sum(1) != (8 if mode else 0))):
        raise ValueError("Invalid execution profile")
    network, hardware = digest(links, paths), digest(factor)
    travel, hops = (paths/links[:, 2]).sum(2), paths.sum(2)
    frames = []
    for line in lines[3:]:
        fp, fields = line.split(maxsplit=1)
        data = np.fromstring(fields, sep=" ")
        nodes, stages, alpha, beta, n = np.split(data, [96, 272, 280, 288])
        if not np.isfinite(data).all() or np.any(n < 0) or np.any(n != np.rint(n)):
            raise ValueError("Invalid frame or arrival counts")
        nodes, stages = nodes.reshape(32, 3), stages.reshape(22, 8)
        frames.append(dict(fingerprint=int(fp), frame=digest(nodes, stages, alpha, beta, factor),
                           cpu=nodes[:, 0], nodes=nodes, stages=stages,
                           # relaxed() divides the entire stage row by the 32 CPU rates.
                           work=stages[:, 3:4]*factor,
                           input=stages[:, 4], counts=n.reshape(2, 32, 8).astype(np.int64)))
    stages = frames[0]["stages"]
    chains = [np.flatnonzero(stages[:, 0] == s) for s in range(8)]
    if any(not len(c) or not np.array_equal(stages[c, 1], np.arange(len(c)))
           or not np.all(stages[c, 2] == len(c)) for c in chains):
        raise ValueError("Invalid service stage order")
    limits = frames[0]["nodes"][:, 1:]
    feasible = (limits >= stages[:, None, 6:8]).all(2)
    rows, arrived, rho = [], 0, 0.
    inputs = hashlib.sha256()
    for j, f in enumerate(frames):
        if (not np.array_equal(limits, f["nodes"][:, 1:]) or
                not np.array_equal(stages[:, [0, 1, 2, 6, 7]], f["stages"][:, [0, 1, 2, 6, 7]])):
            raise ValueError("Deployment constraints changed within a flow")
        n = f["counts"]
        arrived += int(n.sum())
        draw = int(np.random.SeedSequence([182, seed, j, 3]).generate_state(1)[0])
        fp, frame = f["fingerprint"], f["frame"]
        inputs.update(f"{seed} {mode} {j} {draw} {fp} {arrived} {frame} {network} {hardware}\n".encode())
        cap = f["cpu"]
        peak = np.maximum(cap, frames[j+1]["cpu"]) if j+1 < periods else cap
        radio = np.maximum(0., f["input"][[c[0] for c in chains]]/300. - MARGIN)
        downstream = 0.
        for counts, rate, limit in zip(n, (cap, peak), (900., 7200.)):
            k = relaxed(f, rate, chains, feasible, travel, hops)
            if np.max(k + radio) >= limit:
                raise ArithmeticError("Service bound exceeds duration covered by rate envelope")
            if j+1 < periods:
                rho = max(rho, float(k.max()/limit))
            downstream += float((counts*k).sum())
        rows.append(dict(index=j, draw=draw, arrived=arrived, fingerprint=fp,
                         frame=frame, cpu_capacity=float(cap.sum()), by_service=n.sum((0, 1)).tolist(),
                         downstream_s=downstream, min_radio_s=float((n*radio).sum())))
    if arrived == 0:
        raise ValueError("Empty cohort")
    downstream = math.fsum(row["downstream_s"] for row in rows)
    radio = math.fsum(row["min_radio_s"] for row in rows)
    return dict(mode=mode, seed=seed, periods=periods, arrived=arrived, inputs=inputs.hexdigest(),
                network=network, factor=hardware, placement_limits=digest(limits),
                bandwidth=digest(links[:, 2]), replay_sha256=hashlib.sha256(raw).hexdigest(), rho=rho,
                downstream_s=downstream, min_radio_s=radio, lower_s=downstream+radio,
                lower_mean_s=(downstream+radio)/arrived, seconds=monotonic()-start, rows=rows)


def directory(name):
    if (not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", name) or name.endswith(".")
            or (ROOT/name).resolve().parent != ROOT.resolve()):
        raise ValueError(f"Invalid REBUILD182 run name: {name!r}")
    return ROOT/name


def prepare(args):
    folder = directory(args.run)
    path = folder/"replay.json"
    identity = dict(run=args.run, mode=args.mode, seeds=args.seeds, periods=args.periods,
                    visit_margin_s=MARGIN, code_sha256=sha(Path(__file__)),
                    relaxation_sha256=sha(Path(bound180.__file__)), ledger_sha256=sha(Path(bound181.__file__)),
                    sources={p.name: sha(p) for p in sorted(NATIVE.iterdir())
                             if p.suffix in {".cpp", ".hpp"}})
    if path.is_file():
        cache = json.loads(path.read_text("utf8"))
        if (not cache.get("complete") or any(cache.get(k) != v for k, v in identity.items())
                or [b["seed"] for b in cache["bounds"]] != args.seeds):
            raise ValueError("Replay parameters or source changed. Use a new run name.")
        return cache, True
    folder.mkdir(parents=True, exist_ok=False)
    start = monotonic()
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=NATIVE, text=True).strip()
    bounds = []
    with tempfile.TemporaryDirectory(dir=folder) as tmp:
        exe, info = build(Path(tmp))
        for seed in args.seeds:
            row = replay(exe, seed, args.periods, args.mode)
            bounds.append(row)
            print(json.dumps({k: v for k, v in row.items() if k != "rows"}), flush=True)
    n = sum(b["arrived"] for b in bounds)
    aggregate = dict(arrived=n, lower_mean_s=math.fsum(b["lower_s"] for b in bounds)/n)
    cache = dict(**identity, complete=True, commit=commit, build=info, bounds=bounds,
                 aggregate=aggregate, generation_s=monotonic()-start)
    publish(path, cache)
    return cache, False


def compare(folder, flow, lb):
    """Check the factor table and finite-arrival ledger beyond the shared checks."""
    result = bound181.compare(folder, flow, lb)
    if (flow["completed"] != lb["arrived"] or flow["count"] != lb["arrived"]
            or flow["periods"] != lb["periods"] or flow["factor"] != lb["factor"]):
        raise ValueError(f"Hardware or cohort mismatch in {folder}")
    path = folder/result["log"]
    rows = [json.loads(line) for line in path.read_text("utf8").splitlines()]
    for r in rows:
        if (r["factor"] != lb["factor"] or r["remaining"] != r["arrived"]-r["completed"]
                or (not r["done"] and r["tail_s"] != 0.)):
            raise ValueError(f"Hardware or inventory mismatch at {path}, index {r['index']}")
    last = rows[-1]
    if (last["remaining"] or last["outstanding_age_s"] or last["tail_s"] != flow["tail_s"]
            or not math.isclose(last["cumulative_delay_s"], flow["request_s"],
                                rel_tol=2.e-8, abs_tol=1.e-5)):
        raise ValueError(f"Unsettled final cost in {path}")
    result.update(factor=lb["factor"], network=lb["network"], placement_limits=lb["placement_limits"],
                  bandwidth=lb["bandwidth"], tail_s=last["tail_s"])
    return result


def comparisons(cache, runs):
    pending, paired, panels, radio = [], [], [], {}
    mode = cache["mode"]
    for name in runs:
        folder = directory(name)
        summary = folder/"summary.json"
        if not summary.is_file():
            pending.append(name)
            continue
        doc = json.loads(summary.read_text("utf8"))
        if not doc.get("complete"):
            pending.append(name)
            continue
        config = doc["config"]
        if (config["command"] != "evaluate182" or config["run"] != name
                or config["periods"] != cache["periods"] or mode not in config["modes"]
                or not set(cache["seeds"]).issubset(config["seeds"])):
            raise ValueError(f"Incompatible evaluation {name}")
        if not re.fullmatch(r"agentd182_[a-f0-9]{16}\.(dll|dylib|so)", doc["dll"]):
            raise ValueError(f"Unexpected simulator in {name}")
        manifest = json.loads((ROOT/doc["dll"]).with_suffix(".json").read_text("utf8"))
        if (manifest["sha256"] != doc["dll_sha256"] or doc["native"] != cache["sources"]
                or manifest["sources"] != cache["sources"]
                or manifest["version"] != cache["build"]["version"]
                or [f for f in manifest["flags"] if f not in ("-shared", "-fPIC")] != cache["build"]["flags"]):
            raise ValueError(f"Native code or toolchain mismatch in {name}")
        group = []
        for b in cache["bounds"]:
            seed = b["seed"]
            matches = [f for f in doc["flows"] if f["mode"] == mode and f["seed"] == seed]
            if len(matches) != 1:
                raise ValueError(f"Incomplete paired panel in {name} for seed {seed}")
            r = compare(folder, matches[0], b)
            if not math.isclose(radio.setdefault(seed, r["access_s"]), r["access_s"],
                                rel_tol=2.e-8, abs_tol=1.e-5):
                raise ValueError(f"Radio residence differs across policies for seed {seed}")
            group.append(r)
        n = sum(r["arrived"] for r in group)
        cost = math.fsum(r["request_s"] for r in group)
        lower = math.fsum(r["lower_s"] for r in group)
        paired.extend(group)
        panels.append(dict(run=name, source=config["source"], step=config["step"], arrived=n,
                           summary_sha256=sha(summary), mean_s=cost/n, lower_mean_s=lower/n,
                           savings_ceiling_mean_s=(cost-lower)/n))
    return paired, panels, pending


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run", required=True)
    p.add_argument("--seeds", type=int, nargs="+", required=True)
    p.add_argument("--periods", type=int, default=168)
    p.add_argument("--mode", type=int, choices=[ALL], default=ALL)
    p.add_argument("--eval-runs", nargs="+", default=[])
    args = p.parse_args()
    if (not 1 <= args.periods < 2**31 or len(set(args.seeds)) != len(args.seeds)
            or min(args.seeds) < 0 or max(args.seeds) >= 2**64
            or len(set(args.eval_runs)) != len(args.eval_runs) or args.run in args.eval_runs):
        p.error("Expected unique evaluation names, distinct uint64 seeds and positive periods")
    start = monotonic()
    cache, reused = prepare(args)
    out = directory(args.run)
    paired, panels, pending = comparisons(cache, args.eval_runs)
    if args.eval_runs or not (out/"bound.json").exists():
        publish(out/"bound.json", dict(
            **cache, replay_sha256=sha(out/"replay.json"), reused=reused,
            paired=paired, panels=panels, pending_evaluations=pending,
            all_requested_paired=not pending,
            interpretation="Independent bounds use minimum access service. Paired bounds use verified "
                           "radio residence. The relaxation ignores contention and joint placement limits. "
                           "It bounds potential savings from above, without proving attainability."))
    print(json.dumps(dict(reused=reused, aggregate=cache["aggregate"], panels=panels,
                          pending_evaluations=pending, seconds=monotonic()-start)), flush=True)


if __name__ == "__main__":
    main()
