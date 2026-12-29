"""Offline REBUILD186 physical relaxation for the settled held-out panel.

python -B research/REBUILD186/lower.py --run G1
python -B research/REBUILD186/lower.py --source main_G1_EARLY main_G1_FINAL

--run selects the training DLL and the measured operator catalog, never a
policy. --source compares complete evaluation directories against the cache.
It neither compiles nor replays. No policy is loaded in either mode.

The relaxation gives a job the entire uplink, every directed hop and
the whole CPU pool. Each stage may choose any independently feasible
host. The request ends at the last CPU. All work uses the birth frame.
The result bounds possible savings from above. It is not an estimate of
the optimum. Neither the policy nor training data are used.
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
from simulation.catalog185 import table185
from training.flow185 import ROOT as ENGINE_ROOT, World, digest

# Only immutable engine binaries and manifests reside in REBUILD185.
ROOT = ENGINE_ROOT.parent / "REBUILD186"
SEEDS = [186921, 186922, 186923]
PERIODS = 168
MODE = 8  # fully asynchronous original source times
OUT = ROOT / "LB_main"
CACHE = OUT / "replay.json"
HELPER = Path(__file__).with_name("streams.cpp")
FILES = ("simulation/catalog185.py", "simulation/catalog184.py",
         "simulation/edge184/operators.json", "training/flow185.py")
# GPS take_due allows 1e-8 seconds or 1e-8 residual work. Check aggregate
# rates >=1, so both imply <=1e-8 exclusive seconds. Budget additional
# slack per visit for the double clock and a possible frame transition.
MARGIN = 5.e-7
RADIO = 300.  # Mbit/s, fixed AP in edge185/engine.cpp


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def folder(name):
    if not re.fullmatch(r"[a-zA-Z0-9_-]+", name) or (ROOT/name).resolve().parent != ROOT.resolve():
        raise ValueError("invalid experiment directory")
    return ROOT/name


def publish(path, data):
    if path.exists():
        if read(path) != data:
            raise FileExistsError(f"conflicting evidence at {path}")
        return
    with TemporaryDirectory(dir=path.parent) as temp:
        src = Path(temp)/path.name
        src.write_text(json.dumps(data, indent=2, allow_nan=False)+"\n", encoding="utf8")
        os.link(src, path)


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


def identity(doc):
    if not re.fullmatch(r"agentd185_[0-9a-f]{16}\.(dll|so|dylib)", doc["dll"]):
        raise ValueError("unexpected physical engine")
    dll = ENGINE_ROOT/doc["dll"]
    if dll.resolve().parent != ENGINE_ROOT.resolve():
        raise ValueError("invalid physical engine path")
    info = read(dll.with_suffix(".json"))
    if (doc["dll_sha256"] != info["sha256"] or info["sha256"] != sha(dll)
            or doc["native"] != info["sources"] or "-DAGENTD182" not in info["flags"]
            or "-DAGENTD183" in info["flags"] or "-DAGENTD183_P3" in info["flags"]):
        raise ValueError("incompatible physical engine")
    if ("edge185/workload.hpp" not in info["sources"]
            or doc["table_sha256"] != digest(table185())
            or doc["manifest_sha256"] != sha(dll.with_suffix(".json"))):
        raise ValueError("different simulator manifest or service coefficients")
    versions = {name: sha(PROJECT/name) for name in FILES}
    if any(doc["sources"][k] != x for k,x in versions.items()):
        raise ValueError("physical metadata or operator table drift")
    return dict(dll=dll.name, dll_sha256=info["sha256"], sources=info["sources"], files=versions,
                manifest_sha256=doc["manifest_sha256"], table=doc["table_sha256"], seeds=SEEDS, mode=MODE, periods=PERIODS,
                code_sha256=sha(Path(__file__)), helper_sha256=sha(HELPER), margin_s=MARGIN)


def compile_helper(work, spec):
    # Copy only original, hash-verified simulator headers to the isolated build.
    for name, expected in spec["sources"].items():
        if not re.fullmatch(r"(native|edge184|edge185)/([A-Za-z0-9_]+/)*[A-Za-z0-9_]+\.(cpp|hpp|inl|h)", name):
            raise ValueError("unexpected physical source")
        raw = (PROJECT/"simulation"/name).read_bytes()
        if hashlib.sha256(raw).hexdigest() != expected:
            raise ValueError(f"physical source differs from frozen DLL: {name}")
        if name.endswith((".hpp", ".inl", ".h")):
            (work/name).parent.mkdir(exist_ok=True, parents=True)
            (work/name).write_bytes(raw)
    src = work/HELPER.name
    src.write_bytes(HELPER.read_bytes())
    if sha(src) != spec["helper_sha256"]:
        raise ValueError("helper source drift")
    exe = work/("streams.exe" if os.name == "nt" else "streams")
    env = dict(os.environ, ZIG_GLOBAL_CACHE_DIR=str(work/"cache"), ZIG_LOCAL_CACHE_DIR=str(work/"local"),
               TEMP=str(work), TMP=str(work), TMPDIR=str(work))
    info = read((ENGINE_ROOT/spec["dll"]).with_suffix(".json"))
    flags = info["flags"]
    if flags[-2] != "-I":
        raise ValueError("unexpected native include flags")
    flags = [f for f in flags[:-2] if f not in ("-shared", "-fPIC")]
    compiler = info["compiler"]
    version = subprocess.check_output([*compiler, "--version"], cwd=work, env=env, text=True)
    if version != info["version"]:
        raise ValueError("different native compiler")
    subprocess.run([*compiler, *flags, "-I", str(work/"native"), str(src), "-o", str(exe)],
                   cwd=work, env=env, check=True)
    return exe, dict(compiler=compiler, version=version, flags=flags, executable_sha256=sha(exe))


def frames(raw, state, periods):
    lines = raw.decode("ascii").splitlines()
    if len(lines) != periods+1:
        raise ValueError("missing resource frames")
    first = np.fromstring(lines[0], sep=" ")
    np.testing.assert_array_equal(first, np.r_[state["nodes"][:, 1], state["nodes"][:, 2],
                                  state["workers"], state["kernel"], state["hardware"],
                                  state["factor"].ravel()])
    stages = state["stages"].copy()
    mid = np.flatnonzero(stages[:, 1]+1 < stages[:, 2])
    for j, line in enumerate(lines[1:]):
        fp, rest = line.split(maxsplit=1)
        v = np.fromstring(rest, sep=" ")
        if v.size != 92+2*32*8 or not np.isfinite(v).all():
            raise ValueError("invalid stream frame")
        core, alpha, beta, work, payload, counts = np.split(v, [32,40,48,70,92])
        if ((counts < 0).any()
                or not np.array_equal(counts, np.rint(counts)) or (core <= 0).any()
                or (payload <= 0).any() or (work <= 0).any()):
            raise ValueError("clock or stream bound violated")
        nodes = state["nodes"].copy()
        nodes[:, 0] = core * state["workers"]
        if nodes[:, 0].min() < 1.:
            raise ValueError("unexpectedly low aggregate CPU speed")
        stages[:, 3], stages[:, 4] = work, payload
        stages[mid, 5] = payload[mid+1]
        frame = digest(nodes, stages, alpha, beta, state["factor"], state["kernel"],
                       state["hardware"], state["workers"])
        if j == 0:
            for key, value in (("nodes", nodes), ("stages", stages), ("alpha", alpha), ("beta", beta)):
                np.testing.assert_array_equal(value, state[key])
        yield dict(fp=int(fp), frame=frame, cpu=nodes[:, 0], work=work[:, None]*state["factor"],
                   input=payload, counts=counts.reshape(2,32,8).astype(np.int64))


def relaxed(frame, capacities, chains, feasible, travel, hops):
    """Independent minima, indexed by preceding node and service.

    For each possible predecessor u, minimize over all hosts v of the
    next stage. Add the transfer along u -> v, exclusive compute at v,
    and the optimal suffix starting at v. A zero-length suffix is free.
    Any real chain uses one of these paths and cannot exceed the peak
    resource rates. No approximation of the learned action is involved.
    """
    k = np.zeros((len(capacities), len(chains)))
    for s, chain in enumerate(chains):
        for i in reversed(chain):
            service = np.maximum(0., frame["work"][i]/capacities - MARGIN)
            wire = np.maximum(0., frame["input"][i]*travel - MARGIN*hops)
            suffix = np.where(feasible[i], service + k[:, s], np.inf)
            k[:, s] = (wire + suffix[None, :]).min(axis=1)
    if not np.isfinite(k).all():
        raise ValueError("no independently feasible stage host")
    return k


def replay(exe, dll, seed, periods, table):
    start = monotonic()
    # Read the physical network and exogenous catalog before any action.
    # No behavioral model is run and no stage is dispatched.
    with World(dll, seed, periods, mode=MODE, table=table) as world:
        state = world.observe()
        network, factor = world.network_digest, world.factor_digest
    ids = digest(state["kernel"], state["hardware"], state["workers"])
    stages, limits = state["stages"], state["nodes"][:, 1:]
    chains = [np.flatnonzero(stages[:, 0] == s) for s in range(8)]
    if any(not len(c) or not np.array_equal(stages[c, 1], np.arange(len(c)))
           or not np.all(stages[c, 2] == len(c)) or stages[c[-1], 5] != 0. for c in chains):
        raise ValueError("unexpected service chain or endpoint")
    feasible = (limits >= stages[:, None, 6:8]).all(2)
    routes = state["routes"]
    hops = routes.sum(2)
    if ((hops == 0) != np.eye(32, dtype=bool)).any():
        raise ValueError("unreachable physical path")
    if np.any(state["links"][:, 2] < 1.):
        raise ValueError("unexpectedly low link speed")
    travel = (routes / state["links"][:, 2]).sum(2)
    first = [c[0] for c in chains]
    payload = " ".join(format(x, ".17g") for x in table.ravel()).encode()
    raw = subprocess.check_output([str(exe), str(seed), str(periods)], input=payload, cwd=exe.parent)
    data = list(frames(raw, state, periods))
    # Offline only. Each host's own fastest rate in any remaining frame
    # dominates every possible service rate for a request born in frame j.
    # During settlement the rate is frozen at the final frame.
    future = np.maximum.accumulate(np.stack([v["cpu"] for v in data])[::-1], axis=0)[::-1]
    rows, arrived = [], 0
    inputs = hashlib.sha256()
    for j, f in enumerate(data):
        draw = int(np.random.SeedSequence([186, seed, j, 3]).generate_state(1)[0])
        n = int(f["counts"].sum())
        arrived += n
        fp, frame = f["fp"], f["frame"]
        inputs.update(f"{seed} {MODE} {j} {draw} {fp} {arrived} {frame} {network} {factor}\n".encode())
        # This is an exclusive uplink bound, independent of sharing.
        # Separate arrivals in the last 60s by birth time only. For a
        # request with full delay D<60s, group 0 stays within frame j.
        # Group 1 sees at most frames j and j+1. In settlement only the
        # final frame remains. For D>=60s the checked sum below is itself
        # <60s, so it remains a lower bound even after many transitions.
        access = np.maximum(0., f["input"][first]/RADIO - MARGIN)
        cpu = f["cpu"]
        peak = np.maximum(cpu, data[j+1]["cpu"]) if j+1 < periods else cpu
        # U is a universal CPU+wire bound including arbitrarily long
        # delays. Work and bytes stay fixed at birth. Subtract extra
        # numerical slack for each possible additional frame split.
        u = relaxed(f, future[j], chains, feasible, travel, hops)
        u = np.maximum(0., u - (periods-j)*MARGIN)
        downstream = universal = rho = 0.
        for counts, speed in zip(f["counts"], (cpu, peak)):
            k = relaxed(f, speed, chains, feasible, travel, hops)
            if np.max(k+access) >= 60. or np.any(u > k):
                raise ArithmeticError("short-delay envelope violated")
            downstream += float((k*counts).sum())
            universal += float((u*counts).sum())
            # The matched-access calculation needs only this sufficient
            # statistic, not a second build or a replay of the same tape.
            if counts.any():
                rate = (k-u)/(60.-access-u)
                rho = max(rho, float(rate[counts > 0].max()))
        rows.append(dict(index=j, draw=draw, arrived=arrived, fingerprint=fp, frame=frame,
                         cpu_capacity=float(cpu.sum()), counts=f["counts"].tolist(),
                         min_radio_s=float((f["counts"]*access).sum()), downstream_s=downstream,
                         universal_downstream_s=universal, access_guard=min(1., rho+1.e-12)))
    radio = math.fsum(r["min_radio_s"] for r in rows)
    downstream = math.fsum(r["downstream_s"] for r in rows)
    return dict(seed=seed, mode=MODE, periods=periods, arrived=arrived, rows=rows, network=network,
                factor=factor, ids=ids, inputs=inputs.hexdigest(), replay_sha256=hashlib.sha256(raw).hexdigest(),
                placement_limits=digest(limits), bandwidth=digest(state["links"][:, 2]),
                universal_downstream_s=math.fsum(r["universal_downstream_s"] for r in rows),
                access_guard=max(r["access_guard"] for r in rows),
                min_radio_s=radio, downstream_s=downstream, lower_s=downstream+radio,
                lower_mean_s=(downstream+radio)/arrived, seconds=monotonic()-start)


def prepare(run):
    if run:
        doc = read(folder(run)/"run.json")
        cfg = doc["config"]
        if (cfg["run"] != run or cfg["command"] != "train186" or cfg["mode"] != MODE
                or doc["physical_mode"] != MODE or doc["arrival_process"] != "asynchronous"
                or doc["rng_experiment"] != 186 or set(doc["scenes"]).intersection(SEEDS)):
            raise ValueError("expected a train186 manifest")
        spec = identity(doc)
    if CACHE.exists():
        cache = read(CACHE)
        if not run:
            spec = identity(dict(dll=cache["dll"], dll_sha256=cache["dll_sha256"],
                                 native=cache["sources"], sources=cache["files"],
                                 manifest_sha256=cache["manifest_sha256"], table_sha256=cache["table"]))
        if (not cache["complete"] or any(cache[k] != v for k,v in spec.items())
                or [b["seed"] for b in cache["bounds"]] != SEEDS):
            raise ValueError("invalid or mismatched lower-bound cache")
        return cache
    if not run:
        raise FileNotFoundError("build the original replay first with --run TRAINING_FOLDER")
    pin_worker()
    OUT.mkdir(exist_ok=True)
    start = monotonic()
    with TemporaryDirectory(dir=OUT) as work:
        exe, build = compile_helper(Path(work), spec)
        table = table185()
        if digest(table) != spec["table"]:
            raise ValueError("operator table changed before replay")
        bounds = []
        for seed in SEEDS:
            result = replay(exe, ENGINE_ROOT/spec["dll"], seed, PERIODS, table)
            bounds.append(result)
            print(seed, result["arrived"], result["lower_mean_s"], result["inputs"], flush=True)
    n = sum(b["arrived"] for b in bounds)
    aggregate = dict(arrived=n, lower_mean_s=math.fsum(b["lower_s"] for b in bounds)/n,
                     radio_mean_s=math.fsum(b["min_radio_s"] for b in bounds)/n,
                     downstream_mean_s=math.fsum(b["downstream_s"] for b in bounds)/n)
    if identity(doc) != spec:
        raise ValueError("workload changed during replay")
    cache = dict(**spec, complete=True, build=build, bounds=bounds, aggregate=aggregate,
                 generation_s=monotonic()-start)
    publish(CACHE, cache)
    return cache


def close(a, b):
    return math.isclose(a, b, rel_tol=3.e-8, abs_tol=.0001)


def compare(name, flow, b):
    seed, n = b["seed"], b["arrived"]
    path = folder(name)/f"m{MODE}_s{seed}.jsonl"
    if (flow["path"] != path.name or sha(path) != flow["sha256"] or flow["mode"] != MODE
            or flow["n"] != n or flow["completed"] != n or flow["count"] != n
            or any(flow[k] != b[k] for k in ("seed", "periods", "inputs", "network", "factor"))):
        raise ValueError(f"wrong stream or population for {path}")
    rows = [json.loads(line) for line in path.read_text("utf8").splitlines()]
    if len(rows) != len(b["rows"]) or len(rows) != PERIODS:
        raise ValueError(f"missing periods in {path}")
    cost = 0.
    for log, ref in zip(rows, b["rows"]):
        ids = digest(*(np.asarray(log[k], dtype=np.int64) for k in ("stage_kernel","host_model","workers")))
        final = ref["index"] == PERIODS-1
        cost += log["request_s"]
        if (any(log[k] != ref[k] for k in ("index", "draw", "arrived", "fingerprint", "frame", "cpu_capacity"))
                or ids != b["ids"] or any(log[k] != b[k] for k in ("seed","mode","network","factor"))
                or log["done"] != final or log["remaining"] != log["arrived"]-log["completed"]
                or not final and (log["remaining"] != log["pending"] or log["tail_s"] != 0.)
                or not close(cost, log["cumulative_delay_s"]+log["outstanding_age_s"])
                or not close(math.fsum(log["parts"]), log["request_s"])):
            raise ValueError(f"ledger or exogenous input mismatch at {path}:{ref['index']}")
    last = rows[-1]
    if (last["remaining"] or last["outstanding_age_s"] or last["tail_s"] != flow["tail_s"]
            or not close(cost, flow["request_s"]) or not close(flow["mean_s"], flow["request_s"]/n)
            or not close(last["cumulative_delay_s"], flow["request_s"])):
        raise ValueError(f"unsettled stream in {path}")
    parts = [math.fsum(log["parts"][i] for log in rows) for i in range(3)]
    if (any(not close(a,b_) for a,b_ in zip(parts, flow["parts"]))
            or parts[2] < b["min_radio_s"] or parts[0]+parts[1] < b["universal_downstream_s"]
            or flow["request_s"] < b["lower_s"]):
        raise ValueError(f"physical lower bound or ledger inconsistency at {path}")
    # Only the all-future-peak relaxation is a freestanding CPU+wire
    # bound. The sharper 60 s envelope is a total-delay result.
    return dict(run=name, seed=seed, log=path.name, log_sha256=flow["sha256"], inputs=flow["inputs"],
                arrived=n, request_s=flow["request_s"], mean_s=flow["mean_s"], access_s=parts[2],
                tail_s=flow["tail_s"], lower_s=b["lower_s"], lower_mean_s=b["lower_mean_s"],
                savings_ceiling_mean_s=(flow["request_s"]-b["lower_s"])/n)


def match(cache, name):
    summary = folder(name)/"summary.json"
    doc = read(summary)
    cfg = doc["config"]
    if (not doc["complete"] or cfg["command"] != "evaluate186" or cfg["run"] != name
            or doc["physical_mode"] != MODE or doc["arrival_process"] != "asynchronous"
            or sorted(cfg["seeds"]) != SEEDS or cfg["periods"] != PERIODS or cfg["modes"] != [MODE]
            or sorted(f["seed"] for f in doc["flows"]) != SEEDS
            or any(cache[k] != v for k,v in identity(doc).items())):
        raise ValueError(f"incompatible physical setup in {name}")
    flows = sorted(doc["flows"], key=lambda f: f["seed"])
    rows = [compare(name, f, b) for f,b in zip(flows, cache["bounds"])]
    n = sum(r["arrived"] for r in rows)
    total = math.fsum(r["request_s"] for r in rows)
    aggregate = doc["aggregate"][str(MODE)]
    if aggregate["n"] != n or not close(aggregate["request_s"],total) or not close(aggregate["mean_s"],total/n):
        raise ValueError("aggregate mismatch")
    lb = cache["aggregate"]["lower_mean_s"]
    return dict(run=name, source=cfg["source"], step=cfg["step"], weight=doc["weight"], arrived=n,
                summary_sha256=sha(summary), mean_s=total/n, lower_mean_s=lb,
                savings_ceiling_mean_s=total/n-lb), rows


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run", help="train186 directory specifying the frozen physical runtime")
    p.add_argument("--source", nargs="+", default=[], help="completed evaluate186 directory names")
    args = p.parse_args()
    if len(set(args.source)) != len(args.source) or not (args.run or args.source):
        p.error("specify --run or --source without duplicates")
    if OUT.resolve().parent != ROOT.resolve():
        p.error("unsafe output directory")
    cache = prepare(args.run)
    report = dict(complete=True, mode=MODE, arrival_process="asynchronous", dll=cache["dll"], dll_sha256=cache["dll_sha256"],
                  replay_sha256=sha(CACHE), seeds=SEEDS, periods=PERIODS,
                  independent=cache["aggregate"], panels=[], paired=[],
                  interpretation="Independent relaxation with exclusive uplink, full-rate directed "
                                 "hops and whole-node CPU service. Each request completes at its final "
                                 "compute stage. The bound drops all contention and shared placement "
                                 "constraints. Its gap is an upper bound on possible savings.")
    for name in args.source:
        panel, rows = match(cache, name)
        report["panels"].append(panel)
        report["paired"].extend(rows)
    suffix = "_".join(args.source)
    if len(suffix)>90:
        suffix = hashlib.sha256(suffix.encode()).hexdigest()[:20]
    path = OUT/("matched_"+suffix+".json" if suffix else "bound.json")
    publish(path, report)
    print(path, report["independent"], report["panels"], flush=True)


if __name__ == "__main__":
    main()
