"""Offline REBUILD184 physical relaxation for the settled held-out panel.

python -B research/REBUILD184/lower.py --run G1
python -B research/REBUILD184/lower.py --source main_G1_STEP main_T1_STEP

--run selects the training DLL and the measured operator catalog, never a
policy. --source compares complete evaluation directories against the cache.
It neither compiles nor replays. No policy is loaded in either mode.

The bound retains every upload's actual FCFS service and queue, and all
serial transfers including the return path. The destination of each stage
is relaxed to any independently feasible host. A job runs on ONE worker
at a time. Eliminate CPU, wired-link and downlink waiting, but not service.
The result bounds possible savings from above, not the attainable optimum.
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
from simulation.catalog184 import table184
from training.flow184 import ROOT, World, digest

SEEDS = [184921, 184922, 184923]
PERIODS = 168
MODE = 7
OUT = ROOT / "LB_main"
CACHE = OUT / "replay.json"
HELPER = Path(__file__).with_name("streams.cpp")
FILES = ("simulation/catalog184.py", "simulation/edge184/operators.json", "training/flow184.py")
# A 2-week double clock is below 2**21 seconds. One subtraction and
# service endpoint addition per visit, including one possible CPU rescale,
# cost much less than this allowance. Delay >=60s is handled separately.
MARGIN = 1.e-7
REPLY = 128.*8./1.e6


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
    if not re.fullmatch(r"agentd184_[0-9a-f]{16}\.(dll|so|dylib)", doc["dll"]):
        raise ValueError("unexpected physical engine")
    dll = ROOT/doc["dll"]
    info = read(dll.with_suffix(".json"))
    if (doc["dll_sha256"] != info["sha256"] or info["sha256"] != sha(dll)
            or doc["native"] != info["sources"] or "-DAGENTD182" not in info["flags"]
            or "-DAGENTD183" in info["flags"] or "-DAGENTD183_P3" in info["flags"]):
        raise ValueError("incompatible physical engine")
    versions = {name: sha(PROJECT/name) for name in FILES}
    if any(doc["sources"][k] != x for k,x in versions.items()):
        raise ValueError("physical metadata or operator table drift")
    return dict(dll=dll.name, dll_sha256=info["sha256"], sources=info["sources"], files=versions,
                table=digest(table184()), seeds=SEEDS, mode=MODE, periods=PERIODS,
                code_sha256=sha(Path(__file__)), helper_sha256=sha(HELPER), margin_s=MARGIN)


def compile_helper(work, spec):
    # Copy only original, hash-verified simulator headers to the isolated build.
    for name, expected in spec["sources"].items():
        if not re.fullmatch(r"(native|edge184)/[A-Za-z0-9_]+\.(cpp|hpp)", name):
            raise ValueError("unexpected physical source")
        raw = (PROJECT/"simulation"/name).read_bytes()
        if hashlib.sha256(raw).hexdigest() != expected:
            raise ValueError(f"physical source differs from frozen DLL: {name}")
        if name.endswith(".hpp"):
            (work/name).parent.mkdir(exist_ok=True)
            (work/name).write_bytes(raw)
    src = work/HELPER.name
    src.write_bytes(HELPER.read_bytes())
    if sha(src) != spec["helper_sha256"]:
        raise ValueError("helper source drift")
    exe = work/("streams.exe" if os.name == "nt" else "streams")
    env = dict(os.environ, ZIG_GLOBAL_CACHE_DIR=str(work/"cache"), ZIG_LOCAL_CACHE_DIR=str(work/"local"),
               TEMP=str(work), TMP=str(work), TMPDIR=str(work))
    info = read((ROOT/spec["dll"]).with_suffix(".json"))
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
        if v.size != 94+2*32*8 or not np.isfinite(v).all():
            raise ValueError("invalid stream frame")
        prefix, core, alpha, beta, work, payload, counts = np.split(v, [2,34,42,50,72,94])
        up, latest = map(float, prefix)
        if (up < 0 or latest > (j+2)*7200.-60. or (counts < 0).any()
                or not np.array_equal(counts, np.rint(counts)) or (core <= 0).any()
                or (payload <= 0).any() or (work <= 0).any()):
            raise ValueError("clock or stream bound violated")
        nodes = state["nodes"].copy()
        nodes[:, 0] = core * state["workers"]
        stages[:, 3], stages[:, 4] = work, payload
        stages[mid, 5] = payload[mid+1]
        frame = digest(nodes, stages, alpha, beta, state["factor"], state["kernel"],
                       state["hardware"], state["workers"])
        if j == 0:
            for key, value in (("nodes", nodes), ("stages", stages), ("alpha", alpha), ("beta", beta)):
                np.testing.assert_array_equal(value, state[key])
        yield dict(fp=int(fp), frame=frame, core=core, work=work[:, None]*state["factor"],
                   input=payload, counts=counts.reshape(2,32,8).astype(np.int64), upload_s=up,
                   latest_upload_s=latest, cpu_capacity=float(nodes[:, 0].sum()))


def relaxed(frame, core, chains, feasible, travel, hops):
    """Dynamic program indexed by (original AP, previous-stage node).

    Returning to the original AP makes the AP index necessary at every
    stage. The final diagonal selects requests starting at their actual AP.
    """
    def wire(size):
        return np.maximum(0., size*travel - MARGIN*hops)
    reply = wire(REPLY).T  # [original AP, last node]
    cost = np.empty((len(core), len(chains)))
    for s, chain in enumerate(chains):
        future = reply
        for i in reversed(chain):
            service = np.maximum(0., frame["work"][i]/core - MARGIN)
            suffix = np.where(feasible[i], future + service, np.inf)
            forward = wire(frame["input"][i])
            future = (forward[None, :, :] + suffix[:, None, :]).min(axis=2)
        cost[:, s] = np.diag(future)
    if not np.isfinite(cost).all():
        raise ValueError("no individually feasible route")
    return cost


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
           or not np.all(stages[c, 2] == len(c)) or stages[c[-1], 5] != REPLY for c in chains):
        raise ValueError("service chain order or return payload")
    feasible = (limits >= stages[:, None, 6:8]).all(2)
    routes = state["routes"]
    hops = routes.sum(2)
    if ((hops == 0) != np.eye(32, dtype=bool)).any():
        raise ValueError("unreachable physical path")
    travel = (routes / state["links"][:, 2]).sum(2)
    payload = " ".join(format(x, ".17g") for x in table.ravel()).encode()
    raw = subprocess.check_output([str(exe), str(seed), str(periods)], input=payload, cwd=exe.parent)
    data = list(frames(raw, state, periods))
    rows, arrived = [], 0
    inputs = hashlib.sha256()
    for j, f in enumerate(data):
        draw = int(np.random.SeedSequence([184, seed, j, 3]).generate_state(1)[0])
        n = int(f["counts"].sum())
        arrived += n
        fp, frame = f["fp"], f["frame"]
        inputs.update(f"{seed} {MODE} {j} {draw} {fp} {arrived} {frame} {network} {factor}\n".encode())
        # Partition by the true time at which the FCFS upload completes.
        # If residual delay is <60s then group 0 finishes in j. Group 1
        # finishes no later than j+1 because latest_upload_s was checked.
        # Otherwise delay >= 60s dominates both candidate lower costs.
        # During settlement the true final service rates remain frozen.
        core = f["core"]
        peak = np.maximum(core, data[j+1]["core"]) if j+1 < periods else core
        downstream = 0.
        down = max(0., REPLY/300.-MARGIN)
        for counts, speed in zip(f["counts"], (core, peak)):
            k = relaxed(f, speed, chains, feasible, travel, hops)
            if k.max()+down >= 60.:
                raise ArithmeticError("short-delay envelope violated")
            downstream += float((k*counts).sum())
        upload_lb = max(0., f["upload_s"]-n*MARGIN)
        rows.append(dict(index=j, draw=draw, arrived=arrived, fingerprint=fp, frame=frame,
                         cpu_capacity=f["cpu_capacity"], counts=f["counts"].tolist(),
                         upload_s=f["upload_s"], latest_upload_s=f["latest_upload_s"],
                         min_radio_s=upload_lb+n*down, downstream_s=downstream))
    radio = math.fsum(r["min_radio_s"] for r in rows)
    downstream = math.fsum(r["downstream_s"] for r in rows)
    return dict(seed=seed, mode=MODE, periods=periods, arrived=arrived, rows=rows, network=network,
                factor=factor, ids=ids, inputs=inputs.hexdigest(), replay_sha256=hashlib.sha256(raw).hexdigest(),
                placement_limits=digest(limits), bandwidth=digest(state["links"][:, 2]),
                min_radio_s=radio, downstream_s=downstream, lower_s=downstream+radio,
                lower_mean_s=(downstream+radio)/arrived, seconds=monotonic()-start)


def prepare(run):
    if run:
        doc = read(folder(run)/"run.json")
        cfg = doc["config"]
        if cfg["run"] != run or cfg["command"] != "train184" or cfg["mode"] != MODE:
            raise ValueError("expected a train184 manifest")
        spec = identity(doc)
    if CACHE.exists():
        cache = read(CACHE)
        if not run:
            spec = identity(dict(dll=cache["dll"], dll_sha256=cache["dll_sha256"],
                                 native=cache["sources"], sources=cache["files"]))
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
        table = table184()
        if digest(table) != spec["table"]:
            raise ValueError("operator table changed before replay")
        bounds = []
        for seed in SEEDS:
            result = replay(exe, ROOT/spec["dll"], seed, PERIODS, table)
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
            or parts[0]+parts[1] < b["downstream_s"] or parts[2] < b["min_radio_s"]
            or flow["request_s"] < b["lower_s"]):
        raise ValueError(f"physical lower bound or ledger inconsistency at {path}")
    # The downlink queue changes with dispatch and CPU time. Never replace
    # our radio bound with observed residence, even on a matched stream.
    return dict(run=name, seed=seed, log=path.name, log_sha256=flow["sha256"], inputs=flow["inputs"],
                arrived=n, request_s=flow["request_s"], mean_s=flow["mean_s"], access_s=parts[2],
                tail_s=flow["tail_s"], lower_s=b["lower_s"], lower_mean_s=b["lower_mean_s"],
                savings_ceiling_mean_s=(flow["request_s"]-b["lower_s"])/n)


def match(cache, name):
    summary = folder(name)/"summary.json"
    doc = read(summary)
    cfg = doc["config"]
    if (not doc["complete"] or cfg["command"] != "evaluate184" or cfg["run"] != name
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
    p.add_argument("--run", help="train184 directory specifying the frozen physical runtime")
    p.add_argument("--source", nargs="+", default=[], help="completed evaluate184 directory names")
    args = p.parse_args()
    if len(set(args.source)) != len(args.source) or not (args.run or args.source):
        p.error("specify --run or --source without duplicates")
    if OUT.resolve().parent != ROOT.resolve():
        p.error("unsafe output directory")
    cache = prepare(args.run)
    report = dict(complete=True, dll=cache["dll"], dll_sha256=cache["dll_sha256"],
                  replay_sha256=sha(CACHE), seeds=SEEDS, periods=PERIODS,
                  independent=cache["aggregate"], panels=[], paired=[],
                  interpretation="Independent lower bound. Real FCFS upload residence, one worker per job, "
                                 "all directed paths including replies, and mandatory downlink service without "
                                 "waiting. No joint placement, CPU or wire contention constraints. "
                                 "The difference is an upper bound on savings, not an achievable gain.")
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
