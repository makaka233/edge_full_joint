"""REBUILD188 physical relaxation and same-input matching, separate from learning.

From the project root:
    python -B -m research.REBUILD188.lower --run G1 --panel both
    python -B -m research.REBUILD188.lower --source main_G1_2048 main_T1_2048
    python -B -m research.REBUILD188.lower --panel dev --source dev_G1_0032 dev_T1_0032

--run pins the private copy of the 187 DLL, its headers and measured table
from a fresh 188 training run. A single offline build of the unchanged
187 streams.cpp serves the selected panel(s). It generates exogenous inputs,
not deployments. --source requires matching caches and never builds or
steps the simulator. No 187 results or learned parameters are used.

The 187 proof applies without change. For each birth frame and ingress,
allow independent feasible hosts for every stage. Grant full rated CPU
capacity and full directed hop speeds to a single request. Fixed work
and bytes at birth and the lack of a return path keep the bound valid
across frame boundaries and during natural settlement. Measured upload
replaces the exclusive-upload floor only after verifying identical AP
residence in every period on distinct placements. APs have open arrivals
and no downstream feedback. The gap bounds possible savings from above.
"""
import argparse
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
    for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ[key] = "1"

import numpy as np

PROJECT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT))
from simulation.catalog187 import table187
from training.flow187 import World, digest
from research.REBUILD187 import lower as physics
from research.REBUILD187.lower import (HELPER, MARGIN, RADIO, add_access, close, frames,
                                       pin_worker, publish, read, relaxed, sha)

ROOT = PROJECT/"runs"/"results"/"REBUILD188"
PANELS = {"main": ([188921, 188922, 188923], 168), "dev": ([188811, 188812, 188813], 12)}
MODE = 14
FILES = ("simulation/catalog187.py", "training/flow187.py", "simulation/build187.py",
         "simulation/catalog184.py", "simulation/catalog185.py", "simulation/edge184/operators.json")


def folder(name):
    if not re.fullmatch(r"[a-zA-Z0-9_-]+", name) or (ROOT/name).resolve().parent != ROOT.resolve():
        raise ValueError("invalid experiment directory")
    return ROOT/name


def identity(doc):
    if not re.fullmatch(r"agentd187_[0-9a-f]{16}\.(dll|so|dylib)", doc["dll"]):
        raise ValueError("unexpected physical engine")
    dll = ROOT/doc["dll"]
    if dll.resolve().parent != ROOT.resolve():
        raise ValueError("invalid DLL location")
    info = read(dll.with_suffix(".json"))
    if (doc["dll_sha256"] != info["sha256"] or info["sha256"] != sha(dll)
            or doc["native"] != info["sources"] or "-DAGENTD182" not in info["flags"]
            or "-DAGENTD183" in info["flags"] or "-DAGENTD183_P3" in info["flags"]):
        raise ValueError("incompatible physical engine")
    if (not {"edge185/workload.hpp", "edge187/supply.hpp", "edge187/engine.cpp"}.issubset(info["sources"])
            or doc["table_sha256"] != digest(table187())
            or doc["manifest_sha256"] != sha(dll.with_suffix(".json"))):
        raise ValueError("different simulator manifest or service coefficients")
    versions = {name: sha(PROJECT/name) for name in FILES}
    if any(doc["sources"][k] != x for k,x in versions.items()):
        raise ValueError("physical metadata or operator table drift")
    return dict(dll=dll.name, dll_sha256=info["sha256"], sources=info["sources"], files=versions,
                manifest_sha256=doc["manifest_sha256"], table=doc["table_sha256"], mode=MODE,
                bound_library_sha256=sha(Path(physics.__file__)),
                code_sha256=sha(Path(__file__)), helper_sha256=sha(HELPER), margin_s=MARGIN)


def compile_helper(work, spec):
    # Copy only original, hash-verified simulator headers to the isolated build.
    for name, expected in spec["sources"].items():
        if not re.fullmatch(r"(native|edge184|edge185|edge187)/([A-Za-z0-9_]+/)*[A-Za-z0-9_]+\.(cpp|hpp|inl|h)", name):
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


def replay(exe, dll, seed, periods, table, mode=MODE):
    start = monotonic()
    # Read the physical network and exogenous catalog before any action.
    # No behavioral model is run and no stage is dispatched.
    with World(dll, seed, periods, mode=mode, table=table) as world:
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
    raw = subprocess.check_output([str(exe), str(seed), str(periods), str(mode)], input=payload, cwd=exe.parent)
    workers = state["workers"]
    if not np.isin(workers, [8, 12]).all():
        raise ValueError("unexpected physical worker class")
    rated = workers*np.where(workers == 8, 2.10, 1.90)
    data = list(frames(raw, state, periods))
    rows, arrived = [], 0
    inputs = hashlib.sha256()
    for j, f in enumerate(data):
        draw = int(np.random.SeedSequence([188, seed, j, 3]).generate_state(1)[0])
        n = int(f["counts"].sum())
        arrived += n
        fp, frame = f["fp"], f["frame"]
        inputs.update(f"{seed} {mode} {j} {draw} {fp} {arrived} {frame} {network} {factor}\n".encode())
        if (f["cpu"] > rated + 1.e-12).any():
            raise ValueError("mean exceeds peak")
        access = np.maximum(0., f["input"][first]/RADIO - MARGIN)
        k = relaxed(f, rated, chains, feasible, travel, hops)
        downstream = float((k*f["counts"]).sum())
        rows.append(dict(index=j, draw=draw, arrived=arrived, fingerprint=fp, frame=frame,
                         cpu_capacity=float(f["cpu"].sum()), counts=f["counts"].tolist(),
                         contract=f["contract"], supply=f["supply"], throttled_s=f["throttled_s"], rate_changes=f["rate_changes"],
                         min_radio_s=float((f["counts"]*access).sum()), downstream_s=downstream))
    radio = math.fsum(r["min_radio_s"] for r in rows)
    downstream = math.fsum(r["downstream_s"] for r in rows)
    return dict(seed=seed, mode=mode, periods=periods, arrived=arrived, rows=rows, network=network,
                factor=factor, ids=ids, inputs=inputs.hexdigest(), replay_sha256=hashlib.sha256(raw).hexdigest(),
                rated_Gcycles_s=rated.tolist(), placement_limits=digest(limits), bandwidth=digest(state["links"][:, 2]),
                min_radio_s=radio, downstream_s=downstream, lower_s=downstream+radio,
                lower_mean_s=(downstream+radio)/arrived, seconds=monotonic()-start)


def training(run):
    manifest = folder(run)/"run.json"
    doc = read(manifest)
    cfg = doc["config"]
    if (cfg["command"] != "train188" or cfg["run"] != run or cfg["mode"] != MODE
            or doc["init"] != "random" or doc["rng_experiment"] != 188):
        raise ValueError("expected a new mode-14 train188 run")
    if any(set(doc["scenes"]).intersection(seeds) for seeds, _ in PANELS.values()):
        raise ValueError("external training and evaluation seed collision")
    return doc


def cache_path(panel):
    return folder("LB_"+panel)/"replay.json"


def prepare(run, panels):
    pending = [p for p in panels if not cache_path(p).is_file()]
    if not pending:
        return
    if not run:
        raise FileNotFoundError("build the original replay first with --run TRAINING_FOLDER")
    doc = training(run)
    spec = identity(doc)
    manifest = folder(run)/"run.json"
    pin_worker()
    with TemporaryDirectory(dir=ROOT) as temp:
        t0 = monotonic()
        exe, build = compile_helper(Path(temp), spec)
        build["seconds"] = monotonic()-t0
        table = table187()
        if digest(table) != spec["table"]:
            raise ValueError("operator table changed before replay")
        for panel in pending:
            start = monotonic()
            seeds, periods = PANELS[panel]
            path = cache_path(panel)
            path.parent.mkdir(exist_ok=True)
            bounds = []
            for seed in seeds:
                b = replay(exe, ROOT/spec["dll"], seed, periods, table)
                bounds.append(b)
                print(panel, seed, b["arrived"], b["lower_mean_s"], b["inputs"], flush=True)
            n = sum(b["arrived"] for b in bounds)
            agg = dict(arrived=n, lower_mean_s=math.fsum(b["lower_s"] for b in bounds)/n,
                       radio_mean_s=math.fsum(b["min_radio_s"] for b in bounds)/n,
                       downstream_mean_s=math.fsum(b["downstream_s"] for b in bounds)/n)
            if identity(doc) != spec or read(manifest) != doc:
                raise ValueError("workload changed during replay")
            cache = dict(**spec, complete=True, build=build, panel=panel, seeds=seeds, periods=periods,
                         bounds=bounds, aggregate=agg, reference_run=run,
                         reference_sha256=sha(manifest), generation_s=monotonic()-start)
            publish(path, cache)


def checked(panel, run):
    cache = read(cache_path(panel))
    ref = cache["reference_run"]
    spec = identity(training(ref))
    seeds, periods = PANELS[panel]
    if (not cache["complete"] or cache["panel"] != panel or cache["periods"] != periods
            or cache["seeds"] != seeds or any(cache[k] != v for k,v in spec.items())
            or (run and identity(training(run)) != spec)
            or sha(folder(ref)/"run.json") != cache["reference_sha256"]
            or [b["seed"] for b in cache["bounds"]] != seeds
            or any(b["mode"] != MODE or b["periods"] != periods for b in cache["bounds"])):
        raise ValueError("invalid or mismatched lower-bound cache")
    return cache


def weight(doc, step):
    # The ledger lets an archived checkpoint remain attributable without
    # deserializing a model or requiring every old snapshot to be resident.
    cfg = doc["config"]
    if not 0 <= step <= cfg["updates"]:
        raise ValueError("checkpoint outside run")
    if step == 0:
        return doc["initial_sha256"]
    with (folder(cfg["run"])/"updates.jsonl").open("rb") as f:
        for number, line in enumerate(f, 1):
            if number == step:
                row = json.loads(line)
                if row["step"] == step and row["checkpoint"] == f"step_{step:04d}.pt":
                    return row["checkpoint_sha256"]
                break
    raise ValueError("missing published checkpoint")


def compare(name, flow, b, fixed):
    periods = b['periods']
    seed, n, mode = b["seed"], b["arrived"], b["mode"]
    path = folder(name)/f"m{mode}_s{seed}.jsonl"
    if (flow["path"] != path.name or sha(path) != flow["sha256"] or flow["mode"] != mode
            or flow["n"] != n or flow["completed"] != n or flow["count"] != n
            or any(flow[k] != b[k] for k in ("seed", "periods", "inputs", "network", "factor"))):
        raise ValueError(f"wrong stream or population for {path}")
    rows = [json.loads(line) for line in path.read_text("utf8").splitlines()]
    if len(rows) != len(b["rows"]) or len(rows) != periods:
        raise ValueError(f"missing periods in {path}")
    cost = 0.
    actions = hashlib.sha256()
    for log, ref in zip(rows, b["rows"]):
        ids = digest(*(np.asarray(log[k], dtype=np.int64) for k in ("stage_kernel","host_model","workers")))
        final = ref["index"] == periods-1
        bits = bytes.fromhex(log["x_hex"])
        reused = fixed and ref["index"] > 3
        if log["reused"] != reused or (reused and log["x_hex"] != rows[3]["x_hex"]):
            raise ValueError("fixed-placement control mismatch")
        if not reused and not 0. <= log["replay"] <= 1.e-7:
            raise ValueError("action probability replay error")
        if len(bits) != 88:
            raise ValueError("invalid action length")
        x = np.unpackbits(np.frombuffer(bits, dtype=np.uint8), bitorder="big").reshape(22,32)
        if (not x.any(1).all() or x.sum(1).tolist() != log["copies"]
                or x.sum(0).tolist() != log["node_copies"]):
            raise ValueError("placement ledger mismatch")
        actions.update(bits)
        for key in ("contract", "supply", "throttled_s", "rate_changes"):
            if not np.array_equal(log[key], ref[key]):
                raise ValueError(f"{key} mismatch at {path}:{ref['index']}")
        if len(log["parts"]) != 3 or min(log["parts"]) < 0. or log["tail_s"] < 0.:
            raise ValueError(f"invalid physical ledger at {path}:{ref['index']}")
        cost += log["request_s"]
        if (any(log[k] != ref[k] for k in ("index", "draw", "arrived", "fingerprint", "frame", "cpu_capacity"))
                or ids != b["ids"] or any(log[k] != b[k] for k in ("seed","mode","network","factor"))
                or log["done"] != final or log["remaining"] != log["arrived"]-log["completed"]
                or not final and (log["remaining"] != log["pending"] or log["tail_s"] != 0.)
                or not close(cost, log["cumulative_delay_s"]+log["outstanding_age_s"])
                or not close(math.fsum(log["parts"]), log["request_s"])):
            raise ValueError(f"ledger or exogenous input mismatch at {path}:{ref['index']}")
    if (flow["severe"] != sum(r["pending"] > 10000 for r in rows)
            or flow["peak"] != max(r["pending"] for r in rows)):
        raise ValueError("pending ledger mismatch")
    last = rows[-1]
    if (last["remaining"] or last["outstanding_age_s"] or last["tail_s"] != flow["tail_s"]
            or not close(cost, flow["request_s"]) or not close(flow["mean_s"], flow["request_s"]/n)
            or not close(last["cumulative_delay_s"], flow["request_s"])):
        raise ValueError(f"unsettled stream in {path}")
    parts = [math.fsum(log["parts"][i] for log in rows) for i in range(3)]
    if (len(flow["parts"]) != 3 or any(not close(a,b_) for a,b_ in zip(parts, flow["parts"]))
            or math.fsum(parts[:2]) < b["downstream_s"]
            or parts[2] < b["min_radio_s"]
            or flow["request_s"] < b["lower_s"]):
        raise ValueError(f"physical lower bound or ledger inconsistency at {path}")
    return dict(run=name, seed=seed, log=path.name, log_sha256=flow["sha256"], inputs=flow["inputs"],
                arrived=n, request_s=flow["request_s"], mean_s=flow["mean_s"], access_s=parts[2],
                tail_s=flow["tail_s"], peak=flow["peak"], severe=flow["severe"],
                action_sha256=actions.hexdigest(),
                access_series=[log["parts"][2] for log in rows],
                independent_lower_mean_s=b["lower_mean_s"])


def match(cache, name):
    summary = folder(name)/"summary.json"
    doc = read(summary)
    cfg = doc["config"]
    source = training(cfg["source"])
    spec = identity(doc)
    if (identity(source) != spec or any(cache[k] != v for k, v in spec.items())
            or source["config"]["variant"] != doc["variant"]
            or doc["temperature"] != 1. or weight(source, cfg["step"]) != doc["weight"]):
        raise ValueError(f"training or checkpoint mismatch in {name}")
    if (not doc["complete"] or cfg["command"] != "evaluate188" or cfg["run"] != name
            or sorted(cfg["seeds"]) != cache["seeds"] or cfg["periods"] != cache["periods"]
            or cfg["modes"] != [MODE] or sorted(f["seed"] for f in doc["flows"]) != cache["seeds"]):
        raise ValueError(f"incompatible evaluation panel in {name}")
    if name.startswith(("main_", "dev_")) and (not name.startswith(cache["panel"]+"_")
            or cfg["ablate"] != "none" or cfg["fixed"]):
        raise ValueError("control mislabeled as a primary panel")
    flows = sorted(doc["flows"], key=lambda f: f["seed"])
    rows = [compare(name, f, b, cfg["fixed"]) for f, b in zip(flows, cache["bounds"])]
    n = sum(r["arrived"] for r in rows)
    total = math.fsum(r["request_s"] for r in rows)
    aggregate = doc["aggregate"][str(MODE)]
    if (aggregate["n"] != n or aggregate["count"] != n or not close(aggregate["request_s"], total)
            or not close(aggregate["mean_s"], total/n)
            or aggregate["peak"] != max(r["peak"] for r in rows)
            or aggregate["severe"] != sum(r["severe"] for r in rows)):
        raise ValueError("aggregate mismatch")
    return dict(run=name, source=cfg["source"], step=cfg["step"], weight=doc["weight"], arrived=n,
                training_updates=source["config"]["updates"], variant=doc["variant"],
                ablate=cfg["ablate"], fixed=cfg["fixed"], summary_sha256=sha(summary), mean_s=total/n,
                peak=aggregate["peak"], severe=aggregate["severe"],
                independent_lower_mean_s=cache["aggregate"]["lower_mean_s"]), rows


def report_for(panel, run, names):
    cache = checked(panel, run)
    path = cache_path(panel)
    report = dict(complete=True, mode=MODE, panel=panel, dll=cache["dll"], dll_sha256=cache["dll_sha256"],
                  replay_sha256=sha(path), seeds=cache["seeds"], periods=cache["periods"],
                  independent=cache["aggregate"], panels=[], paired=[],
                  interpretation="Independent relaxation with exclusive uplink, full-rate directed "
                                 "hops and nominal peak whole-node service. No return path. "
                                 "Only after matching distinct actions on identical inputs, "
                                 "access_bound replaces exclusive uplink time by exact measured "
                                 "residence. Each gap is an upper bound on possible savings.")
    for name in names:
        info, rows = match(cache, name)
        report["panels"].append(info)
        report["paired"].extend(rows)
    if names:
        add_access(report, cache)
    suffix = "_".join(names)
    if len(suffix) > 90:
        suffix = hashlib.sha256(suffix.encode()).hexdigest()[:20]
    out = path.parent/("matched_"+suffix+".json" if suffix else "bound.json")
    publish(out, report)
    print(out, report["independent"], report["panels"], flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", help="train188 directory specifying the frozen physical runtime")
    parser.add_argument("--source", nargs="+", default=[], help="completed evaluate188 directories")
    parser.add_argument("--panel", choices=["main", "dev", "both"], default="main")
    args = parser.parse_args()
    if not args.run and not args.source:
        parser.error("specify --run or --source")
    if args.source and (args.panel == "both" or len(args.source) < 2 or len(set(args.source)) != len(args.source)):
        parser.error("matching requires at least two distinct evaluations from one panel")
    panels = list(PANELS) if args.panel == "both" else [args.panel]
    prepare(args.run, panels)
    for panel in panels:
        report_for(panel, args.run, args.source)


if __name__ == "__main__":
    main()
