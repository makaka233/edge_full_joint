"""REBUILD25 whole-network acceptance. One locked run, no parameter search."""
import ast
from concurrent.futures import ThreadPoolExecutor
import ctypes as ct
import json
from pathlib import Path
import re
import subprocess
from time import monotonic

import numpy as np
import torch

from verify_rebuild11 import (Environment, Feasibility, RESULTS, digest, load_library,
                              read_catalog, record, rows, write)
from agents.deployment.inference import sample
from agents.deployment.model import AgentD
from training.environment import DoublePtr, checked

BASE = RESULTS / "REBUILD25"
ROOT = BASE / "paired-r1"
DLL = BASE / "audit.dll"
SEEDS = (31000000, 31000016, 31000032, 31000048)
FIXED = ("R0", "R1", "R2", "R3")
DRAWS = ("D0", "D1")
WEEK, FORK, SHORT = 84, 36, 4
LIMIT = 65 * 60


def validate_catalog(dll):
    cat = read_catalog(dll)
    normal = load_library(BASE / "engine.dll")
    assert not hasattr(normal, "rebuild25_compare")
    old = RESULTS / "REBUILD14/paired-r1/200000-S5a.state"
    assert old.is_file() and old.with_suffix(".state.demand").is_file()
    with Environment(dll, 200000, 12) as env:
        try:
            env.restore(old)
        except RuntimeError as error:
            assert "simulation DLL error" in str(error)
        else:
            raise AssertionError("accepted REBUILD14 state")

    doc = Path("research/REBUILD24/SYSTEM_PARAMETERS.md").read_text(encoding="utf8")
    fields = [[x.strip() for x in line.split("|")[1:-1]] for line in doc.splitlines()]
    table = [v for v in fields if len(v) == 7 and v[0].isdigit()]
    np.testing.assert_array_equal(cat.stages[:, [4, 3, 6, 7]],
                                  np.array([r[3:] for r in table], dtype=float))
    for i, row in enumerate(table):
        assert cat.stages[i, 5] == (.001024 if row[2] == "V" else cat.stages[i+1, 4])
    np.testing.assert_array_equal(cat.nodes.sum(0), [504, 672, 9216])
    assert np.unique(cat.links[:, 2], return_counts=True)[1].tolist() == [64, 32, 8]
    source = Path("simulation/native/scenario.hpp").read_text(encoding="utf8")

    def array(name):
        raw = re.search(r" "+name+r"\[.*?= (.*?);", source, re.S)[1]
        return np.asarray(ast.literal_eval(raw.replace("{", "[").replace("}", "]")))

    length, route = array("ROUTE_L"), array("ROUTE")
    for lib in (normal, dll):
        other = read_catalog(lib)
        for key in ("links", "nodes", "stages"):
            np.testing.assert_array_equal(getattr(cat, key), getattr(other, key))
        paths, caps = np.empty((32, 32)), np.empty(104)
        lib.fast_paths.argtypes = [DoublePtr, DoublePtr]
        lib.fast_paths.restype = None
        lib.fast_paths(paths.ctypes.data_as(DoublePtr), caps.ctypes.data_as(DoublePtr))
        np.testing.assert_array_equal(caps, cat.links[:, 2])
        for i, j in np.ndindex(32, 32):
            cost, node = 0., i
            for e in route[i, j, :length[i, j]]:
                assert cat.links[e, 0] == node
                node = int(cat.links[e, 1])
                cost += 1. / caps[e]
            assert node == j and paths[i, j] == cost
    return cat


def layouts_for(dll, cat):
    check = Feasibility(cat.nodes[:, 1:], cat.stages[:, 6:])
    matrices = {}
    a, b = (0, 1, 4, 6), (7, 2, 5, 3)
    for shift, name in enumerate(FIXED):
        layout = np.zeros((22, 32), dtype=np.uint8)
        for r in range(4):
            for j in range(4):
                service = (2*r+j+shift) % 8
                stages = np.flatnonzero(cat.stages[:, 0] == service)
                layout[stages[-2], 8*r+a[j]] = 1
                layout[stages[-1], 8*r+b[j]] = 1
                if j == 3:
                    layout[stages[-1], 8*r+a[j]] = 1
                if len(stages) == 3:
                    for pos in (a[j], b[j], b[(j+1) % 4]):
                        layout[stages[0], 8*r+pos] = 1
        check.validate(layout)
        assert layout.sum() == 72
        matrices[name] = layout

    torch.manual_seed(20261216)
    model = AgentD(cat, feedback=True, center=True, occupancy=True).eval()
    with Environment(dll, SEEDS[0], SHORT, occupancy=True) as env:
        empty = env.observe()
    for i, name in enumerate(DRAWS):
        draw = sample(empty, model, np.random.default_rng(80000+i), check)
        layout = np.ascontiguousarray(draw["decision"]["layout"])
        check.validate(layout)
        assert layout.dtype == np.uint8
        matrices[name] = layout
        print(name, "replicas", layout.sum(), "seconds", draw["policy_s"], flush=True)
    return matrices


def observe(env, tick, tail):
    item = record(env, tick, tail)
    audit = np.empty(277)
    checked(env.dll.rebuild25_audit(env.handle, audit.ctypes.data_as(DoublePtr), audit.size))
    busy, shared = audit[5:].reshape(2, 136)
    assert np.all(shared >= 0) and np.all(shared <= busy + 1e-6)
    assert np.all(busy <= item["time"] + 1e-5)
    np.testing.assert_allclose(audit[:4].sum(), item["delay"], rtol=1e-8, atol=1e-6)
    item.update(parts=audit[:4].tolist(), peak=int(audit[4]), busy=busy.tolist(),
                shared=shared.tolist())
    return item


def filename(seed, name, flags=None, origin=None):
    if flags is not None:
        return f"cross-{seed}-{name}-{flags}"
    return f"{seed}-{origin+'-to-' if origin else ''}{name}"


def execute(dll, matrices, start, job, *, root=ROOT, snapshot=observe):
    seed, name, flags, origin = job
    tag = filename(*job)
    periods = SHORT if flags is not None or name in DRAWS else WEEK
    if monotonic()-start >= LIMIT:
        return False
    with Environment(dll, seed, periods, occupancy=True) as env, (root/f"{tag}.jsonl").open("x") as log:
        first = 0
        checked(dll.rebuild25_compare(env.handle, flags or 0))
        if origin:
            first = FORK
            source = root/f"{seed}-{origin}"
            env.restore(source.with_suffix(".state"))
            assert snapshot(env, first, False) == rows(source.with_suffix(".jsonl"))[first-1]
        for tick in range(first+1, periods+2):
            if monotonic()-start >= LIMIT:
                return False
            prior = env.report()
            done = env.step(matrices[name])
            item = snapshot(env, tick, tick > periods)
            print(json.dumps(item, allow_nan=False), file=log, flush=True)
            if done:
                assert tick >= periods
                break
            if tick <= periods:
                obs, bins = env.observe()
                assert bins == min(24, 8*tick)
                assert round(obs[:2048].sum()*900) == item["arrived"]-prior.arrived
                np.testing.assert_allclose(obs[7016:9064].sum()*900,
                                           item["delay"]+item["age"]-prior.area, rtol=1e-8)
                np.testing.assert_array_equal(obs[6144:6848], matrices[name].ravel())
                if tick == FORK:
                    env.save(root/f"{tag}.state")
            if tick % 12 == 0:
                print(f"{monotonic()-start:.1f}s {tag} tick={tick}", flush=True)
        print(f"{monotonic()-start:.1f}s {tag} tick={tick} settled={done}", flush=True)
        return done


def prefix(root=ROOT):
    scores = {}
    for seed in SEEDS:
        times = {}
        for key in FIXED:
            history = rows(root/f"{seed}-{key}.jsonl")
            if len(history) < FORK:
                return None
            item = history[FORK-1]
            times[key] = (item["delay"]+item["age"])/item["arrived"]
        scores[seed] = times
    write(root/"prefix.json", scores)
    return {s: min(FIXED, key=scores[s].get) for s in SEEDS}


def main():
    if not __debug__:
        raise RuntimeError("assertions must be enabled")
    torch.set_num_threads(1)
    dll = load_library(DLL)
    dll.rebuild25_compare.argtypes = [ct.c_void_p, ct.c_uint]
    dll.rebuild25_audit.argtypes = [ct.c_void_p, DoublePtr, ct.c_size_t]
    cat = validate_catalog(dll)
    ROOT.mkdir(parents=True, exist_ok=False)
    matrices = layouts_for(dll, cat)
    for k, layout in matrices.items():
        layout.tofile(ROOT/f"{k}.bin")
    weeks = [(s, k, None, None) for s in SEEDS for k in FIXED]
    cross = [(s, k, f, None) for f in range(8) for s in SEEDS for k in FIXED]
    agents = [(s, k, None, None) for s in SEEDS for k in DRAWS]
    assert len(weeks)*WEEK+12*(WEEK-FORK)+(len(cross)+len(agents))*SHORT == 2464
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    write(ROOT/"manifest.json", dict(commit=commit, seeds=SEEDS, dll=digest(DLL),
          engine=digest(BASE/"engine.dll"), seconds=LIMIT, budget=2464,
          hashes={k: digest(ROOT/f"{k}.bin") for k in matrices}))
    print("locked", commit, flush=True)
    start = monotonic()

    def run(job):
        return execute(dll, matrices, start, job)

    with ThreadPoolExecutor(max_workers=8) as pool:
        result = list(pool.map(run, weeks))
        origins = prefix()
        if origins:
            switches = [(s, k, None, origins[s]) for s in SEEDS for k in FIXED if k != origins[s]]
            result.extend(pool.map(run, switches+cross+agents))
    write(ROOT/"status.json", dict(complete=len(result) == 164 and all(result),
          settled=sum(result), elapsed=monotonic()-start))
    print((ROOT/"status.json").read_text())


if __name__ == "__main__":
    main()
