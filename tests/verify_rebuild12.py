"""REBUILD12 paired validation only. Reuse the production DLL and existing fixtures."""
from concurrent.futures import ThreadPoolExecutor
import csv
import json
import subprocess
from time import monotonic

import numpy as np
import torch

from verify_rebuild11 import (FORK, PERIOD, RESULTS, SOURCES, Feasibility, Environment,
                              digest, fixtures, load_library, read_catalog, record, rows, write)

BASE = RESULTS / "REBUILD12"
ROOT = BASE / "paired-r1"
DLL = BASE / "engine.dll"
GROUPS = {
    "ordinary": (201520, 201872, 202560, 203200),
    "S6": (241056, 242976, 244880, 269328),
    "S7": (205856, 234960, 258992, 316864),
    "control": (200000, 200016, 200048, 200096),
    "week": (30000000, 30000016),
}
DAY = tuple(s for group, seeds in GROUPS.items() if group != "week" for s in seeds)
WEEK = GROUPS["week"]
ADJACENT = (GROUPS["control"][0], GROUPS["S7"][0])
KEYS = ("base", *SOURCES)
LIMIT = 65*60


def prepare(dll):
    with (BASE/"seeds.csv").open(encoding="ascii") as f:
        selected = list(csv.DictReader(f))
    for group, seeds in GROUPS.items():
        assert tuple(int(r["seed"]) for r in selected if r["group"] == group) == seeds
    assert len(selected) == 18
    cat = read_catalog(dll)
    old = read_catalog(load_library(RESULTS/"REBUILD10/engine.dll"))
    expected = old.stages.copy()
    expected[[0, 2, 5, 11], 4] = [1.6, 1.024, 2.4, 4.096]
    expected[[2, 11], 5] = expected[[3, 12], 4] = .512
    for a, b in [(cat.nodes, old.nodes), (cat.links, old.links), (cat.stages, expected)]:
        np.testing.assert_array_equal(a, b)
    # Negative compatibility test before any simulation step.
    with Environment(dll, 90432, 12, occupancy=True) as empty:
        try:
            empty.restore(RESULTS/"REBUILD11/paired-r1/90432-C.state")
        except RuntimeError as exc:
            if "simulation DLL error" not in str(exc):
                raise
        else:
            raise AssertionError("accepted an old checkpoint")
    layouts = fixtures(cat)
    for name in ("two", "one"):
        layouts[name] = np.fromfile(RESULTS/f"REBUILD09/paired-r1/{name}.bin",
                                    dtype=np.uint8).reshape(22, 32)
    check = Feasibility(cat.nodes[:, 1:], cat.stages[:, 6:])
    for x in layouts.values():
        check.validate(x)
    for high, low in [("base", "two"), ("two", "one")]:
        diff = layouts[high].astype(int)-layouts[low]
        assert np.abs(diff).sum() == diff[18].sum() == 1
    return layouts, selected


def execute(dll, layouts, start, job):
    seed, name, origin = job
    if monotonic()-start >= LIMIT:
        return False
    periods = 84 if seed in WEEK else 12
    tag = f"{seed}-{origin+'-to-' if origin else ''}{name}"
    with Environment(dll, seed, periods, occupancy=True) as env, (ROOT/f"{tag}.jsonl").open("x") as log:
        first = FORK if origin else 0
        if origin:
            env.restore(ROOT/f"{seed}-{origin}.state")
            before = record(env, FORK, False)
            assert before == rows(ROOT/f"{seed}-{origin}.jsonl")[FORK-1]
            print(json.dumps(before), file=log, flush=True)
        prior = env.report()
        for tick in range(first+1, periods+2):
            if monotonic()-start >= LIMIT:
                return False
            done = env.step(layouts[name])
            item = record(env, tick, tick > periods)
            print(json.dumps(item, allow_nan=False), file=log, flush=True)
            if done:
                assert tick >= periods
                break
            if tick <= periods:
                raw, bins = env.observe()
                assert bins == min(tick*8, 24)
                assert round(raw[:2048].sum()*900) == item["arrived"]-prior.arrived
                np.testing.assert_allclose(raw[7016:9064].sum()*900,
                                           item["delay"]+item["age"]-prior.area, rtol=1e-8)
                np.testing.assert_array_equal(raw[6144:6848], layouts[name].ravel())
                if not origin and seed in DAY and tick == FORK and name in KEYS:
                    env.save(ROOT/f"{tag}.state")
            prior = env.report()
        print(f"{monotonic()-start:.1f}s {tag} tick={tick} settled={done}", flush=True)
        return done


def prefix_choice():
    values = {}
    for name in KEYS:
        prefix = [rows(ROOT/f"{seed}-{name}.jsonl")[1] for seed in DAY]
        values[name] = 1000*sum(r["delay"]+r["age"] for r in prefix)/sum(r["arrived"] for r in prefix)
    best = min(values, key=values.get)
    write(ROOT/"prefix.json", dict(origin=best, prefix_ms=values))
    return best


def main():
    if not __debug__:
        raise RuntimeError("run with assertions enabled")
    torch.set_num_threads(1)
    dll = load_library(DLL)
    layouts, selected = prepare(dll)
    ROOT.mkdir(parents=True, exist_ok=False)
    for name, layout in layouts.items():
        layout.tofile(ROOT/f"{name}.bin")
    revision = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    write(ROOT/"manifest.json", dict(commit=revision, dll=digest(DLL), groups=GROUPS,
          seed_info=selected, adjacent=ADJACENT, sources=SOURCES, seconds=LIMIT,
          hashes={k: digest(ROOT/f"{k}.bin") for k in layouts}))
    static = [(s, k, None) for s in DAY for k in KEYS]
    adjacent = [(s, k, None) for s in ADJACENT for k in ("two", "one")]
    weekly = [(s, k, None) for k in KEYS for s in WEEK]
    start = monotonic()

    def run(job):
        return execute(dll, layouts, start, job)

    with ThreadPoolExecutor(max_workers=8) as pool:
        first = list(pool.map(run, weekly[:3]+static+adjacent))
        if not all(first):
            write(ROOT/"status.json", dict(complete=False, elapsed=monotonic()-start))
            return
        origin = prefix_choice()
        switches = [(s, k, origin) for s in DAY for k in KEYS if k != origin]
        assert 12*(len(static)+len(adjacent))+84*len(weekly)+8*len(switches) == 2360
        final = list(pool.map(run, weekly[3:]+switches))
    write(ROOT/"status.json", dict(complete=all(final), elapsed=monotonic()-start))
    print((ROOT/"status.json").read_text())


if __name__ == "__main__":
    main()
