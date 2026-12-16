"""REBUILD14: paired validation with the production DLL. No policy or training."""
from concurrent.futures import ThreadPoolExecutor
import subprocess
from time import monotonic

import numpy as np
import torch

import verify_rebuild12 as runner
from analyze_rebuild12 import read
from verify_rebuild12 import (DAY, FORK, GROUPS, RESULTS, WEEK, Environment, Feasibility,
                              digest, load_library, read_catalog, write)


BASE = RESULTS / "REBUILD14"
DLL = BASE / "engine.dll"
ROOT = BASE / "paired-r1"
PRIOR = RESULTS / "REBUILD13" / "paired-r1"

# Human-readable one-based stage and node IDs. Only the test fixtures use these.
COMMON = {
    1: (2, 6, 15, 24, 28, 31), 2: (2, 15), 3: (7, 9, 19, 32),
    4: (7, 19), 5: (5, 16), 6: (4, 12, 21, 22, 32),
    7: (12, 21), 8: (5, 16), 9: (9, 10, 27, 29), 10: (10, 27),
    11: (6, 10, 24, 27), 12: (1, 6, 24, 32), 13: (14, 31),
    15: (1, 4, 22, 28), 17: (1, 4, 5, 16, 22),
    18: (9, 14, 28, 29, 31, 32), 20: (9, 14, 29),
    21: (2, 5, 6, 12, 15, 16, 21, 24, 31, 32),
    22: (2, 4, 5, 6, 12, 15, 16, 21, 22, 24, 29, 31),
}
SITES = {
    "a": ({14: (3, 17), 16: (13, 18, 20, 25), 19: (8, 11, 26, 30)}, 23),
    "b": ({14: (17, 18), 16: (13, 20, 23, 25), 19: (3, 8, 26, 30)}, 11),
}
ASSIGNMENTS = {"S6": 16, "S7": 19, "S5": 14}
KEYS = tuple(service + site for site in SITES for service in ASSIGNMENTS)


def fixtures(cat):
    check = Feasibility(cat.nodes[:, 1:], cat.stages[:, 6:])
    assert set(COMMON) == set(range(1, 23)) - set(ASSIGNMENTS.values())
    layouts = {}
    for site, (core, spare) in SITES.items():
        for service, stage in ASSIGNMENTS.items():
            targets = {**COMMON, **core, stage: core[stage] + (spare,)}
            x = np.zeros((22, 32), dtype=np.uint8)
            for j, nodes in targets.items():
                x[j-1, np.asarray(nodes)-1] = 1
                assert sorted(nodes) == (np.flatnonzero(x[j-1])+1).tolist()
            check.validate(x)
            assert x.sum() == 92
            assert x[[13, 15, 18]].sum(axis=1).tolist() == [
                n + int(j == stage) for j, n in ((14, 2), (16, 4), (19, 4))]
            layouts[service+site] = x
        for service in ("S7", "S5"):
            delta = layouts["S6"+site] != layouts[service+site]
            assert delta.sum() == delta[:, spare-1].sum() == 2
    return layouts


def prepare(dll):
    assert read(PRIOR/"status.json")["complete"]
    assert digest(runner.DLL) == read(PRIOR/"manifest.json")["dll"]
    cat = read_catalog(dll)
    old = read_catalog(load_library(runner.DLL))
    nodes, stages = old.nodes.copy(), old.stages.copy()
    nodes[[18, 24], :2] = [[14, 20], [10, 24]]
    nodes[[16, 8], 1] = [24, 20]
    nodes[[12, 19, 16, 25], 2] = [128, 128, 256, 256]
    stages[[13, 15, 18], 6:] = [[23, 160], [23, 2], [14, 160]]
    for actual, expected in ((cat.nodes, nodes), (cat.links, old.links), (cat.stages, stages)):
        np.testing.assert_array_equal(actual, expected)
    np.testing.assert_array_equal(nodes.sum(axis=0), [384, 704, 4608])
    eligible = (nodes[None, :, 1:] >= stages[[13, 15, 18], None, 6:]).all(axis=2)
    assert eligible.sum(axis=1).tolist() == [7, 10, 8]
    assert eligible.any(axis=0).sum() == 11
    prior = PRIOR/f"{DAY[0]}-CU.state"
    assert prior.is_file() and prior.with_suffix(".state.demand").is_file()
    with Environment(dll, DAY[0], 12, occupancy=True) as env:
        try:
            env.restore(prior)
        except RuntimeError as exc:
            if "simulation DLL error" not in str(exc):
                raise
        else:
            raise AssertionError("accepted an old checkpoint")
    return fixtures(cat)


def main():
    if not __debug__:
        raise RuntimeError("verification requires assertions")
    torch.set_num_threads(1)
    dll = load_library(DLL)
    layouts = prepare(dll)
    ROOT.mkdir(parents=True, exist_ok=False)
    for k, x in layouts.items():
        x.tofile(ROOT/f"{k}.bin")
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    write(ROOT/"manifest.json", dict(commit=commit, groups=GROUPS, dll=digest(DLL),
          hashes={k: digest(ROOT/f"{k}.bin") for k in KEYS}, seconds=runner.LIMIT))
    print("verified inputs", commit, KEYS, flush=True)
    days = [(s, k, None) for s in DAY for k in KEYS]
    weeks = [(s, k, None) for k in KEYS for s in WEEK]
    assert len(days)*12 + len(weeks)*84 + len(DAY)*(len(KEYS)-1)*(12-FORK) == 2800

    # Use the exact same step, history, checkpoint and prefix code as REBUILD12.
    original = runner.ROOT, runner.KEYS
    runner.ROOT, runner.KEYS = ROOT, KEYS
    start = monotonic()

    def run(job):
        return runner.execute(dll, layouts, start, job)

    try:
        with ThreadPoolExecutor(max_workers=8) as pool:
            first = list(pool.map(run, weeks[:6]+days))
            complete = all(first)
            if complete:
                origin = runner.prefix_choice()
                print("prefix", origin, flush=True)
                forks = [(s, k, origin) for s in DAY for k in KEYS if k != origin]
                last = list(pool.map(run, weeks[6:]+forks))
                complete = all(last)
    finally:
        runner.ROOT, runner.KEYS = original
    write(ROOT/"status.json", dict(complete=complete, elapsed=monotonic()-start))
    print((ROOT/"status.json").read_text())


if __name__ == "__main__":
    main()
