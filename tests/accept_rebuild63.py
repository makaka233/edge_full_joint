"""One fixed, full-network REBUILD62 capacity check. Never used by Agent-D."""
from concurrent.futures import ThreadPoolExecutor
import os
from pathlib import Path
import subprocess
from time import time

import numpy as np

import accept_rebuild60 as system
from verify_rebuild51 import HASHES, FIXED, HORIZON, digest, record
from verify_rebuild60 import fingerprint, library, version
from training.environment import Environment, read_catalog
from training.paired import fixed47
from training.rebuild58 import TRIALS, CONFIG, read

ROOT = Path("runs/results/REBUILD63")
RUN = ROOT/"fixed"
SEEDS = tuple(range(59000000, 59000128, 16))
ENGINE = TRIALS["rebuild62"]
REFERENCE = "4ccf263d5eb228ba4d8f7491a39650558f8627e2"


def templates(cat):
    # REBUILD51 deterministic rotations without depending on its legacy DLL.
    a, b = (0, 1, 4, 6), (7, 2, 5, 3)
    result = {}
    for shift, key in enumerate(FIXED):
        x = np.zeros((22, 32), dtype=np.uint8)
        for region, j in np.ndindex(4, 4):
            stages = np.flatnonzero(cat.stages[:, 0] == (2*region+j+shift) % 8)
            offset = 8*region
            x[stages[-2], offset+a[j]] = x[stages[-1], offset+b[j]] = 1
            if j == 3:
                x[stages[-1], offset+a[j]] = 1
            if len(stages) == 3:
                for pos in (a[j], b[j], b[(j+1) % 4]):
                    x[stages[0], offset+pos] = 1
        assert fingerprint(x) == HASHES[key]
        result[key] = x
    return result


def prepare():
    cfg = read(CONFIG)
    assert SEEDS == tuple(cfg["eval_seed"]+i*cfg["stream_stride"] for i in range(cfg["lanes"]))
    assert HORIZON == cfg["window"] == 168
    ENGINE.load()
    dll = library(ENGINE.engine, 600)
    cat = read_catalog(dll)
    base = templates(cat)
    layouts = {}
    for seed in SEEDS:
        with Environment(dll, seed, HORIZON, occupancy=True) as env:
            frame = env.resources()
            layouts[seed] = {k: np.ascontiguousarray(fixed47(x, cat, frame, extend=True), np.uint8)
                             for k, x in base.items()}
            assert len({fingerprint(x) for x in layouts[seed].values()}) == 4
    return dll, layouts


def summarize():
    result = {}
    for seed in SEEDS:
        paths = {key: system.rows(seed, key) for key in FIXED}
        for key, rows in paths.items():
            for j, row in enumerate(rows):
                assert row["layout"] == key and row["tick"] == j+1
                if j >= HORIZON:
                    assert row["time"] >= HORIZON*7200
                elif not row["risk"]["reason"]:
                    assert row["time"] == (j+1)*7200
            if system.outcome(rows) == "settled":
                assert len(rows) >= HORIZON and rows[-1]["completed"] == rows[-1]["arrived"]
            for other in FIXED:
                if other >= key:
                    continue
                for a,b in zip(rows[:HORIZON],paths[other][:HORIZON]):
                    system.check_stream(a,b)
        result[seed] = {k: system.rollup(rs) for k,rs in paths.items()}
    return result


def run():
    if not __debug__:
        raise RuntimeError("assertions required")
    subprocess.run(["git", "diff", "--quiet", REFERENCE, "--", "training", "agents/deployment",
                    "simulation/native", str(CONFIG), "tests/fixtures/rebuild62"], check=True)
    system.RUN = RUN
    start = time()
    deadline = start + 3600
    RUN.mkdir(parents=True)
    dll, layouts = prepare()
    record(RUN/"manifest.json", dict(commit=version(), reference=REFERENCE, pid=os.getpid(),
           start=start, deadline=deadline, engine=ENGINE.engine_hash(), config=digest(CONFIG),
           seeds=SEEDS, periods=HORIZON, controls=FIXED, lanes=8,
           layout_sha={s:{k:fingerprint(x) for k,x in m.items()} for s,m in layouts.items()}))

    def worker(seed):
        for key in FIXED:
            if time() >= deadline:
                return
            system.run_case(dll, seed, key, [key]*HORIZON, 0, layouts[seed], deadline,
                            system.rows(seed, FIXED[0]) if key != FIXED[0] else None)

    state = "error"
    try:
        with ThreadPoolExecutor(max_workers=8) as pool:
            list(pool.map(worker, SEEDS))
        report = summarize()
        record(RUN/"summary.json", report)
        state = "deadline" if time() >= deadline else "ended"
    finally:
        record(RUN/"end.json", dict(state=state, finish=time(), seconds=time()-start))
    print("REBUILD63", state, flush=True)


if __name__ == "__main__":
    run()
