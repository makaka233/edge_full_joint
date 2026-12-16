"""Fixed-layout and matched switch validation with the unchanged REBUILD10 DLL."""
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
from hashlib import sha256
import json
from pathlib import Path
import subprocess
import sys
from time import monotonic

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from agents.deployment.feasibility import Feasibility
from training.environment import Environment, load_library, read_catalog


RESULTS = Path("runs/results")
ROOT = RESULTS / "REBUILD11" / "paired-r1"
PRIOR = RESULTS / "REBUILD10"
DLL = PRIOR / "engine.dll"
EVENT = (90432, 90640, 90688, 91520, 92256, 92560, 92640, 93376)
CONTROL = (90000, 90032, 90048, 90064)
WEEK = (130000, 130016)
DAY = EVENT + CONTROL
SOURCES = {"A": (16, 70004), "B": (16, 70013), "C": (32, 70003), "D": (32, 70016)}
LIMIT = 3000
PERIOD = 7200
FORK = 4


def write(path, obj):
    path.write_text(json.dumps(obj, indent=2, allow_nan=False), encoding="utf-8")


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def fixtures(catalog):
    base = RESULTS / "REBUILD09/paired-r1/base.bin"
    assert digest(base) == "718bc142969a0bf75d9bacfeb5212a3c1747bce3e1fafacd13f71c3287d58ce4"
    layouts = {"base": np.fromfile(base, np.uint8).reshape(22, 32)}
    for name, (version, seed) in SOURCES.items():
        folder = PRIOR / f"eval-{version:03d}"
        files = sorted(folder.glob("actions-*.pt"))
        batch = torch.load(files[(seed-70000)//8], map_location="cpu", weights_only=False)
        layouts[name] = np.ascontiguousarray(batch[seed][0]["decision"]["layout"])
    check = Feasibility(catalog.nodes[:, 1:], catalog.stages[:, 6:])
    for layout in layouts.values():
        assert layout.dtype == np.uint8
        check.validate(layout)
    return layouts


def record(env, tick, tail):
    r = env.report()
    a = env.audit()
    assert r.arrived == r.completed + r.pending == sum(a["counts"])
    assert np.isclose(sum(a["delay"]), r.delay, rtol=1e-8)
    if not tail:
        assert r.time == tick*PERIOD
    if r.done:
        assert r.pending == 0 and r.arrived > 0
    return dict(tick=tick, tail=tail, **asdict(r), audit=a)


def rows(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def run(dll, layouts, start, job):
    seed, name, origin = job
    if monotonic()-start >= LIMIT:
        return False
    periods = 84 if seed in WEEK else 12
    tag = f"{seed}-{origin+'-to-' if origin else ''}{name}"
    with Environment(dll, seed, periods, occupancy=True) as env, (ROOT/f"{tag}.jsonl").open("x") as log:
        first = 0
        if origin:
            first = FORK
            env.restore(ROOT/f"{seed}-{origin}.state")
            before = record(env, first, False)
            assert before == rows(ROOT/f"{seed}-{origin}.jsonl")[first-1]
            print(json.dumps(before), file=log, flush=True)
        for tick in range(first+1, periods+2):
            if monotonic()-start >= LIMIT:
                return False
            done = env.step(layouts[name])
            item = record(env, tick, tick > periods)
            print(json.dumps(item, allow_nan=False), file=log, flush=True)
            if not origin and seed in DAY and tick == FORK and not done:
                env.save(ROOT/f"{tag}.state")
            if done:
                assert tick >= periods
                break
        print(f"{monotonic()-start:.1f}s {tag} tick={tick} settled={done}", flush=True)
        return done


def prefix_choice(layouts):
    # Only the pre-event interval is available to this comparison.
    values = {}
    for name in layouts:
        prefix = [rows(ROOT/f"{seed}-{name}.jsonl")[1] for seed in DAY]
        values[name] = 1000*sum(r["delay"]+r["age"] for r in prefix)/sum(r["arrived"] for r in prefix)
    best = min(values, key=values.get)
    write(ROOT/"prefix.json", dict(origin=best, prefix_ms=values))
    return best


def main():
    if not __debug__:
        raise RuntimeError("run with assertions enabled")
    torch.set_num_threads(1)
    assert digest(DLL) == "c5a5a6fe37dec6d021627b676073753fd5e69a4b6b5a3a51f04f3896d52728ad"
    dll = load_library(DLL)
    layouts = fixtures(read_catalog(dll))
    ROOT.mkdir(parents=True, exist_ok=False)
    for name, x in layouts.items():
        x.tofile(ROOT/f"{name}.bin")
    revision = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    write(ROOT/"manifest.json", dict(commit=revision, dll=digest(DLL), event=EVENT,
         control=CONTROL, week=WEEK, sources=SOURCES, seconds=LIMIT,
         hashes={k: digest(ROOT/f"{k}.bin") for k in layouts}))
    start = monotonic()
    static = [(s, k, None) for s in DAY for k in layouts]
    weekly = [(s, k, None) for k in layouts for s in WEEK]

    def execute(job):
        return run(dll, layouts, start, job)

    with ThreadPoolExecutor(max_workers=8) as pool:
        # Mix four weekly jobs into the first wave to avoid a long serial tail.
        first = list(pool.map(execute, weekly[:4] + static))
        if not all(first):
            print("Incomplete initial wave. See retained boundary records.")
            return
        origin = prefix_choice(layouts)
        switches = [(s, k, origin) for s in DAY for k in layouts if k != origin]
        assert 12*len(static)+84*len(weekly)+8*len(switches) == 1944
        final = list(pool.map(execute, weekly[4:] + switches))
    write(ROOT/"status.json", dict(complete=all(final), elapsed=monotonic()-start))
    print((ROOT/"status.json").read_text())


if __name__ == "__main__":
    main()
