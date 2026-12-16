"""Explicit, bounded replay of recorded actions. No agent or optimizer steps."""
import argparse
import hashlib
import json
import subprocess
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
from pathlib import Path
from time import perf_counter

import torch

from training.environment import Environment, load_library


ROOT = Path("runs/results/REBUILD04")
OLD = ROOT / "seed41-42-r1"
CASES = {"normal": [(41, 1)], "backlog": [(42, 4), (42, 3), (41, 10), (41, 11)]}


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def replay(dll, run, out, seed, period):
    cfg = run["manifest"]["config"]
    steps = run["steps"][cfg["demand_seeds"].index(seed)]
    item = steps[period - 1]
    name = f"seed{seed}-step{period:02}.state"
    expected, actual = OLD / name, out / name
    source = OLD / f"seed{seed}-step{period-1:02}.state"
    with Environment(dll, seed, cfg["window_periods"]) as env:
        env.restore(source)
        start = perf_counter()
        env.step(item["decision"]["layout"])
        elapsed = perf_counter() - start
        report = asdict(env.report())
        obs, valid = env.observe()
        env.save(actual)
    old_obs, old_valid = steps[period]["observation"]
    checks = dict(report=report == item["report"],
                  observation=valid == old_valid and obs.tobytes() == old_obs.tobytes(),
                  demand=digest(Path(str(actual)+".demand")) == digest(Path(str(expected)+".demand")),
                  state=digest(actual) == digest(expected))
    result = dict(seed=seed, period=period, old_s=item["simulation_s"], replay_s=elapsed,
                  ratio=item["simulation_s"]/elapsed, checks=checks, report=report,
                  before=digest(source), reference=digest(expected), replay=digest(actual))
    (out / (name+".json")).write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result), flush=True)
    if not all(checks.values()):
        raise RuntimeError(f"Replay mismatch for {name}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("group", choices=CASES)
    args = parser.parse_args()
    target = args.folder / "engine.dll"
    dll = load_library(target)
    run = torch.load(OLD / "checkpoint.pt", map_location="cpu", weights_only=False)
    if digest(ROOT / "engine.dll") != run["manifest"]["dll_sha256"]:
        raise RuntimeError("Reference DLL changed")
    out = args.folder / args.group
    out.mkdir(exist_ok=False)
    meta = dict(sha=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
                engine_source=digest(Path("simulation/native/native_exact.cpp")),
                dll=digest(target), reference=run["manifest"], cases=CASES[args.group])
    (out / "manifest.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    with ThreadPoolExecutor(max_workers=2) as pool:
        tasks = [pool.submit(replay, dll, run, out, *case) for case in CASES[args.group]]
        for task in tasks:
            task.result()


if __name__ == "__main__":
    main()
