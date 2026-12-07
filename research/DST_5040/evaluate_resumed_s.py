"""Evaluate the two resumed S-learning arms on registered complete physical demands."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import time

from scripts.prepare_joint_inputs import PROJECT

SEEDS = tuple(range(20261113, 20261118))
CASES = ("A", "test2", "B")
ARMS = ("learn", "frozen")


def ready(root, arm, seed):
    stage = root / arm
    worker = stage / "workers" / "paired" / str(seed)
    receipt = worker / "finished.json"
    if not receipt.exists():
        return None
    state = json.loads(receipt.read_bytes())
    gs = int(state["checkpoint_gs"])
    if state["stopped"]:
        return gs
    if gs != 2048:
        raise ValueError(f"Unexpected training budget {gs} in {worker}")
    # The native final A run has released the training worker at this point.
    return gs if (stage / "episodes/paired" / str(seed) / "holdout/last.json").is_file() else None


def run(args):
    root = args.run.resolve()
    logs = root / "evaluation-logs"
    logs.mkdir(parents=True, exist_ok=True)
    jobs = [(arm, seed, case) for case in CASES for seed in args.seeds for arm in ARMS]
    env = dict(os.environ, OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1")
    active, done, errors, trials = {}, set(), {}, {}
    while len(done) + len(errors) < len(jobs):
        budgets = {(a, s): ready(root, a, s) for a in ARMS for s in args.seeds}
        limit = args.parallel if all(v is not None for v in budgets.values()) else args.concurrent_with_training
        for key, (process, handle) in list(active.items()):
            code = process.poll()
            if code is None:
                continue
            del active[key]
            handle.close()
            if code:
                trials[key] = trials.get(key, 0) + 1
                if trials[key] >= 2:
                    errors[key] = code
        for key in jobs:
            if key in active or key in errors or key in done:
                continue
            arm, seed, case = key
            dest = root / "evaluation" / arm / str(seed) / case
            if (dest / "metrics.json").exists():
                done.add(key)
                continue
            gs = budgets[arm, seed]
            if gs is None or len(active) >= limit:
                continue
            if dest.exists():
                dest.rename(dest.with_name(f"{case}.incomplete.{time.time_ns()}"))
            ckpt = root / arm / "workers/paired" / str(seed) / "last.pt"
            cmd = [sys.executable, "-m", "research.DST_5040.evaluate_policy_ablation", "--case", case,
                   "--expected-gs", str(gs), "--expected-seed", str(seed),
                   "--checkpoint", str(ckpt), "--output", str(dest)]
            for name, path in args.reference:
                if name == case:
                    cmd += ["--flow-reference", str(Path(path).resolve())]
            handle = (logs / f"{arm}_{seed}_{case}.log").open("a", encoding="utf-8")
            active[key] = (subprocess.Popen(cmd, cwd=PROJECT, env=env, stdout=handle,
                                            stderr=subprocess.STDOUT), handle)
        temp = logs / "progress.tmp"
        temp.write_text(json.dumps(dict(total=len(jobs), completed=len(done), running=list(active),
                                        errors=list(errors.items()), ready=[
                                            [a, s, gs] for (a, s), gs in budgets.items() if gs is not None]),
                                   indent=2), encoding="utf-8")
        temp.replace(logs / "progress.json")
        if len(done) + len(errors) < len(jobs):
            time.sleep(5)
    if errors:
        raise RuntimeError(f"Evaluation failed: {errors}")


if __name__ == "__main__":
    from edge_joint.adaptive_storage import run_lock
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--run", type=Path, required=True)
    cli.add_argument("--seeds", type=int, nargs="+", default=SEEDS)
    cli.add_argument("--parallel", type=int, choices=range(1, 11), default=6)
    cli.add_argument("--concurrent-with-training", type=int, choices=range(1, 6), default=2)
    cli.add_argument("--reference", nargs=2, action="append", default=[], metavar=("CASE", "FLOWS_JSON"))
    args = cli.parse_args()
    with run_lock(args.run.resolve() / "evaluation-logs"):
        run(args)
