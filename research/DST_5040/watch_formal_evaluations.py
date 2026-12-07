"""Evaluate the registered frozen snapshots as a fresh five-seed training run progresses."""
import argparse
from collections import defaultdict
import json
import os
from pathlib import Path
from statistics import mean
import subprocess
import sys
import time

from scripts.prepare_joint_inputs import PROJECT
from research.DST_5040.summarize_policy_ablation import FAULTS, QUANTITIES, csv_file, read_arm

SEEDS = tuple(range(20261113, 20261118))
OBSERVATIONS = {
    0: ("A", "test2", "B"), 96: ("A",), 704: ("test2", "B"),
    1712: ("test2", "B"), 3056: ("test2", "B"), 5040: ("A", "test2", "B"),
}


def worker_path(root, seed):
    return root / "training" / "workers" / "paired" / str(seed)


def checkpoint(root, seed, gs):
    if gs == 96:
        return worker_path(root, seed) / "handover.pt"
    return root / "snapshots" / str(seed) / f"{gs}.pt"


def prepare_initial(root, seed, env):
    output = checkpoint(root, seed, 0)
    worker = worker_path(root, seed)
    if not output.exists() and (worker / "initial.json").exists():
        subprocess.run([sys.executable, "-m", "research.DST_5040.formal_initial",
                        "--seed", str(seed), "--worker", str(worker), "--output", str(output)],
                       cwd=PROJECT, env=env, check=True)


def save_status(path, status):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(status, indent=2), encoding="utf-8")
    temp.replace(path)


def summarize(root, completed, seeds):
    rows = []
    groups = defaultdict(list)
    demand = {}
    policies = {}
    for seed, gs, case in sorted(completed):
        folder = root / "evaluation" / str(seed) / f"gs_{gs}" / case
        row, model, flows, _ = read_arm(folder, seed, case, "baseline", folder=folder)
        if model["training_gs"] != gs or policies.setdefault((seed, gs), model["active_hashes"]) != model["active_hashes"]:
            raise ValueError(f"Evaluation checkpoint identity differs at {folder}")
        if demand.setdefault(case, flows) != flows:
            raise ValueError(f"Evaluation arrivals differ at {folder}")
        row.pop("arm")
        row["gs"] = gs
        rows.append(row)
        groups[gs, case].append(row)

    means = []
    for (gs, case), group in sorted(groups.items()):
        means.append(dict(gs=gs, case=case, evaluated_seeds=len(group), registered_seeds=len(seeds),
                          within_350_ms=sum(row["e2e_ms"] <= 350 for row in group),
                          within_400_ms=sum(row["e2e_ms"] <= 400 for row in group),
                          **{key: mean(row[key] for row in group) for key in QUANTITIES},
                          **{key: sum(row[key] for row in group) for key in FAULTS}))
    csv_file(root / "evaluation" / "per_seed.csv", rows)
    csv_file(root / "evaluation" / "checkpoint_means.csv", means)


def watch(args):
    root = args.run.resolve()
    log_dir = root / "evaluation-logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ, OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1")
    registration = root / "run.json"
    plan = json.loads(registration.read_text()) if registration.exists() else {}
    seeds = plan.get("seeds", SEEDS)
    budget = plan.get("factual_windows", 5040)
    jobs = {(s, g, c) for g, cases in OBSERVATIONS.items() if g <= budget for s in seeds for c in cases}
    jobs.update((s, budget, c) for s in seeds for c in ("A", "test2", "B"))
    active, done, skipped, errors, attempts = {}, set(), set(), {}, {}
    monitor = log_dir / "progress.json"
    while True:
        # Preserve an early-stop endpoint at its own true training budget.
        early = {}
        for seed in seeds:
            prepare_initial(root, seed, env)
            receipt = worker_path(root, seed) / "finished.json"
            if receipt.is_file():
                result = json.loads(receipt.read_bytes())
                if result["stopped"]:
                    gs = int(result["checkpoint_gs"])
                    early[seed] = gs
                    jobs.update((seed, gs, c) for c in ("A", "test2", "B"))
        for key, (proc, handle) in list(active.items()):
            rc = proc.poll()
            if rc is None:
                continue
            handle.close()
            del active[key]
            if rc:
                attempts[key] = attempts.get(key, 0) + 1
                if attempts[key] >= 2:
                    errors[key] = rc
        for key in sorted(jobs, key=lambda t: (t[1], ("A", "test2", "B").index(t[2]), t[0])):
            if key in done or key in active or key in errors or key in skipped:
                continue
            seed, gs, case = key
            dest = root / "evaluation" / str(seed) / f"gs_{gs}" / case
            if (dest / "metrics.json").is_file():
                if not (dest / "registration.json").is_file() or not (dest / "flows.json").is_file():
                    raise ValueError(f"Incomplete output in {dest}")
                done.add(key)
                continue
            if gs > early.get(seed, gs):
                skipped.add(key)
                continue
            ckpt = checkpoint(root, seed, gs)
            if early.get(seed) == gs and not ckpt.is_file():
                ckpt = worker_path(root, seed) / "last.pt"
            if not ckpt.is_file() or len(active) >= args.parallel:
                continue
            # On restart retain the unfinished attempt under its own name.
            if dest.exists():
                dest.rename(dest.with_name(f"{case}.incomplete.{time.time_ns()}"))
            dest.parent.mkdir(parents=True, exist_ok=True)
            cmd = [sys.executable, "-m", "research.DST_5040.evaluate_policy_ablation",
                   "--case", case, "--checkpoint", str(ckpt), "--expected-gs", str(gs),
                   "--expected-seed", str(seed), "--output", str(dest)]
            for name, reference in args.reference:
                if name == case:
                    cmd += ["--flow-reference", str(Path(reference).resolve())]
            log = (log_dir / f"{seed}_{gs}_{case}.log").open("a", encoding="utf-8")
            active[key] = (subprocess.Popen(cmd, cwd=PROJECT, env=env, stdout=log, stderr=subprocess.STDOUT), log)
        save_status(monitor, dict(total=len(jobs), completed=len(done), running=list(active),
                                  skipped_beyond_safety_stop=sorted(skipped), errors=list(errors.items())))
        if len(done) + len(errors) + len(skipped) == len(jobs):
            break
        time.sleep(3)
    if errors:
        raise RuntimeError(f"Evaluation errors: {errors}")
    summarize(root, done, seeds)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--parallel", type=int, choices=range(1, 10), default=2)
    parser.add_argument("--reference", nargs=2, action="append", default=[], metavar=("CASE", "FLOWS_JSON"))
    args = parser.parse_args()
    from edge_joint.adaptive_storage import run_lock
    with run_lock(args.run.resolve() / "evaluation-logs"):
        watch(args)
