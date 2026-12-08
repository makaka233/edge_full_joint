"""Evaluate every jointly published training snapshot without touching the live run."""

from datetime import datetime
import json
import os
from pathlib import Path
from statistics import mean
import subprocess
import sys

from research.D_LEARNED.evaluate import HOLDOUTS
from research.S_LEARNED.paired_report import load_arm
from scripts.joint_compare_frozen import file_hash


TRAIN = Path("runs/results/DST_cold_v2_4400")
ROOT = Path("runs/results/DST_cold_v2_validation_4400/interim_evaluation")
SOURCE = "2d86f127effbe9536f611ed1dc4d9065115ccd0e"
SEEDS = range(20261113, 20261118)


def read(path):
    return json.loads(path.read_bytes())


def write(path, value):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temp.replace(path)


def clock():
    return datetime.now().astimezone().isoformat(timespec="seconds")


def registered_snapshots():
    snapshots = {}
    for seed in SEEDS:
        available = {}
        for path in sorted((TRAIN / "snapshots" / str(seed)).glob("*.json")):
            gs = int(path.stem)
            meta = read(path)
            checkpoint = path.with_suffix(".pt")
            if (meta["seed"], meta["gs"], meta["arm"]) != (seed, gs, "direct-matrix"):
                raise ValueError(f"Inconsistent checkpoint metadata {path}")
            if meta["scheduler_specification"].get("cold_sampling") != "resident-count":
                raise ValueError(f"Wrong scheduler {path}")
            if file_hash(checkpoint) != meta["checkpoint_sha256"]:
                raise ValueError(f"Checkpoint changed {checkpoint}")
            available[gs] = {"sha256": meta["checkpoint_sha256"], "hashes": meta["hashes"]}
        snapshots[seed] = available
    return snapshots


def audit(snapshots, points):
    data, aggregates = [], []
    for demand, index in HOLDOUTS:
        case = f"{demand}.test.{index}"
        reference = None
        for gs in sorted(points):
            group = []
            for seed in SEEDS:
                folder = ROOT / "results" / str(seed) / case / f"joint{gs}"
                m, flows, windows, _ = load_arm(folder)
                receipt = read(folder / "registration.json")
                base = receipt["base"]
                saved = snapshots[seed][gs]
                if (receipt["timing"] != "joint" or len(windows) != 16
                        or (base["seed"], base["training_gs"]) != (seed, gs)
                        or base["file"]["sha256"] != saved["sha256"] or receipt["hashes"] != saved["hashes"]):
                    raise ValueError(f"Unexpected evaluated checkpoint: {folder}")
                if reference is None:
                    reference = flows
                if flows != reference:
                    raise ValueError(f"External flows differed: {folder}")
                group.append(dict(seed=seed, case=case, gs=gs, requests=m["requests"],
                                  completed_ms=None if m["task_e2e"] is None else 1000*m["task_e2e"],
                                  penalized_ms=1000*m["task_penalized"], p99_ms=1000*m["p99"],
                                  reward=m["reward"], total_cost=m["total"], censored=m["censored"],
                                  dropped=m["dropped"], terminal=m["terminal"], severe=m["severe"],
                                  request_sha256=flows["request_identity_sha256"]))
            data.extend(group)
            aggregates.append(dict(case=case, gs=gs, seeds=len(group),
                                   **{k: mean(row[k] for row in group) for k in ("penalized_ms", "p99_ms", "reward", "total_cost")},
                                   **{k: sum(row[k] for row in group) for k in ("censored", "dropped", "terminal", "severe")}))
    return dict(updated=clock(), completed_points=sorted(points), per_seed=data, paired_seed_means=aggregates)


def main():
    if subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip() != SOURCE:
        raise RuntimeError("Evaluation requires the registered training source")
    ROOT.mkdir(parents=True, exist_ok=True)
    snapshots = registered_snapshots()
    points = set.intersection(*(set(v) for v in snapshots.values()))
    if not points or 0 not in points or max(points) == 0:
        raise ValueError("Expected a common initialization and trained checkpoint")
    first = {0, max(points)}
    batches = [sorted(first)] + [[point] for point in sorted(points - first, reverse=True)]
    with (ROOT / "registration.json").open("x", encoding="utf-8") as file:
        json.dump(dict(source=SOURCE, started=clock(), demand=HOLDOUTS, windows=16,
                       seed_order=list(SEEDS), batches=batches, snapshots=snapshots, training_unchanged=True),
                  file, indent=2)
    env = dict(os.environ, OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1")
    completed = set()
    for number, batch in enumerate(batches, 1):
        write(ROOT / "status.json", dict(phase="evaluating", batch=batch, completed=sorted(completed), updated=clock()))
        args = ["--study", str(TRAIN), "--output", str(ROOT/"results"), "--points", *map(str, batch), "--jobs", "2"]
        try:
            with (ROOT / f"batch_{number:02}.log").open("x", encoding="utf-8") as log:
                subprocess.run([sys.executable, "-u", "-m", "research.COLD_START.endpoint_eval", *args],
                               stdout=log, stderr=subprocess.STDOUT, env=env, check=True)
            completed.update(batch)
            write(ROOT / "summary.json", audit(snapshots, completed))
        except Exception as exc:
            write(ROOT / "status.json", dict(phase="failed", batch=batch, completed=sorted(completed), updated=clock(), error=str(exc)))
            raise
    write(ROOT / "status.json", dict(phase="complete", completed=sorted(completed), updated=clock()))


if __name__ == "__main__":
    main()
