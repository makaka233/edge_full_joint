"""Compare the last pre-refit T head and its fixed ridge start using the same frozen D/S.

Run as a module in the project root. Example:
python -m research.DST_ARCHITECTURE_AUDIT.timing_closed_loop --inputs /path/to/studies \
  --observations /path/to/timing_observations.json.gz --output /path/to/physical --cases A
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
import gzip
import json
import os
from pathlib import Path
import subprocess
import sys

import torch

from research.DST_ARCHITECTURE_AUDIT.timing_audit import SEEDS, json_lines, verify_optimizer, write_rows
from scripts.prepare_joint_inputs import PROJECT


def prepare_heads(root, dest, observations):
    with gzip.open(observations, "rt") as f:
        rows = json.load(f)
    for seed in SEEDS:
        start = torch.load(root / "resume-s-study/start" / f"{seed}.pt", map_location="cpu",
                           weights_only=False, mmap=True)
        updates = json_lines(root / "resume-s-study/learn/workers/paired" / str(seed) / "updates.jsonl")
        records = sorted([r for r in rows if r["seed"] == seed and r["group"] == "s_learning"],
                         key=lambda r: r["period"])
        latest = verify_optimizer(start, updates, records)
        base = json.loads((root / "improvement-run/T" / str(seed) / "calibration.json").read_text())
        for name, head in (("fixed", base), ("drift", dict(base, coefficients=latest.tolist()))):
            (dest / f"{seed}_{name}.json").write_text(json.dumps(head, indent=2) + "\n")


def run_one(job):
    root, out, seed, case, arm = job
    worker = root / "resume-s-study/learn/workers/paired" / str(seed)
    reference = root / "resume-s-study/evaluation/learn" / str(seed) / case / "flows.json"
    trial = out / f"{seed}_{case}_{arm}"
    if not (trial / "metrics.json").exists():
        if trial.exists():
            # Preserve the original physical periods if a prior process ran out of memory.
            i = 1
            while (out / f"{trial.name}.incomplete.{i}").exists():
                i += 1
            trial.rename(out / f"{trial.name}.incomplete.{i}")
        cmd = [sys.executable, "-m", "research.DST_ARCHITECTURE_AUDIT.timing_trial", "--checkpoint",
               str(worker / "last.pt"), "--expected-gs", "2048", "--expected-seed", str(seed),
               "--timing", str(out / "heads" / f"{seed}_{arm}.json"), "--case", case,
               "--flow-reference", str(reference), "--output", str(trial)]
        env = dict(os.environ, OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1", OMP_NUM_THREADS="1")
        with (out / f"{trial.name}.log").open("w") as log:
            subprocess.run(cmd, cwd=PROJECT, env=env, stdout=log, stderr=subprocess.STDOUT, check=True)
    metrics = json.loads((trial / "metrics.json").read_bytes())
    registration = json.loads((trial / "registration.json").read_bytes())
    assert registration["training_gs"] == 2048 and registration["training"] is False
    for k in ("D", "S_online", "S_target", "baseline"):
        assert registration["active_hashes"][k] == registration["original_hashes"][k]
    assert json.loads((trial / "flows.json").read_bytes()) == json.loads(reference.read_bytes())
    values = {k: metrics[k] for k in ("requests", "reward", "total", "changes", "censored",
                                        "dropped", "terminal", "severe")}
    return dict(seed=seed, case=case, arm=arm, ms=metrics["task_penalized"]*1000,
                p99_ms=metrics["p99"]*1000, **values)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--observations", type=Path, required=True)
    parser.add_argument("--cases", nargs="+", choices=["A", "B", "test2"], default=["A"])
    parser.add_argument("--workers", type=int, default=2)
    args = parser.parse_args()
    root, out = args.inputs.resolve(), args.output.resolve()
    (out / "heads").mkdir(exist_ok=True, parents=True)
    prepare_heads(root, out / "heads", args.observations)
    for case in args.cases:
        jobs = [(root, out, seed, case, arm) for seed in SEEDS for arm in ("fixed", "drift")]
        with ThreadPoolExecutor(args.workers) as pool:
            rows = list(pool.map(run_one, jobs))
        write_rows(out / f"closed_loop_{case}.csv", rows)
        for r in rows:
            print(r["seed"], r["case"], r["arm"], round(r["ms"], 3), flush=True)


if __name__ == "__main__":
    main()
