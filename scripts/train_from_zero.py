"""Reproduce the registered D/S/T schedule from a fresh random start."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys

from scripts.prepare_joint_inputs import PROJECT, prepare


def train(seed, root, windows=704):
    endpoints = {1712: (109, 6976, 1552), 5040: (317, 20288, 4860)}
    if windows != 704 and windows not in endpoints:
        raise ValueError("Supported training lengths are 704, 1712 and 5040 GS")
    prepare()
    output = root.resolve() / str(seed)
    # Reserve both stages together so concurrent launches and old warmups cannot mix.
    output.mkdir(parents=True, exist_ok=False)
    parent = None
    env = dict(os.environ, OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1")
    stages = [(368, (25, 1600, 216)), (704, (46, 2944, 550))]
    if windows in endpoints:
        stages.append((windows, endpoints[windows]))
    for window, expected in stages:
        stage = output / f"gs{window}"
        worker = stage / "workers" / "paired" / str(seed)
        args = [sys.executable, "-m", "scripts.train_paired_joint", "--arm", "paired",
                "--seed", str(seed), "--staged-timing", "--timing-system-credit", "risk",
                "--root", str(stage)]
        if window in endpoints:
            args.extend(["--until-gs", str(window)])
        if parent is not None:
            args.extend(["--continue-from", str(parent), "--timing-bounded-queue"])
        print(f"Starting training to {window} windows for seed {seed}. Output: {stage}", flush=True)
        subprocess.run(args, cwd=PROJECT, env=env, check=True)

        receipt = json.loads((worker / "finished.json").read_text(encoding="utf-8"))
        if receipt["stopped"] or receipt["checkpoint_gs"] != window:
            raise RuntimeError(f"Training ended at {receipt['checkpoint_gs']} windows. See {worker}.")
        actual = tuple(receipt["counts"][module] for module in ("D", "S", "T"))
        if actual != expected:
            raise RuntimeError(f"Unexpected D/S/T update counts at {window} windows: {actual}")
        parent = (worker / "last.pt").resolve(strict=True)
        print(f"Completed {window} windows. D/S/T updates: {actual}. Checkpoint: {parent}", flush=True)
    return parent


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, required=True, help="Policy initialization seed")
    parser.add_argument("--root", type=Path, default=PROJECT / "runs/results/reproduction",
                        help="Each seed creates a new directory under this output root")
    parser.add_argument("--windows", type=int, choices=(704, 1712, 5040), default=704,
                        help="Total factual training windows per model seed")
    args = parser.parse_args()
    train(args.seed, args.root, args.windows)


if __name__ == "__main__":
    main()
