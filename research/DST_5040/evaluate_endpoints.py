"""Evaluate the five actual final checkpoints on each registered demand."""

import argparse
import json
from pathlib import Path
import subprocess
import sys

from scripts.prepare_joint_inputs import PROJECT, prepare

CASES = {
    "A": (20261113, 0),
    "B": (20261207, 3),
    "Z": (20261214, 8),
    "W": (20261216, 9),
    "EXP115_test2": (20261117, 2),
}
SEEDS = range(20261113, 20261118)


def run(args):
    prepare()
    checkpoints = []
    receipts = {}
    for seed in SEEDS:
        root = args.shared_stage if args.shared_stage else args.root / str(seed) / "gs5040"
        directory = root / "workers" / "paired" / str(seed)
        receipt = json.loads((directory / "finished.json").read_text())
        if not receipt["stopped"] and receipt["checkpoint_gs"] != 5040:
            raise ValueError(f"Incomplete final checkpoint for {seed}: {receipt['checkpoint_gs']} GS")
        checkpoints.extend(["--checkpoint", str((directory / "last.pt").resolve(strict=True))])
        receipts[seed] = {"training_gs": receipt["checkpoint_gs"], "stopped": receipt["stopped"]}

    args.output.mkdir(parents=True, exist_ok=True)
    for name in args.cases:
        demand_seed, index = CASES[name]
        dest = (args.output / name).resolve()
        command = [sys.executable, "-m", "scripts.joint_compare_frozen", *checkpoints,
                   "--policy", "joint", "--demand-seed", str(demand_seed), "--case-index", str(index),
                   "--periods", "168", "--output", str(dest)]
        subprocess.run(command, cwd=PROJECT, check=True)
        (dest / "training_progress.json").write_text(json.dumps(receipts, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--root", type=Path, help="Output root of scripts.train_from_zero")
    source.add_argument("--shared-stage", type=Path, help="Stage directory with workers for all five seeds")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--cases", nargs="+", choices=CASES, default=list(CASES))
    run(parser.parse_args())
