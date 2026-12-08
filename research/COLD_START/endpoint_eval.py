"""Evaluate frozen, autonomous D/S/T on the two historical benchmark demands."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from types import SimpleNamespace

from research.D_LEARNED.evaluate import evaluate, HOLDOUTS
from scripts.prepare_joint_inputs import prepare


def run(job):
    checkpoint, output, demand, index = job
    evaluate(SimpleNamespace(checkpoint=checkpoint, d_checkpoint=None, timing="joint",
                             seed=demand, index=index, periods=16, output=output))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seeds", nargs="+", type=int, default=list(range(20261113, 20261118)))
    parser.add_argument("--points", nargs="+", type=int, default=[0, 176])
    parser.add_argument("--jobs", type=int, default=2)
    args = parser.parse_args()
    if args.jobs < 1 or len(set(args.points)) != len(args.points) or len(set(args.seeds)) != len(args.seeds):
        parser.error("Use positive parallelism and distinct seeds and checkpoints")
    prepare()
    jobs = []
    for seed in args.seeds:
        for gs in args.points:
            ckpt = (args.study / "snapshots" / str(seed) / f"{gs}.pt").resolve(strict=True)
            for demand, index in HOLDOUTS:
                dest = args.output / str(seed) / f"{demand}.test.{index}" / f"joint{gs}"
                jobs.append((ckpt, dest, demand, index))
    with ProcessPoolExecutor(max_workers=args.jobs) as pool:
        list(pool.map(run, jobs))
