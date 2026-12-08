"""Reproduce the first 32 factual training windows of a baseline seed."""
import argparse
from pathlib import Path

from edge_joint import matched_service as native
from research.D_LEARNED.policy import install
from research.S_LEARNED.joint import enable_outcome
from scripts.prepare_joint_inputs import prepare
from scripts.train_paired_joint import configure, warmup


def run(root, seed):
    prepare()
    training = root.resolve() / "training"
    worker = training / "workers" / "paired" / str(seed)
    worker.mkdir(parents=True, exist_ok=False)
    configure(worker)
    learner = native.Learners(seed)
    enable_outcome(learner)
    install(learner)
    candidate = native.read("runs/results/EXP112/protocol.json")["candidate"]
    warmup(seed, training, worker, candidate, learner=learner, save=False)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--root", type=Path, required=True)
    cli.add_argument("--seed", type=int, required=True)
    args = cli.parse_args()
    run(args.root, args.seed)
