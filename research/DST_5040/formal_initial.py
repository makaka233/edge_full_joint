"""Recreate the exact fresh learner recorded before this run's first physical window."""
import argparse
import json
from pathlib import Path
import tempfile

from edge_joint import matched_service as native
from edge_joint.adaptive_storage import publish
from scripts.prepare_joint_inputs import prepare
from scripts.train_paired_joint import configure


def snapshot(seed, worker, dest):
    prepare()
    if dest.exists():
        raise FileExistsError(dest)
    before = json.loads((worker / "initial.json").read_bytes())
    with tempfile.TemporaryDirectory() as tmp:
        configure(Path(tmp))
        learner = native.Learners(seed)
        counts, hashes = learner.counts(), learner.hashes()
        if any(counts.values()) or counts != before["counts"] or hashes != before["hashes"]:
            raise ValueError("Seed initialization differs from this training worker's recorded start")
        dest.parent.mkdir(parents=True, exist_ok=True)
        publish(dest, dict(kind="frozen_initial", checkpoint_gs=0, seed=seed,
                           scales=learner.t.scales, state=learner.state()))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--worker", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    snapshot(args.seed, args.worker, args.output)
