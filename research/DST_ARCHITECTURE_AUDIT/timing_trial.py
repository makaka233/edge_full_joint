"""Run a frozen native T-only evaluation without retaining the training-only S replay."""
import argparse
import gc
from pathlib import Path
from unittest.mock import patch

from research.DST_5040 import evaluate_policy_ablation as native_eval


def evaluate(args):
    original_loader = native_eval.load_policy

    def load_for_inference(spec):
        learner, source = original_loader(spec)
        # Frozen physical_evaluation never samples or inserts training transitions.
        # Its immutable-state audit can otherwise make two more copies of this 25k-row buffer.
        before = learner.hashes()
        learner.sreplay.data.clear()
        learner.sreplay.position = 0
        learner.sreplay.rebuild_successors()
        gc.collect()
        if learner.hashes() != before:
            raise RuntimeError("Dropping the training replay changed the frozen weights")
        return learner, source

    with patch.object(native_eval, "load_policy", load_for_inference):
        native_eval.evaluate(args)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", choices=native_eval.CASES, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--expected-seed", type=int, required=True)
    parser.add_argument("--expected-gs", type=int, required=True)
    parser.add_argument("--timing", type=Path, required=True)
    parser.add_argument("--flow-reference", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.set_defaults(deployment=None)
    evaluate(parser.parse_args())
