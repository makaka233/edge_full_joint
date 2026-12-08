"""Fit the proposed neural S for one real 8-window DS episode, with D/T frozen."""
import argparse
from dataclasses import replace
from pathlib import Path


from edge_joint import adaptive_training as training, matched_service as native
from edge_joint.adaptive_storage import publish
from research.DST_PLACEMENT_LEARNING.experiment import setup
from .neural import enable_neural
from .replay import attach_location_head
from scripts.exp115_train import make_case
from scripts.joint_compare_frozen import save


def train(args):
    if args.output.exists():
        raise FileExistsError(args.output)
    root, learner, identity, source_sha, candidate = setup(args)
    head_sha = attach_location_head(learner, args.checkpoint, identity, source_sha)
    # The demand identity is independent of the seed's test.0. The eight windows
    # are continuous. At every boundary the scheduler gets its native DDQN budget.
    case = make_case(20270429, "DS", args.expected_seed, h=8)
    save(root / "registration.json", dict(source=source_sha, head_sha256=head_sha, seed=learner.seed, case=case,
         windows=8, exploration=.05, coefficients=[1, 1, 1], original_hashes=identity["hashes"]))
    enable_neural(learner, reset_scheduler=True)
    before = learner.hashes()
    cfg = replace(learner.cfg, periods=8, freeze_ds=False)
    updates = training.PeriodUpdates(cfg, learner.s, learner.sreplay, 1)
    env = native.world(case, candidate)
    ctrl = training.RolloutControl(environment_seed=case["population"], decoder_seed=case["decoder"],
                                   sample_d=False, epsilon=.05)
    rows, _, _ = training.episode(cfg, env, learner.d, learner.s, learner.gate, case["scene"],
                                  case["split"], 1, mode="redeploy", control=ctrl, period_updates=updates,
                                  simulator_factory=native.c.r.ForkableMeasuredSimulator)
    after = learner.hashes()
    if any(after[k] != h for k, h in before.items() if k not in {"S_online", "S_target"}):
        raise AssertionError("A frozen network changed during the short scheduling experiment")
    if (learner.s.updates != 64 or before["S_online"] == after["S_online"]
            or before["S_target"] == after["S_target"] or len(rows) != 8):
        raise AssertionError("Expected eight real windows and 64 effective DDQN updates")
    records = [{k: row[k] for k in ("period", "requests", "censored", "reward_raw", "e2e_penalized",
                                      "p99", "holding_cost", "switch_cost", "s_boundary", "trace_sha256")}
               for row in rows]
    save(root / "training.json", dict(initial_hashes=before, final_hashes=after, windows=records,
         requests=sum(r["requests"] for r in records), updates=learner.s.updates, replay=len(learner.sreplay)))
    publish(root / "scheduler.pt", dict(seed=learner.seed, source_sha256=source_sha, head_sha256=head_sha, updates=learner.s.updates,
                                        s=learner.s.state_dict()))
    print(f"{learner.seed}: {learner.s.updates} updates, {len(learner.sreplay)} transitions", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--expected-seed", type=int, required=True)
    parser.add_argument("--expected-gs", type=int, required=True)
    parser.add_argument("--output", type=Path, required=True)
    train(parser.parse_args())
