"""Measure the fitted head's own deployment on precisely its original training openings."""
import argparse
from pathlib import Path
from statistics import mean

import numpy as np
import torch

from edge_joint.adaptive_storage import random_state, restore_random
from edge_joint.adaptive_training import matrix_hex
from research.DST_ARCHITECTURE_AUDIT.score_projection import placement_quotas, unpack_matrix
from .experiment import (
    HOLD, file_hash, opening, read, register, settle_arm, setup, training_schedule,
    verify_training_source, write_json,
)
from .model import LocationHead, location_features


def evaluate_opening(learner, candidate, head, record):
    case, period = record["case"], record["period"]
    if case["part"] != "DS" or case["split"] != "train" or record["hold"] != HOLD:
        raise ValueError("Expected a registered DS training opening and hold")
    env, _, _, _, obs, prefix = opening(learner, case, candidate, period)
    raw = obs["candidate"]
    arms = record["arms"]
    matrices = {a["name"]: unpack_matrix(a["matrix"], raw.shape) for a in arms}
    if matrices.keys() != {"native", "midpoint", "endpoint"} or not np.array_equal(raw, matrices["native"]):
        raise AssertionError("Training archive did not reproduce the native opening")
    features = location_features(env, raw)
    result = head.layout(features, raw, env.spec, env.capacity)
    with torch.no_grad():
        scores = head(features, raw).cpu().numpy()
    quota = placement_quotas(raw, env.capacity)
    for matrix in (result, *matrices.values()):
        if (not np.array_equal(placement_quotas(matrix, env.capacity), quota) or
                np.any(matrix.T @ env.spec > env.capacity + 1e-8)):
            raise AssertionError("Unequal replication or infeasible layout")
        if scores[matrix].sum() > scores[result].sum() + 1e-7:
            raise AssertionError("Emitted layout scores below a feasible measured alternative")
    factual = settle_arm(learner, case, candidate, period, result, matrix_hex(raw))
    for a in arms:
        if ([tuple(x) for x in a["prefix"]] != prefix or factual["prefix"] != prefix or
                a["trace"] != factual["trace"] or a["requests"] != factual["requests"] or
                not np.allclose(a["holding"], factual["holding"], rtol=0, atol=1e-10) or
                (period == 1 and not np.allclose(a["switching"], factual["switching"], rtol=0, atol=1e-10))):
            raise AssertionError("Physical training opening, traces, replication price or requests differ")
    teacher_moves = (matrices["midpoint"] ^ raw) | (matrices["endpoint"] ^ raw)
    changed = result ^ raw
    added, removed = result & ~raw, raw & ~result
    if int(added.sum()) != int(removed.sum()):
        raise AssertionError("Unequal additions and removals under fixed stage quotas")
    best_reward = max(a["reward"] for a in arms)
    tolerance = 1e-12
    return dict(case=case["id"], period=period, hold=HOLD,
                observed=factual, teacher_rewards={a["name"]:a["reward"] for a in arms},
                all_training_arms=[a["name"] for a in arms if abs(a["reward"]-best_reward) <= tolerance],
                signed_gap_to_best_training_arm=best_reward-factual["reward"],
                reward_delta_vs_native=factual["reward"]-arms[0]["reward"],
                physical_rank_with_ties=1+sum(a["reward"] > factual["reward"] + tolerance for a in arms),
                ties_with=[a["name"] for a in arms if abs(a["reward"]-factual["reward"]) <= tolerance],
                emitted_score=float(scores[result].sum()),
                teacher_scores={label:float(scores[matrix].sum()) for label,matrix in matrices.items()},
                bits_from_training_arms={label:int((matrix ^ result).sum()) for label,matrix in matrices.items()},
                changed_bits=int(changed.sum()), switched_replicas=int(added.sum()),
                novel_changed_bits=int((changed & ~teacher_moves).sum()),
                novel_placements=int((added & ~teacher_moves).sum()),
                novel_removals=int((removed & ~teacher_moves).sum()))


def run(args):
    root, learner, ident, checkpoint_sha, candidate = setup(args)
    training = args.training.resolve(strict=True)
    reg = read(training / "registration.json")
    sch = [dict(case=c, period=p) for c,p in training_schedule()]
    if (reg["model"] != ident or reg["checkpoint_sha256"] != checkpoint_sha or reg["schedule"] != sch or
            reg["hold"] != HOLD or reg.get("permute_within_opening", False)):
        raise ValueError("Requires the original fitted on-reward head from the matching training run")
    hashes = verify_training_source(training, root, reg)
    path = training / "head.pt"
    payload = torch.load(path, map_location="cpu", weights_only=True)
    if (payload["training_registration_sha256"] != file_hash(training / "registration.json") or
            payload["checkpoint_sha256"] != checkpoint_sha or payload["model_seed"] != ident["seed"] or
            payload["training_gs"] != ident["training_gs"]):
        raise ValueError("Incompatible head and original training data")
    head = LocationHead()
    head.load_state_dict(payload["state_dict"])
    head.eval()
    register(root / "registration.json", dict(seed=ident["seed"], checkpoint_sha256=checkpoint_sha,
             head_sha256=file_hash(path), context_sha256=hashes, hold=HOLD,
             new_rewards_used_for_training=False))
    opening_results = []
    actions, rng = learner.s.actions, random_state()
    try:
        for i in range(len(sch)):
            row = evaluate_opening(learner, candidate, head, read(training / f"context_{i:02d}.json"))
            opening_results.append(row)
    finally:
        learner.s.actions = actions
        restore_random(rng)
    if learner.hashes() != ident["hashes"] or file_hash(path) != read(training / "complete.json")["head_sha256"]:
        raise AssertionError("Mature joint checkpoint networks or stored fitted head changed")
    report = dict(seed=ident["seed"], training_gs=ident["training_gs"], head_sha256=file_hash(path),
                  checkpoint_sha256=checkpoint_sha, openings=len(opening_results), hold=HOLD,
                  real_periods=HOLD * len(sch),
                  above_native=sum(r["reward_delta_vs_native"]>1e-12 for r in opening_results),
                  above_best_measured=sum(r["signed_gap_to_best_training_arm"] < -1e-12 for r in opening_results),
                  mean_reward_delta_vs_native=mean(r["reward_delta_vs_native"] for r in opening_results),
                  mean_gap_to_best_training_arm=mean(r["signed_gap_to_best_training_arm"] for r in opening_results),
                  rank_counts=[sum(r["physical_rank_with_ties"] == rank for r in opening_results)
                               for rank in range(1,5)], records=opening_results)
    write_json(root / "complete.json", report)
    print(ident["seed"], "mean reward delta", report["mean_reward_delta_vs_native"],
          "rank counts", report["rank_counts"], flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--checkpoint", required=True, type=Path)
    cli.add_argument("--expected-seed", required=True, type=int)
    cli.add_argument("--expected-gs", required=True, type=int)
    cli.add_argument("--training", required=True, type=Path)
    cli.add_argument("--output", required=True, type=Path)
    run(cli.parse_args())
