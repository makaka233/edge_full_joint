"""Compare frozen deployment decisions on separate training inputs. No fitting or traffic evaluation."""
import argparse
from contextlib import nullcontext
from dataclasses import replace
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
import torch

from edge_joint import matched_service as native
from edge_joint.adaptive_physics import footprint, switch_cost
from edge_joint.adaptive_training import decode_placement, matrix_hex
from research.DST_ARCHITECTURE_AUDIT.score_projection import placement_quotas
from scripts import exp115_parallel, exp115_train
from scripts.prepare_joint_inputs import prepare
from .evaluate import restored
from .policy import decode_scores


TRAIN_SEED = 20271003
TRAIN_INDICES = (31001, 31002, 31003)


def contrast(a, b, capacity):
    """Decompose updated bits into net replica count, across-price and within-price changes."""
    changed = int((a != b).sum())
    count_delta = b.sum(1, dtype=int) - a.sum(1, dtype=int)
    class_delta = placement_quotas(b, capacity) - placement_quotas(a, capacity)
    count_abs = int(np.abs(count_delta).sum())
    class_abs = int(np.abs(class_delta).sum())
    return dict(changed_bits=changed, start_replicas=int(a.sum()), end_replicas=int(b.sum()),
                stages_with_new_counts=int(np.count_nonzero(count_delta)),
                stages_with_new_class_counts=int(class_delta.any(1).sum()), stage_count_delta=count_delta.tolist(),
                stage_by_price_class_delta=class_delta.tolist(),
                hosts_with_different_cells=int((a != b).any(0).sum()),
                net_count_edits=count_abs, cross_price_swaps=(class_abs-count_abs)//2,
                within_price_swaps=(changed-class_abs)//2)


@torch.no_grad()
def decisions(policy, env, key, *, native_positions=False):
    config = replace(policy.cfg, location_transform=None) if native_positions else policy.cfg
    return decode_placement(config, env, policy.d(env).numpy(), key).matrix


def audit_case(case, candidate, initial, final, legacy):
    env = native.world(case, candidate)
    key = case["decoder"]
    empty_start = decisions(final, env, key)
    env.old = decisions(initial, env, key)
    initial_matrix = decisions(initial, env, key)
    final_matrix = decisions(final, env, key)
    def compare(a,b):
        return contrast(a, b, env.capacity)
    old = env.old.copy()
    def resources(matrix):
        ram, ssd = (matrix.T @ env.spec).sum(axis=0)
        return dict(replicas=int(matrix.sum()), ram_gib=float(ram), ssd_gib=float(ssd),
                    holding_cost=env.cost["holding_weight"]*footprint(env,matrix),
                    switching_from_common_prior=switch_cost(env,old,matrix))
    result = dict(case=case["id"], split=case["split"], prior=matrix_hex(old),
                  plan_period=env.w.plan_period, resources=dict(initial=resources(initial_matrix), final=resources(final_matrix)),
                  initial=matrix_hex(initial_matrix), final=matrix_hex(final_matrix),
                  initial_to_final=compare(initial_matrix, final_matrix),
                  empty_to_prior_final_policy=compare(empty_start, final_matrix))
    if legacy is not None:
        legacy_matrix = decisions(legacy, env, key)
        raw = decisions(legacy, env, key, native_positions=True)
        result["resources"]["legacy"] = resources(legacy_matrix)
        result.update(legacy=matrix_hex(legacy_matrix), legacy_to_final=compare(legacy_matrix, final_matrix),
                      legacy_raw_to_own_head=compare(raw, legacy_matrix))
        if result["legacy_raw_to_own_head"]["stages_with_new_class_counts"]:
            raise AssertionError("Legacy position head changed its registered replica quotas")
    for matrix in (initial_matrix, final_matrix):
        if not np.array_equal(decode_scores(env, np.where(matrix, 1., -1.)).matrix, matrix):
            raise AssertionError("Direct scores failed to reproduce the chosen legal layout")
    env.w.advance()
    if not np.array_equal(env.old, old):
        raise AssertionError("The previous deployment changed in the demand sensitivity check")
    after = decisions(final, env, key)
    result.update(next_plan_period=env.w.plan_period, next_period_same_prior=compare(final_matrix,after),
                  signed_target_roundtrip=True)
    return result


def load(run, seed, gs):
    model, identity = restored(run / "snapshots" / str(seed) / f"{gs}.pt")
    if (identity["seed"], identity["training_gs"]) != (seed, gs):
        raise ValueError("The saved checkpoint identity differs from the requested seed or training budget")
    return model, identity


def audit_seed(args, seed, candidate):
    initial, first = load(args.run, seed, 0)
    final, last = load(args.run, seed, args.gs)
    if any(record["d_actor"] != "direct-matrix" for record in (first,last)):
        raise ValueError("Expected direct deployment at both endpoints")
    legacy, legacy_id = (None,None) if args.legacy_run is None else load(args.legacy_run,seed,args.gs)
    worker = args.run/"training"/"workers"/"paired"/str(seed)
    updates = []
    path = worker/"online_deployment.jsonl"
    if path.exists():
        with path.open(encoding="utf8") as f:
            for line in f:
                record = json.loads(line)
                if record["gs"] <= args.gs:
                    updates.append({k:record[k] for k in ("gs", "cases", "raw_reward_delta", "directions",
                                                         "slope_step", "finish_step", "score_change_rms",
                                                         "auxiliary_physical_windows")})
    if args.gs >= 64 and not updates:
        raise ValueError("The training run is missing the direct physical update receipts")
    cases = [audit_case(exp115_train.make_case(TRAIN_SEED, "DS", i, 8), candidate, initial, final, legacy)
             for i in TRAIN_INDICES]
    shifts = {name: float((p - dict(initial.d.named_parameters())[name]).detach().norm())
              for name, p in final.d.named_parameters()}
    return dict(seed=seed, initial_checkpoint=first["file"]["sha256"], final_checkpoint=last["file"]["sha256"],
                legacy_checkpoint=legacy_id["file"]["sha256"] if legacy_id else None,
                trainable_parameters=sum(p.numel() for p in final.d.parameters() if p.requires_grad),
                independent_cell_intercepts=final.d.cell_bias.numel(), weight_change_norms=shifts,
                direct_physical_update_receipts=updates, cases=cases)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run", type=Path, required=True, help="Direct fleet output root")
    p.add_argument("--legacy-run", type=Path, help="Matched-GS location fleet output root")
    p.add_argument("--gs", type=int, default=176)
    p.add_argument("--seeds", type=int, nargs="+", default=(20261113,20261117))
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    if args.output.exists():
        p.error("Use a new output file")
    prepare()
    torch.set_num_threads(1)
    with TemporaryDirectory() as temp, patch.object(exp115_parallel, "plan_guard", lambda _: nullcontext()):
        native.ROOT = Path(temp)
        native.install("multi")
        candidate = native.read("runs/results/EXP112/protocol.json")["candidate"]
        seeds = [audit_seed(args, seed, candidate) for seed in args.seeds]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf8") as f:
        json.dump(dict(endpoint=args.gs, training_population=TRAIN_SEED, seeds=seeds), f, indent=2, allow_nan=False)
    print(args.output)


if __name__ == "__main__":
    main()
