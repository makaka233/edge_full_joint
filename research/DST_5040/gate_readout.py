"""Measure the paused timing policy's greedy decision for archived candidate matrices."""
import argparse
from copy import deepcopy
from dataclasses import replace
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch

from edge_joint import matched_service as native
from edge_joint.adaptive_storage import random_state, restore_random
from edge_joint.adaptive_training import matrix_hex
from edge_joint.paired_runner import DEMAND_SEED
from research.DST_5040.horizon_controls import archived_candidates, opening, physical_fingerprint, read_jsonl
from scripts import exp088_run as timing
from scripts.exp027_cases import fork
from scripts.exp115_train import make_case
from scripts.joint_compare_frozen import file_hash, load_policy
from scripts.prepare_joint_inputs import prepare
from scripts.train_paired_joint import configure


def score(learner, case, model, env, sim, ctx, period, pair):
    """Use the same T feature builder and Q network as frozen deployment decisions."""
    if matrix_hex(sim.deployment) != pair["old_matrix"]:
        raise ValueError("Observed opening does not have the archived old layout")
    state_id = physical_fingerprint(env, sim, ctx)
    env_copy, sim_copy = fork(env, sim)
    matrix = opening(env_copy, sim_copy, period, pair["proposed_matrix"])["candidate"]
    with patch.object(timing, "decode_placement", return_value=SimpleNamespace(matrix=matrix)):
        observed = timing.observation(env_copy, sim_copy, deepcopy(ctx), period, case, model)
    action, q, explored = learner.t.act([*observed["x"], (169 - period) / 167], 0.)
    if explored or matrix_hex(observed["candidate"]) != pair["proposed_matrix"]:
        raise RuntimeError("The timing readout changed the specified candidate or explored")
    return dict(period=period, opening_state=state_id, old_matrix=pair["old_matrix"],
                proposed_matrix=pair["proposed_matrix"], greedy_redeploy=bool(action),
                q_keep=q[0], q_redeploy=q[1])


def replay(learner, worker, cycle):
    facts = read_jsonl(worker / f"timing.{cycle}.jsonl")
    selected = archived_candidates(read_jsonl(worker / f"pairs.{cycle}.jsonl"), learner.seed, cycle)
    case = make_case(DEMAND_SEED, "T", cycle, 168)
    case.setdefault("index", 0)
    env = native._world(case, native.read("runs/results/EXP112/protocol.json")["candidate"])
    model = replace(learner.cfg, freeze_ds=True), learner.d, learner.s, learner.gate
    sim, ctx = None, timing.context()
    last = max(selected, default=0)
    for period in range(1, last + 1):
        if period in selected:
            yield dict(seed=learner.seed, cycle=cycle, **score(learner, case, model, env, sim, ctx,
                                                                period, selected[period]))
        if period == last:
            break
        row = facts[period - 1]
        prepared = opening(env, sim, period, row["candidate_matrix"])
        action = int(row["action"] in ("BOOTSTRAP", "REDEPLOY"))
        sim, observed, cohort = timing.step(env, sim, ctx, period, case, model, prepared, action)
        if (observed["active_matrix"], observed["trace_sha256"], len(cohort)) != (
                row["active_matrix"], row["trace_sha256"], row["requests"]):
            raise RuntimeError("Factual deployment or external demand diverged")


def run(args):
    prepare()
    args.output.mkdir(parents=True, exist_ok=False)
    configure(args.output)
    spec = dict(kind="checkpoint", path=str(args.checkpoint), sha256=file_hash(args.checkpoint))
    learner, identity = load_policy(spec)
    if identity["training_gs"] != 1712 or str(learner.seed) != args.worker.name:
        raise ValueError("Expected this worker's 1712-GS checkpoint")
    rng, actions = random_state(), learner.s.actions
    before = native.digest(learner.state())
    with (args.output / "scores.jsonl").open("x") as stream, torch.no_grad():
        for cycle in args.cycles:
            for row in replay(learner, args.worker, cycle):
                print(json.dumps(row, allow_nan=False), file=stream, flush=True)
    learner.s.actions = actions
    restore_random(rng)
    if native.digest(learner.state()) != before or file_hash(args.checkpoint) != spec["sha256"]:
        raise RuntimeError("The frozen learner or checkpoint changed during the readout")
    (args.output / "complete.json").write_text(json.dumps(dict(checkpoint=spec, seed=learner.seed,
                cycles=args.cycles, unchanged_state=before)) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--worker", type=Path, required=True)
    parser.add_argument("--cycles", type=int, nargs="+", default=[2, 3, 4, 5])
    parser.add_argument("--output", type=Path, required=True)
    run(parser.parse_args())
