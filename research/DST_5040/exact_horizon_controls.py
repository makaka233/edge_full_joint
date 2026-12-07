"""Reconstruct a pre-update historical opening and extend both original physical branches."""
import argparse
from dataclasses import replace
import json
from pathlib import Path

import numpy as np
import torch

from edge_joint import matched_service as native
from edge_joint.adaptive_training import ExternalCollection
from edge_joint.joint_branches import measure_pair
from edge_joint.paired_runner import DEMAND_SEED
from scripts import exp088_run as timing
from scripts.exp115_train import make_case
from scripts.joint_compare_frozen import file_hash, load_policy
from scripts.prepare_joint_inputs import prepare
from scripts.train_paired_joint import configure


def reconstruct_prefix(learners, case, env, events, opening):
    """Replay logged actions with the original exploratory dispatch clocks, without updates."""
    context = timing.context()
    frozen = (replace(learners.cfg, freeze_ds=True), learners.d, learners.s, learners.gate)
    collecting = (replace(learners.cfg, freeze_ds=False), *frozen[1:])
    sim = None
    prior_row = prior_requests = None
    observations = 0
    for period in range(1, opening):
        logged = events[period - 1]
        prepared = timing.observation(env, sim, context, period, case, frozen)
        clock = ExternalCollection(learners.steps + period, 168, context["previous"], observations)
        if logged["action"] not in {"BOOTSTRAP", "KEEP", "REDEPLOY"}:
            raise ValueError(f"Unknown original action at {period}")
        sim, row, cohort = timing.step(env, sim, context, period, case, collecting, prepared,
                                      int(logged["action"] != "KEEP"), external_collection=clock)
        observations += len(sim.transitions)
        sim.transitions.clear()
        if len(cohort) != logged["requests"]:
            raise ValueError(f"Prefix incoming request count differs at period {period}")
        for key in ("active_matrix", "candidate_matrix", "trace_sha256", "action"):
            if row[key] != logged[key]:
                raise ValueError(f"Prefix differs at period {period} in {key}")
        if prior_row is not None:
            timing.settle(env, prior_row, prior_requests)
            if prior_row["reward_raw"] != events[period - 2]["reward_raw"]:
                raise ValueError(f"Prefix physical reward differs at period {period - 1}")
        prior_row, prior_requests = row, cohort
    return sim, context


def serialize_pair(pair):
    return dict(old_matrix=pair["old_matrix"], proposed_matrix=pair["proposed_matrix"],
                arms=pair["arms"], **{k: pair[k].tolist() for k in
                ("first_cost", "first_released_p", "first_released_n")})


def run(checkpoint, worker, output, holds):
    prepare()
    output.mkdir(parents=True, exist_ok=False)
    configure(output)
    spec = dict(kind="checkpoint", path=str(checkpoint), sha256=file_hash(checkpoint))
    learners, identity = load_policy(spec)
    cycle, remainder = divmod(identity["training_gs"] - 32, 336)
    if remainder or cycle < 2:
        raise ValueError("A complete joint boundary checkpoint at or after 704 GS is required")
    events = [json.loads(line) for line in (worker / f"timing.{cycle}.jsonl").read_text().splitlines()]
    with (worker / f"pairs.{cycle}.jsonl").open() as stream:
        logged = json.loads(next(stream))
    opening = logged["period"]
    if not 2 <= opening <= 8 or str(learners.seed) != worker.name:
        raise ValueError("The checkpoint must precede the opening in the original first update block")
    case = make_case(DEMAND_SEED, "T", cycle, 168)
    env = native.world(case, native.read("runs/results/EXP112/protocol.json")["candidate"])
    hashes = learners.hashes()
    sim, context = reconstruct_prefix(learners, case, env, events, opening)
    results = {}
    for hold in sorted(set([2, *holds])):
        rng = np.random.default_rng(native.key(learners.seed, "paired", cycle, opening))
        pair = measure_pair(learners, env, sim, context, opening, case, rng, hold=hold)
        record = serialize_pair(pair)
        if hold == 2:
            # Includes both raw rewards, physical actions, arrival hashes, costs, queue endpoints,
            # initial released cohorts and every recorded statistic in the archived two-window arms.
            for key, value in record.items():
                if value != logged[key]:
                    raise ValueError(f"Original two-window branch differs in {key}")
        elif any(record[k] != results[2][k] for k in ("old_matrix", "proposed_matrix")):
            raise ValueError("Longer hold used a different proposal or opening layout")
        for arm in record["arms"]:
            expected = [x["trace_sha256"] for x in events[opening - 1:opening - 1 + hold]]
            if [x["trace_sha256"] for x in arm["rows"]] != expected:
                raise ValueError("Physical demand differs from the original factual demand")
        results[hold] = record
    if hashes != learners.hashes():
        raise RuntimeError("Frozen model weights changed")
    data = dict(seed=learners.seed, checkpoint_gs=identity["training_gs"], checkpoint_sha256=spec["sha256"],
                model_hashes=hashes, cycle=cycle, opening=opening, case=case["id"],
                original_redeploy_probability=logged["probability"], original_two_window_exact=True,
                results=results)
    (output / "exact.json").write_text(json.dumps(data, allow_nan=False) + "\n")
    print(data["seed"], cycle, {h: (r["arms"][1]["reward_sum"] - r["arms"][0]["reward_sum"])/h
                                for h, r in results.items()}, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--worker", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--holds", type=int, nargs="+", default=[2, 8, 16])
    args = parser.parse_args()
    with torch.no_grad():
        run(args.checkpoint, args.worker, args.output, args.holds)
