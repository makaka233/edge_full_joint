"""Run one complete autonomous placement/timing ablation from a frozen checkpoint."""
import argparse
from contextlib import nullcontext
import gzip
import hashlib
import json
from pathlib import Path
import struct

import numpy as np
import torch

from edge_joint import matched_service as native
from edge_joint.joint_report import physical_evaluation
from scripts import exp115_parallel, exp115_train
from scripts.joint_compare_frozen import dumps, file_hash, load_policy, request_records, save
from scripts.prepare_joint_inputs import prepare


CASES = {"A": (20261113, 0), "test2": (20261117, 2), "B": (20261207, 3),
         "Z": (20261214, 8), "W": (20261216, 9), "C": (20261221, 11),
         "H1": (20270108, 16), "H2": (20270119, 21)}
PERIOD_FIELDS = (
    "period", "action", "reward_raw", "e2e_penalized", "e2e_completed", "p99",
    "requests", "completed", "censored", "drops", "backlog_in", "backlog_out",
    "holding_cost", "switch_cost", "active_replicas", "candidate_matrix", "active_matrix",
    "old_matrix", "added_replicas", "removed_replicas", "changed_bits",
)


def evaluate(args):
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    prepare()
    root = args.output
    seed, index = CASES[args.case]
    case = exp115_train.make_case(seed, "test", index, h=168)
    candidate = native.read("runs/results/EXP112/protocol.json")["candidate"]
    spec = dict(kind="checkpoint", path=str(args.checkpoint.resolve(strict=True)),
                sha256=file_hash(args.checkpoint))
    arm = ("D" if args.deployment else "") + ("T" if args.timing else "") or "baseline"
    root.mkdir(parents=True, exist_ok=False)
    native.ROOT = root / "private"
    native.install("multi")
    exp115_parallel.plan_guard = lambda seed: nullcontext()
    learner, source = load_policy(spec)
    if source["training_gs"] != args.expected_gs or source["seed"] != args.expected_seed:
        raise ValueError(f"Incorrect starting model {source['seed']} at {source['training_gs']} GS")
    applied = {}
    if args.timing:
        from research.DST_5040.timing_calibration import apply
        apply(learner, args.timing)
        applied["T"] = file_hash(args.timing)
    if args.deployment:
        from research.DST_5040.deployment_improvement import apply
        apply(learner, args.deployment)
        applied["D"] = file_hash(args.deployment)
    hashes = learner.hashes()
    for key in ("S_online", "S_target", "baseline"):
        if hashes[key] != source["hashes"][key]:
            raise ValueError(f"Unexpected change to shared component {key}")
    save(root / "registration.json", dict(seed=learner.seed, arm=arm, case=case, case_name=args.case,
         checkpoint=spec, training_gs=source["training_gs"], original_hashes=source["hashes"],
         active_hashes=hashes, updates=learner.counts(), artifact_sha256=applied, policy="joint",
         periods=168, training=False))
    with (root / "periods.jsonl").open("x", encoding="utf-8") as period_stream:
        def record(row):
            period_stream.write(dumps({key: row[key] for key in PERIOD_FIELDS}) + "\n")
            period_stream.flush()

        result = physical_evaluation(learner, case, candidate, policy="joint", include_ledger=True,
                                     on_settled=record)
    if not result["complete_episode"] or len(result["rows"]) != 168 or result["train"]:
        raise RuntimeError("Incomplete autonomous frozen evaluation")
    if result["rows"][0]["action"] != "BOOTSTRAP":
        raise RuntimeError("First placement was not selected from the evaluated model")
    if args.flow_reference:
        prior = json.loads(args.flow_reference.read_bytes())
        if prior["external_step_hashes"] != result["external_step_hashes"]:
            raise RuntimeError("Period-by-period arrivals differ from the archived reference")

    request_hash = hashlib.sha256()
    request_key = struct.Struct("<QQIIdI")
    delays = []
    with gzip.open(root / "requests.jsonl.gz", "xt", compresslevel=2, encoding="utf-8") as out:
        for item in request_records(result):
            request_hash.update(request_key.pack(item["id"], item["user"], item["access"],
                                                  item["service"], item["arrival"], item["period"]))
            delays.append(item["penalized_e2e_seconds"])
            out.write(dumps(item) + "\n")
    metrics = result["metrics"]
    if len(delays) != metrics["requests"] or not np.allclose(
            [np.mean(delays), np.quantile(delays, .99)], [metrics["task_penalized"], metrics["p99"]],
            rtol=0, atol=1e-12):
        raise RuntimeError("Request accounting disagrees with physical E2E/P99")
    save(root / "flows.json", dict(request_identity_sha256=request_hash.hexdigest(),
                                    external_step_hashes=result["external_step_hashes"]))
    save(root / "metrics.json", metrics)
    print(dumps(dict(case=args.case, seed=learner.seed, arm=arm, raw_reward=metrics["reward"],
                     mean_ms=1000*metrics["task_penalized"], p99_ms=1000*metrics["p99"],
                     severe=metrics["severe"], censored=metrics["censored"],
                     dropped=metrics["dropped"], terminal=metrics["terminal"])), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", choices=CASES, required=True)
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--expected-seed", required=True, type=int)
    parser.add_argument("--expected-gs", type=int, default=1712)
    parser.add_argument("--deployment", type=Path, help="D update constructed for this model")
    parser.add_argument("--timing", type=Path, help="T calibration constructed for this model")
    parser.add_argument("--flow-reference", type=Path, help="Archived trajectory with external_step_hashes")
    parser.add_argument("--output", required=True, type=Path)
    evaluate(parser.parse_args())
