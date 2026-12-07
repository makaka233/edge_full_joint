"""Compare direct matrix search with replayed deployment commands or autonomous frozen timing."""

import argparse
import json
from contextlib import ExitStack, nullcontext
from pathlib import Path
from time import perf_counter
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch

from edge_joint import matched_service as native
from edge_joint.adaptive_training import matrix_hex
from edge_joint.joint_report import physical_evaluation
from research.DST_5040.evaluate_policy_ablation import PERIOD_FIELDS
from research.DST_ARCHITECTURE_AUDIT.decoder_certificate import geometry
from research.DST_ARCHITECTURE_AUDIT.matrix_search import optimize_matrix
from research.DST_ARCHITECTURE_AUDIT.placement_control import release_training_replay
from scripts import exp088_run as physics
from scripts import exp115_parallel
from scripts.joint_compare_frozen import dumps, file_hash, load_policy, save
from scripts.prepare_joint_inputs import prepare


def read(path):
    return json.loads(path.read_bytes())


def run(args):
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    prepare()
    root = args.output.resolve()
    if (root / "complete.json").exists():
        saved = read(root / "registration.json")
        receipt = read(root / "complete.json")
        if (
            saved.get("timing", "replay") != args.timing
            or saved["checkpoint_sha256"] != file_hash(args.checkpoint)
            or saved["command_source_sha256"] != file_hash(args.baseline / "periods.jsonl")
            or receipt["physical_periods"] != 168
            or len(receipt["arrival_hashes"]) != 168
        ):
            raise ValueError("Existing output belongs to a different evaluation")
        print("Verified completed run", saved["case_name"], saved["model"]["seed"], flush=True)
        return
    root.mkdir(parents=True, exist_ok=False)
    native.ROOT = root / "private"
    native.install("multi")
    exp115_parallel.plan_guard = lambda seed: nullcontext()
    ref = args.baseline
    reg = read(ref / "registration.json")
    archived = [json.loads(line) for line in (ref / "periods.jsonl").open()]
    baseline = read(ref / "metrics.json")
    flows = read(ref / "flows.json")["external_step_hashes"]
    ckpt = args.checkpoint.resolve(strict=True)
    sha = file_hash(ckpt)
    if (
        reg["checkpoint"]["sha256"] != sha
        or reg["training"]
        or reg["policy"] != "joint"
        or reg["periods"] != 168
        or len(archived) != 168
        or archived[0]["action"] != "BOOTSTRAP"
        or any(r["action"] not in ("KEEP", "REDEPLOY") for r in archived[1:])
    ):
        raise ValueError("Incorrect archived reference or checkpoint")
    learner, ident = load_policy({"kind": "checkpoint", "path": str(ckpt), "sha256": sha})
    release_training_replay(learner, ident)
    if learner.hashes() != reg["active_hashes"] or (ident["seed"], ident["training_gs"]) != (
        reg["seed"],
        reg["training_gs"],
    ):
        raise ValueError("Reference and evaluated networks differ")
    live = args.timing == "live"
    save(
        root / "registration.json",
        {
            "model": ident,
            "checkpoint_sha256": sha,
            "case": reg["case"],
            "case_name": reg["case_name"],
            "timing": args.timing,
            "command_source_sha256": file_hash(ref / "periods.jsonl"),
            "optimizer": "steepest true one-swap gain until convergence",
            "representation": "stage-by-node boolean matrix",
            "budgets": "source proposal count per stage and per RAM/SSD capacity class",
        },
    )
    candidates = iter(range(1, 169)) if live else iter(archived)
    commands = iter(archived[1:])
    installed = {}
    localities = []
    raw_decode = physics.decode_placement

    def decode(cfg, env, latent, key):
        row = next(candidates)
        period = row if live else row["period"]
        if live:
            # The actor, decoder and later timing decision all see this branch's
            # own physical state. Only the current period counter enters here.
            layout = raw_decode(cfg, env, latent, key).matrix
        else:
            layout = (
                np.unpackbits(np.frombuffer(bytes.fromhex(row["candidate_matrix"]), np.uint8))
                .reshape(28, 32)
                .astype(bool)
            )
        if live or period == 1:
            features = geometry(env, key)
            if live:
                localities.append(features["locality"])
            if period == 1:
                save(root / "opening_decoder_geometry.json", features)
        if live or row["action"] != "KEEP":
            if not live and row["candidate_matrix"] != row["active_matrix"]:
                raise ValueError("Reference deployment action and installed placement disagree")
            started = perf_counter()
            updated, audit = optimize_matrix(env, layout)
            installed[period] = matrix_hex(updated)
            audit.update(
                period=period,
                original=matrix_hex(layout),
                deployed=installed[period],
                wall_seconds=perf_counter() - started,
            )
            with (root / "optimization.jsonl").open("a") as f:
                f.write(dumps(audit) + "\n")
            layout = updated
        return SimpleNamespace(matrix=layout)

    def report(period):
        if period % 42 == 0:
            print(period, flush=True)

    candidate = native.read("runs/results/EXP112/protocol.json")["candidate"]
    with ExitStack() as stack:
        stack.enter_context(patch.object(physics, "decode_placement", side_effect=decode))
        if not live:
            stack.enter_context(
                patch.object(
                    learner.t,
                    "act",
                    side_effect=lambda *_: (int(next(commands)["action"] == "REDEPLOY"),),
                )
            )
        trajectory = physical_evaluation(
            learner, reg["case"], candidate, policy="joint", on_period=report
        )
    rows = trajectory["rows"]
    if (
        next(candidates, None) is not None
        or not trajectory["complete_episode"]
        or trajectory["external_step_hashes"] != flows
        or len(rows) != 168
        or (not live and next(commands, None) is not None)
    ):
        raise AssertionError("Timing or external arrivals differ")
    active = None
    for a, b in zip(archived, rows, strict=True):
        if b["action"] != "KEEP":
            active = installed[b["period"]]
        if b["active_matrix"] != active or a["requests"] != b["requests"]:
            raise AssertionError("Active layout or arrivals differ from the intended experiment")
        if live:
            if b["candidate_matrix"] != installed[b["period"]]:
                raise AssertionError("Native timing did not see the refined candidate")
        elif (
            a["action"] != b["action"]
            or a["active_replicas"] != b["active_replicas"]
            or abs(a["holding_cost"] - b["holding_cost"]) > 1e-10
        ):
            raise AssertionError("Factual timing, stage counts or holding cost changed")
    if abs(rows[0]["switch_cost"] - archived[0]["switch_cost"]) > 1e-10:
        raise AssertionError("Bootstrap price changed")
    if live:
        np.savez_compressed(root / "causal_localities.npz", locality=np.asarray(localities))
    with (root / "periods.jsonl").open("w") as f:
        for row in rows:
            f.write(dumps({k: row[k] for k in PERIOD_FIELDS}) + "\n")
    save(
        root / "complete.json",
        {
            "model_seed": ident["seed"],
            "training_gs": ident["training_gs"],
            "case": reg["case_name"],
            "native": baseline,
            "direct": trajectory["metrics"],
            "physical_periods": len(rows),
            "arrival_hashes": flows,
            "timing": args.timing,
            "refined_candidates": len(installed),
            "installed_events": sum(r["action"] != "KEEP" for r in rows),
            "common_holding_every_period": all(
                abs(a["holding_cost"] - b["holding_cost"]) < 1e-10
                for a, b in zip(archived, rows, strict=True)
            ),
        },
    )
    print(reg["case_name"], ident["seed"], trajectory["metrics"]["task_penalized"], flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument(
        "--timing",
        choices=("replay", "live"),
        default="replay",
        help="Replay factual commands, or use native T and refine the live D proposal every period",
    )
    cli.add_argument(
        "--baseline",
        type=Path,
        required=True,
        help="Matched native joint 168-period archived evaluation",
    )
    cli.add_argument("--checkpoint", type=Path, required=True)
    cli.add_argument("--output", type=Path, required=True)
    run(cli.parse_args())
