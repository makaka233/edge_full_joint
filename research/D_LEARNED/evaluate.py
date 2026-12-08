"""Evaluate frozen D/S/T and matched deployment swaps on continuous physical demand."""
import argparse
from contextlib import nullcontext
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

import torch

from edge_joint import matched_service as native
from research.DST_ARCHITECTURE_AUDIT.placement_control import release_training_replay
from research.DST_ARCHITECTURE_AUDIT.scheduler_control import period_rows, read, run_episode
from research.S_LATENCY.replay import attach_location_head
from scripts import exp115_parallel, exp115_train
from scripts.joint_compare_frozen import file_hash, load_policy, save
from scripts.prepare_joint_inputs import prepare


HOLDOUTS = ((20270923, 101), (20270924, 102))
PRIMARY_PERIODS = 16
PRIMARY_GS = 176


def restored(checkpoint):
    path = checkpoint.resolve(strict=True)
    spec = dict(kind="checkpoint", path=str(path), sha256=file_hash(path))
    learner, identity = load_policy(spec)
    release_training_replay(learner, identity)
    if hasattr(learner.s, "specification"):
        identity = dict(identity, scheduler_specification=learner.s.specification())
    head_sha = attach_location_head(learner, path, identity, spec["sha256"])
    return learner, dict(**identity, file=spec, head_sha256=head_sha, d_actor=learner.cfg.d_actor)


def evaluate(args):
    prepare()
    torch.set_num_threads(1)
    root = args.output.resolve()
    native.ROOT = root / "private"
    native.install("multi")
    learner, base = restored(args.checkpoint)
    donor = base
    if args.d_checkpoint:
        other, donor = restored(args.d_checkpoint)
        if donor["seed"] != base["seed"]:
            raise ValueError("Deployments must use the same initialization seed for this comparison")
        learner.d = other.d
        learner.cfg = replace(learner.cfg, d_actor=other.cfg.d_actor, location_transform=other.cfg.location_transform)
        del other
    active = learner.hashes()
    non_deployment = {key for key in base["hashes"] if key != "D"}
    if active["D"] != donor["hashes"]["D"] or any(active[key] != base["hashes"][key] for key in non_deployment):
        raise ValueError("Deployment swap altered a protected policy")
    case = exp115_train.make_case(args.seed, "test", args.index, h=168)
    candidate = native.read("runs/results/EXP112/protocol.json")["candidate"]
    # Force only the clock and allow every D proposal to reach the physical system.
    cmds = patch.object(learner.t, "act", return_value=(1,)) if args.timing == "2h" else nullcontext()
    with patch.object(exp115_parallel, "plan_guard", lambda _: nullcontext()), cmds:
        run_episode(root, learner, case, candidate, args.periods)
    rows = period_rows(root)
    if args.timing == "2h":
        commands = [r["action"] for r in rows]
        if commands != ["BOOTSTRAP"] + ["REDEPLOY"] * (len(commands) - 1):
            raise ValueError("Fixed clock did not execute every deployment proposal")
    if learner.hashes() != active:
        raise ValueError("Frozen evaluation changed a model")
    metrics = read(root/"metrics.json")
    save(root/"registration.json", dict(timing=args.timing, case=case, periods=args.periods,
         base=base, deployment=donor, hashes=active, request_sha256=read(root/"flows.json")["request_identity_sha256"]))
    print(base["seed"], base["training_gs"], donor["training_gs"], args.seed, args.timing,
          metrics["requests"], 1000*metrics["task_penalized"], metrics["reward"], flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--checkpoint", type=Path, required=True, help="S/T and default D")
    cli.add_argument("--d-checkpoint", type=Path, help="Use only this model's D and its verified position head")
    cli.add_argument("--timing", choices=("joint", "2h"), default="joint")
    cli.add_argument("--seed", type=int, required=True, help="External demand, independent of network seed")
    cli.add_argument("--index", type=int, required=True)
    cli.add_argument("--periods", type=int, default=PRIMARY_PERIODS)
    cli.add_argument("--output", type=Path, required=True)
    evaluate(cli.parse_args())
