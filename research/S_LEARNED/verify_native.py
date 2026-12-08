"""Verify restored native scheduling in physical T branches and frozen dispatch overrides."""
import argparse
from dataclasses import replace
from pathlib import Path

import torch

from edge_joint import matched_service as native
from edge_joint.joint_branches import pair_from_case
from research.DST_ARCHITECTURE_AUDIT.scheduler_control import run_episode
from research.DST_ZERO_FRONTIER.train import Experiment
from research.S_LATENCY.replay import attach_location_head, run_case
from research.S_LEARNED.joint import OutcomeScheduler
from research.S_LEARNED.ranker import build_policy, policy_context
from scripts import exp088_run as timing
from scripts.exp115_train import make_case
from scripts.joint_compare_frozen import file_hash, load_policy, save
from scripts.prepare_joint_inputs import prepare
from scripts.train_paired_joint import configure


@torch.no_grad()
def verify_branches(learner, case, candidate, seed):
    before = learner.hashes()
    actions = learner.s.actions
    pair = pair_from_case(learner, case, candidate, seed=seed, hold=2)
    if learner.s.actions != actions or learner.hashes() != before:
        raise AssertionError("A timing fork changed the factual learner")
    model = (replace(learner.cfg, freeze_ds=True), learner.d, learner.s, learner.gate)
    decision = learner.t.act(pair["obs"].tolist(), 0.)[0]
    results = []
    try:
        for action, branch in enumerate(pair["arms"]):
            env = native.world(case, candidate)
            state = timing.context()
            opening = timing.observation(env, None, state, 1, case, model)
            sim, first, _ = timing.step(env, None, state, 1, case, model, opening, 1)
            if first["trace_sha256"] != pair["prefix_trace_sha256"]:
                raise AssertionError("Native timing prefix demand differs")
            rows, previous = [], None
            for p in (2,3):
                obs = timing.observation(env, sim, state, p, case, model)
                if p == 2:
                    # Use the very proposal whose counterfactual rewards are credited.
                    obs = {**obs, "candidate": pair["prepared"]["candidate"]}
                sim, row, cohort = timing.step(env, sim, state, p, case, model, obs,
                                               action if p == 2 else 0, finalize=p == 3)
                if previous is not None:
                    timing.settle(env, rows[-1], previous)
                previous = cohort
                rows.append(row)
            for row, expected in zip(rows, branch["rows"], strict=True):
                if any(row[key] != value for key, value in expected.items()):
                    raise AssertionError("Independent factual step disagrees with paired T branch")
            results.append(dict(command=rows[0]["action"], counts=[r["requests"] for r in rows],
                                reward=[r["reward_raw"] for r in rows],
                                decisions=[r["s_decisions"] for r in rows],
                                first_active=rows[0]["active_matrix"], matched_fields=list(branch["rows"][0])))
    finally:
        learner.s.actions = actions
    if learner.hashes() != before:
        raise AssertionError("T branch stepping changed policy weights")
    return dict(greedy_T_action=int(decision), common_prefix=pair["prefix_trace_sha256"],
                different_proposed_layout=pair["old_matrix"] != pair["proposed_matrix"], arms=results)


def audit(args):
    root = args.output.resolve()
    root.mkdir(parents=True, exist_ok=False)
    prepare()
    configure(root)
    candidate = native.read("runs/results/EXP112/protocol.json")["candidate"]
    source = native.Learners(args.seed)
    source.restore(torch.load(args.warmup / "resume.pt", map_location="cpu", weights_only=False))
    if not isinstance(source.s, OutcomeScheduler) or source.steps != 32 or not source.s.updates:
        raise ValueError("Pass a completed 32-window outcome-scheduler warmup")
    exp = Experiment("location", root/"snapshots", root, {32})
    exp.position.attach(source)
    exp.fit(source, candidate, 32)
    exp.snapshot(source, 32)
    path = root/"snapshots"/"32.pt"
    spec = dict(kind="checkpoint", path=str(path), sha256=file_hash(path))
    learner, identity = load_policy(spec)
    head_sha = attach_location_head(learner, path, identity, spec["sha256"])
    if source.hashes() != learner.hashes() or not isinstance(learner.s, OutcomeScheduler):
        raise AssertionError("Lost architecture or learned weights in official frozen snapshot")
    case = make_case(args.seed, "test", 0, 168)
    run_episode(root/"source", source, case, candidate, 3)
    metrics = run_case(root/"restored", seed=args.seed, periods=3, policy="native", checkpoint=path)
    standalone = build_policy(args.seed, args.warmup / "ranker.pt")
    run_case(root/"external", seed=args.seed, periods=3, policy="external", checkpoint=path,
             reference=root/"restored", dispatch_context=lambda agent:policy_context(agent, standalone))
    for name in ("source", "external"):
        for key in ("periods.jsonl","metrics.json","flows.json"):
            if (root/name/key).read_bytes() != (root/"restored"/key).read_bytes():
                raise AssertionError(f"Different {key} after snapshot/override in {name}")
    branches = verify_branches(learner, make_case(args.seed, "T", 0, 168), candidate, args.seed)
    record = dict(seed=args.seed, checkpoint_gs=32, scheduler_updates=source.s.updates,
                  source_resume_sha256=file_hash(args.warmup/"resume.pt"), snapshot_sha256=spec["sha256"],
                  location_sha256=head_sha, location_updates=exp.position.fits, hashes=identity["hashes"],
                  periods=3, requests=metrics["requests"], source_native_external_equal=True,
                  mean_ms=metrics["task_penalized"]*1000, branches=branches)
    save(root/"verified.json",record)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--warmup", type=Path, required=True, help="Output of short_joint")
    cli.add_argument("--seed", type=int, required=True)
    cli.add_argument("--output", type=Path, required=True)
    audit(cli.parse_args())
