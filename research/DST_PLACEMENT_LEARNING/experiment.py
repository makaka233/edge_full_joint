"""Fit one D location head using paired physical rewards, then compare frozen policies."""

import argparse
from contextlib import nullcontext
from dataclasses import replace
from hashlib import sha256
from itertools import combinations
import json
from pathlib import Path
import struct

import numpy as np
import torch

from edge_joint import matched_service as native
from edge_joint.adaptive_storage import random_state, restore_random
from edge_joint.adaptive_training import matrix_hex
from edge_joint.joint_report import physical_evaluation
from research.DST_5040.evaluate_policy_ablation import CASES, PERIOD_FIELDS
from research.DST_ARCHITECTURE_AUDIT.matrix_search import optimize_matrix
from research.DST_ARCHITECTURE_AUDIT.placement_control import release_training_replay
from research.DST_ARCHITECTURE_AUDIT.score_projection import placement_quotas, unpack_matrix
from scripts import exp088_run as physics, exp115_parallel, exp115_train
from scripts.joint_compare_frozen import dumps, file_hash, load_policy, request_records
from scripts.prepare_joint_inputs import prepare

EVAL_CASES = {k: CASES[k] for k in ("A", "B", "C", "H1", "H2")}
TRAIN_SEED = 20270331
TRAIN_FIRST_INDEX = 52000
HOLD = 2


def training_schedule():
    return [(exp115_train.make_case(TRAIN_SEED, "DS", TRAIN_FIRST_INDEX + i, h=8),
             1 if i < 8 else 2) for i in range(12)]


def read(path):
    return json.loads(path.read_bytes())


def write_json(path, data):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(dumps(data) + "\n", encoding="utf-8")
    tmp.replace(path)


def register(path, data):
    if path.exists() and data != read(path):
        raise ValueError(f"Output belongs to a different experiment: {path}")
    if not path.exists():
        write_json(path, data)


def write_rows(path, rows):
    tmp = path.with_suffix(".tmp")
    with tmp.open("w", encoding="utf-8") as stream:
        for row in rows:
            stream.write(dumps(row) + "\n")
    tmp.replace(path)


def full_case(name):
    seed, index = EVAL_CASES[name]
    return exp115_train.make_case(seed, "test", index, h=168)


def setup(args):
    prepare()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    root = args.output.resolve()
    root.mkdir(parents=True, exist_ok=True)
    native.ROOT = root / "private"
    native.install("multi")
    exp115_parallel.plan_guard = lambda _: nullcontext()
    sha = file_hash(args.checkpoint)
    learner, ident = load_policy(dict(kind="checkpoint", path=str(args.checkpoint.resolve()), sha256=sha))
    if (ident["seed"], ident["training_gs"]) != (args.expected_seed, args.expected_gs):
        raise ValueError("Different checkpoint seed or training stage")
    release_training_replay(learner, ident)
    candidate = native.read("runs/results/EXP112/protocol.json")["candidate"]
    return root, learner, ident, sha, candidate


def opening(learner, case, candidate, period):
    env = native.world(case, candidate)
    model = (replace(learner.cfg, freeze_ds=True), learner.d, learner.s, learner.gate)
    sim, ctx, prefix = None, physics.context(), []
    for index in range(1, period):
        prep = physics.observation(env, sim, ctx, index, case, model)
        action = 1 if index == 1 else learner.t.act([*prep["x"], (169-index)/167], 0.)[0]
        sim, row, _ = physics.step(env, sim, ctx, index, case, model, prep, action)
        prefix.append((row["trace_sha256"], row["active_matrix"]))
    obs = physics.observation(env, sim, ctx, period, case, model)
    return env, sim, ctx, model, obs, prefix


def settle_arm(learner, case, candidate, period, layout, expected_raw):
    env, sim, ctx, model, obs, prefix = opening(learner, case, candidate, period)
    if matrix_hex(obs["candidate"]) != expected_raw:
        raise AssertionError("Matched opening produced a different native proposal")
    rows = []
    previous = None
    for offset in range(HOLD):
        p = period + offset
        if offset:
            obs = physics.observation(env, sim, ctx, p, case, model)
        else:
            obs["candidate"] = layout
        sim, row, current = physics.step(env, sim, ctx, p, case, model, obs,
                                          int(offset == 0), finalize=offset == HOLD - 1)
        if previous is not None:
            physics.settle(env, rows[-1], previous)
        if row["active_matrix"] != matrix_hex(layout):
            raise AssertionError("Training arm did not install and hold its registered layout")
        previous = current
        rows.append(row)
    return dict(matrix=matrix_hex(layout), reward=float(np.mean([r["reward_raw"] for r in rows])),
                holding=[r["holding_cost"] for r in rows], switching=[r["switch_cost"] for r in rows],
                prefix=prefix, trace=[r["trace_sha256"] for r in rows],
                requests=[r["requests"] for r in rows],
                rewards_by_period=[r["reward_raw"] for r in rows],
                penalized_ms=[1000*r["e2e_penalized"] for r in rows])


def collect_context(learner, case, candidate, period):
    env, _, _, _, obs, _ = opening(learner, case, candidate, period)
    native_layout = obs["candidate"].copy()
    target, path = optimize_matrix(env, native_layout)
    midpoint = native_layout.copy()
    moves = path["moves"]
    for move in moves[:(len(moves) + 1)//2]:
        midpoint[move["stage"], [move["source"], move["dest"]]] = (False, True)
    count = placement_quotas(native_layout, env.capacity)
    arms = []
    for name, layout in (("native", native_layout), ("midpoint", midpoint), ("endpoint", target)):
        if not np.array_equal(placement_quotas(layout, env.capacity), count):
            raise ValueError("Training layouts have different stage counts or prices")
        if np.any(layout.T @ env.spec > env.capacity + 1e-8):
            raise ValueError("Training layout exceeds a host resource")
        arm = settle_arm(learner, case, candidate, period, layout, matrix_hex(native_layout))
        if arms and (any(arms[0][key] != arm[key] for key in ("prefix", "trace", "requests")) or
                     not np.allclose(arms[0]["holding"], arm["holding"], rtol=0, atol=1e-10)):
            raise AssertionError("Training physics, traffic, history or holding price mismatched")
        if arms and period == 1 and not np.allclose(arms[0]["switching"], arm["switching"], rtol=0, atol=1e-10):
            raise AssertionError("Bootstrap fees differ under common quotas")
        arms.append(dict(name=name, **arm))
    return dict(case=case, period=period, hold=HOLD, search_moves=len(moves), arms=arms)


def assigned_rewards(arms, rng):
    """Map measured reward labels to layouts within one opening only."""
    order = np.arange(len(arms)) if rng is None else rng.permutation(len(arms))
    return {arm["name"]: dict(source=arms[j]["name"], value=float(arms[j]["reward"]))
            for arm, j in zip(arms, order, strict=True)}


def measured_pairs(record):
    return [(left, right) for left, right in combinations(record["arms"], 2)
            if left["matrix"] != right["matrix"]]


def verify_training_source(source, destination, expected):
    source, destination = source.resolve(strict=True), destination.resolve()
    if source == destination or source in destination.parents or destination in source.parents:
        raise ValueError("Training-context source and control output must be disjoint directories")
    if read(source / "registration.json") != expected:
        raise ValueError("Source training checkpoint or schedule differs from the registered experiment")
    receipt = read(source / "complete.json")
    if (receipt["checkpoint_sha256"] != expected["checkpoint_sha256"] or
            receipt["training_gs"] != expected["model"]["training_gs"] or
            receipt["seed"] != expected["model"]["seed"] or
            receipt["head_sha256"] != file_hash(source / "head.pt") or
            receipt["contexts"] != len(expected["schedule"])):
        raise ValueError("Incomplete or different source training run")
    real_pairs, hashes = [], []
    for i, opening_spec in enumerate(expected["schedule"]):
        path = source / f"context_{i:02d}.json"
        record = read(path)
        if (record["case"] != opening_spec["case"] or record["period"] != opening_spec["period"] or
                record["hold"] != expected["hold"] or
                [r["name"] for r in record["arms"]] != ["native", "midpoint", "endpoint"] or
                any(not np.isclose(np.mean(r["rewards_by_period"]), r["reward"], rtol=0, atol=1e-12)
                    for r in record["arms"])):
            raise ValueError("Source context does not reproduce its physical rewards or opening")
        for left, right in measured_pairs(record):
            real_pairs.append((record["case"]["id"], record["period"], left["name"], right["name"],
                               left["reward"], right["reward"]))
        hashes.append(file_hash(path))
    with (source / "pairs.jsonl").open(encoding="utf-8") as stream:
        fields = ("case", "period", "left", "right", "left_reward", "right_reward")
        logged = [tuple(json.loads(line)[k] for k in fields) for line in stream]
    if (logged != real_pairs or len(real_pairs) != receipt["training_pairs"] or
            ("context_sha256" in receipt and hashes != receipt["context_sha256"])):
        raise ValueError("Source contexts differ from the original fitted reward pairs")
    return hashes


def train(args):
    permute = getattr(args, "permute_training_rewards", False)
    source = getattr(args, "training_contexts", None)
    if bool(source) != permute:
        raise ValueError("The permuted-label control requires its original --training-contexts")
    root, learner, ident, sha, candidate = setup(args)
    schedule = training_schedule()
    evaluations = [full_case(k) for k in EVAL_CASES]
    for case, _ in schedule:
        for test in evaluations:
            if (any(case[k] == test[k] for k in ("decoder", "traffic", "scene", "population")) or
                    case["lifecycle"]["plan_seed"] == test["lifecycle"]["plan_seed"]):
                raise ValueError("Training and evaluation keys overlap")
    registration = dict(checkpoint_sha256=sha, model=ident,
             schedule=[dict(case=c, period=p) for c,p in schedule], hold=HOLD,
             objective="paired physically settled raw reward with true switch fees",
             layouts="native, midpoint and endpoint of causal same-price swap path")
    if source is not None:
        hashes = verify_training_source(source, root, registration)
        registration.update(training_context_sha256=hashes, permute_within_opening=True,
                            permutation_seed=46991,
                            source_registration_sha256=file_hash(source / "registration.json"))
    register(root / "registration.json", registration)
    records = []
    before_actions, rng = learner.s.actions, random_state()
    try:
        for i, (case, period) in enumerate(schedule):
            file = (source or root) / f"context_{i:02d}.json"
            if file.exists():
                result = read(file)
                if result["case"] != case or result["period"] != period or result["hold"] != HOLD:
                    raise ValueError("Saved training context does not match registration")
            else:
                result = collect_context(learner, case, candidate, period)
                write_json(file, result)
                print("measured", ident["seed"], case["id"], period, flush=True)
            records.append(result)
        if args.command == "collect":
            return

        from .model import LocationHead, Preference, fit_head, location_features
        head = LocationHead()
        examples, pair_rows = [], []
        label_rng = np.random.default_rng(46991) if permute else None
        for record in records:
            case, period = record["case"], record["period"]
            env, _, _, _, obs, _ = opening(learner, case, candidate, period)
            raw = obs["candidate"]
            if matrix_hex(raw) != record["arms"][0]["matrix"]:
                raise AssertionError("Reconstructed training state differs")
            features = location_features(env, raw)
            if not np.array_equal(head.layout(features, raw, env.spec, env.capacity), raw):
                raise AssertionError("Untrained location head changed the original proposal")
            labels = assigned_rewards(record["arms"], label_rng)
            for left, right in measured_pairs(record):
                weight_left = unpack_matrix(left["matrix"], raw.shape)
                weight_right = unpack_matrix(right["matrix"], raw.shape)
                labeled_left, labeled_right = labels[left["name"]], labels[right["name"]]
                examples.append(Preference(features, raw, weight_left, weight_right,
                                           labeled_left["value"], labeled_right["value"]))
                pair_rows.append(dict(case=case["id"], period=period, left=left["name"], right=right["name"],
                                      left_reward=labeled_left["value"], right_reward=labeled_right["value"],
                                      left_reward_source=labeled_left["source"],
                                      right_reward_source=labeled_right["source"]))
        diagnostics = fit_head(head, examples)
        artifact = dict(version=1, checkpoint_sha256=sha, model_seed=ident["seed"],
                        training_gs=ident["training_gs"], state_dict=head.state_dict(),
                        training_registration_sha256=file_hash(root / "registration.json"))
        temporary = root / "head.tmp"
        torch.save(artifact, temporary)
        temporary.replace(root / "head.pt")
        write_rows(root / "pairs.jsonl", pair_rows)
        write_json(root / "complete.json", dict(seed=ident["seed"], training_gs=ident["training_gs"],
                   checkpoint_sha256=sha, head_sha256=file_hash(root / "head.pt"), contexts=len(records),
                   training_pairs=len(pair_rows), measured_arms=sum(len(r["arms"]) for r in records),
                   hold=HOLD, fit=diagnostics, permuted_training_rewards=permute,
                   context_sha256=[file_hash((source or root) / f"context_{i:02d}.json")
                                   for i in range(len(records))]))
        print("trained", ident["seed"], dumps(diagnostics), flush=True)
    finally:
        learner.s.actions = before_actions
        restore_random(rng)
        if learner.hashes() != ident["hashes"]:
            raise RuntimeError("A mature model component changed during training")


def compact(result, request_file=None):
    metrics = result["metrics"]
    request_hash = sha256()
    pack = struct.Struct("<QQIIdI").pack
    latencies = []
    identity = []
    for r in request_records(result):
        request_hash.update(pack(r["id"], r["user"], r["access"], r["service"], r["arrival"], r["period"]))
        latencies.append(r["penalized_e2e_seconds"])
        if request_file is not None:
            identity.append((r["id"], r["service"], r["period"]))
    if len(latencies) != metrics["requests"] or not np.allclose(
        (np.mean(latencies), np.quantile(latencies, .99)), (metrics["task_penalized"], metrics["p99"]),
        rtol=0, atol=1e-12,
    ):
        raise AssertionError("Request ledger differs from reported physical metrics")
    if request_file is not None:
        np.savez_compressed(request_file, request=np.asarray(identity, dtype=np.int64),
                            penalized_seconds=np.asarray(latencies, dtype=np.float64))
    return (metrics, [{k: row[k] for k in PERIOD_FIELDS} for row in result["rows"]],
            dict(external_step_hashes=result["external_step_hashes"], request_identity_sha256=request_hash.hexdigest()))


def evaluate(args):
    from .model import LocationHead, location_features
    root, learner, ident, sha, candidate = setup(args)
    payload = torch.load(args.head, map_location="cpu", weights_only=True)
    if (payload["version"], payload["checkpoint_sha256"], payload["model_seed"], payload["training_gs"]) != (
        1, sha, ident["seed"], ident["training_gs"]
    ):
        raise ValueError("Location head belongs to a different starting model")
    head = LocationHead()
    head.load_state_dict(payload["state_dict"])
    head.eval()
    case = full_case(args.case)
    register(root / "registration.json", dict(model_seed=ident["seed"], training_gs=ident["training_gs"],
             checkpoint_sha256=sha, original_hashes=ident["hashes"], head_sha256=file_hash(args.head),
             case=case, case_name=args.case, periods=args.periods, timing="live", scheduling="live",
             policy="joint", train=False))
    archived = args.baseline
    if archived:
        reference = read(archived / "registration.json")
        if (reference["case"] != case or reference["checkpoint"]["sha256"] != sha or
                reference["active_hashes"] != ident["hashes"] or reference["policy"] != "joint" or
                reference["training"] or reference["periods"] != args.periods or
                reference["seed"] != ident["seed"] or reference["training_gs"] != ident["training_gs"]):
            raise ValueError("Archived baseline failed identity or horizon checks")
        native_metrics = read(archived / "metrics.json")
        native_flow = read(archived / "flows.json")
        native_rows = [json.loads(row) for row in (archived / "periods.jsonl").read_bytes().splitlines()]
    else:
        native_metrics, native_rows, native_flow = compact(physical_evaluation(
            learner, case, candidate, periods=args.periods, include_ledger=True))

    score_log = []
    def deploy(env, native_layout, period):
        if period != len(score_log) + 1:
            raise AssertionError("Expected precisely one D proposal at every opening")
        features = location_features(env, native_layout)
        result = head.layout(features, native_layout, env.spec, env.capacity)
        quotas = placement_quotas(native_layout, env.capacity)
        if (not np.array_equal(placement_quotas(result, env.capacity), quotas) or
                np.any(result.T @ env.spec > env.capacity + 1e-8)):
            raise AssertionError("Learned D changed quota, holding price, or physical feasibility")
        score_log.append(dict(period=period, native_matrix=matrix_hex(native_layout),
                              projected_matrix=matrix_hex(result), changed_bits=int((native_layout ^ result).sum())))
        return result

    def progress(p):
        if p % 42 == 0:
            print("evaluated", args.case, ident["seed"], p, flush=True)

    learned, rows, flows = compact(physical_evaluation(
        learner, case, candidate, periods=args.periods, include_ledger=True, on_period=progress,
        placement_transform=deploy), root / "learned_requests.npz" if args.save_delays else None)
    if native_flow != flows or len(flows["external_step_hashes"]) != args.periods:
        raise AssertionError("Physical branches received different requests")
    if len(rows) != len(native_rows) or len(score_log) != args.periods:
        raise AssertionError("Incomplete physical comparison")
    active = None
    for row, base, decision in zip(rows, native_rows, score_log, strict=True):
        if row["action"] != "KEEP":
            active = decision["projected_matrix"]
        if (row["candidate_matrix"] != decision["projected_matrix"] or row["active_matrix"] != active
                or row["requests"] != base["requests"]):
            raise AssertionError("Simulator received a different D decision or traffic")
    if (rows[0]["action"] != "BOOTSTRAP" or
            score_log[0]["native_matrix"] != native_rows[0]["candidate_matrix"] or
            any(not np.isclose(rows[0][k], native_rows[0][k], rtol=0, atol=1e-10)
                for k in ("holding_cost", "switch_cost"))):
        raise AssertionError("Native opening or initial fees differ between arms")
    if learner.hashes() != ident["hashes"]:
        raise AssertionError("A base policy network changed during evaluation")
    write_rows(root / "periods.jsonl", rows)
    write_rows(root / "native_periods.jsonl", native_rows)
    write_rows(root / "projections.jsonl", score_log)
    write_json(root / "complete.json", dict(
        model_seed=ident["seed"], training_gs=ident["training_gs"], checkpoint_sha256=sha,
        head_sha256=file_hash(args.head), case=args.case, native=native_metrics, learned=learned,
        periods=args.periods, arrival_hashes=flows["external_step_hashes"],
        request_identity_sha256=flows["request_identity_sha256"], native_archived=bool(archived),
        altered_proposals=sum(r["changed_bits"] > 0 for r in score_log),
        differing_active_periods=sum(a["active_matrix"] != b["active_matrix"] for a,b in zip(rows,native_rows)),
        differing_timing_actions=sum(a["action"] != b["action"] for a,b in zip(rows,native_rows))))
    print("verified", args.case, ident["seed"], learned["task_penalized"]*1000, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    for name in ("collect", "train", "evaluate"):
        cli = commands.add_parser(name)
        cli.add_argument("--checkpoint", required=True, type=Path)
        cli.add_argument("--expected-seed", required=True, type=int)
        cli.add_argument("--expected-gs", required=True, type=int)
        cli.add_argument("--output", required=True, type=Path)
        if name == "train":
            cli.add_argument("--permute-training-rewards", action="store_true",
                             help="Shuffle the three measured reward labels within each training opening")
            cli.add_argument("--training-contexts", type=Path,
                             help="Completed genuine training run supplying the same measured layouts and rewards")
        if name == "evaluate":
            cli.add_argument("--case", required=True, choices=tuple(EVAL_CASES))
            cli.add_argument("--periods", type=int, choices=range(1, 169), default=168, metavar="1..168")
            cli.add_argument("--head", required=True, type=Path)
            cli.add_argument("--baseline", type=Path)
            cli.add_argument("--save-delays", action="store_true", help="Save each request's ID, service, period and penalized delay")
    arguments = parser.parse_args()
    (evaluate if arguments.command == "evaluate" else train)(arguments)
