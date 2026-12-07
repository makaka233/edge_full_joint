"""Compare independently frozen joint policies on precisely the same external arrivals."""
import argparse
from contextlib import nullcontext
import gzip
from hashlib import file_digest
import json
from pathlib import Path

import numpy as np
import torch

from edge_joint import matched_service as native
from edge_joint.joint_report import physical_evaluation
from scripts import exp115_parallel, exp115_train


def file_hash(path):
    with path.open("rb") as inp:
        return file_digest(inp, "sha256").hexdigest()


def json_value(v):
    if isinstance(v, np.ndarray):
        return v.tolist()
    if isinstance(v, np.generic):
        return v.item()
    raise TypeError(f"Unsupported value {type(v).__name__}")


def dumps(obj):
    return json.dumps(obj, ensure_ascii=False, allow_nan=False, default=json_value, separators=(",", ":"))


def save(path, obj):
    with path.open("x", encoding="utf-8") as out:
        out.write(dumps(obj))


def load_policy(spec):
    if spec["kind"] == "checkpoint":
        path = Path(spec["path"])
        if file_hash(path) != spec["sha256"]:
            raise ValueError(f"Checkpoint changed after registration: {path}")
        checkpoint = torch.load(path, map_location="cpu", weights_only=False)
        state = checkpoint["state"]
        scales = checkpoint.get("scales") or state["t"]["meta"]["scales"]
        learner = native.Learners(checkpoint["seed"], scales=scales)
        learner.restore(state)
        saved_prior = state["t"]["meta"].get("timing_prior_spec")
        if saved_prior is not None:
            from edge_joint.timing_prior import attach_timing_prior
            if attach_timing_prior(learner.t) != saved_prior:
                raise ValueError("Timing prior differs from checkpoint")
        checkpoint_gs = checkpoint.get("checkpoint_gs")
    else:
        scale_path = spec.get("scale_path")
        if scale_path and file_hash(Path(scale_path)) != spec["scale_sha256"]:
            raise ValueError("Training calibration changed after registration")
        learner = native.Learners(spec["seed"], scales=native.read(scale_path) if scale_path else None)
        if spec["kind"] == "system_initial":
            from edge_joint.system_timing import configure_system_timing
            price = native.read("configs/experiment.json")["cost_model"]["delay_weight"]
            configure_system_timing(learner.t, "reward", price)
        elif scale_path:
            from edge_joint.timing_prior import attach_timing_prior
            attach_timing_prior(learner.t)
        checkpoint_gs = 0
    return learner, dict(seed=learner.seed, training_gs=checkpoint_gs, hashes=learner.hashes(),
                         system_credit=getattr(learner.t, "system_credit", None),
                         counts=learner.counts(), prior=getattr(learner.t, "timing_prior_spec", None))


def request_records(result):
    """Join deadline scores to physical finishes, including late and unfinished requests."""
    ledger = iter(result["ledger"])
    for row in result["rows"]:
        arrivals = row["arriving_users"]
        scores = row["penalized_delays"]
        for arrival, score in zip(arrivals, scores, strict=True):
            item = next(ledger)
            user, access, service, when = arrival
            if (when, service, access) != (item["arrival"], item["service"], item["access"]):
                raise ValueError("Deadline and physical ledgers disagree on request identity")
            yield dict(**item, user=user, period=row["period"], score_deadline=row["score_deadline"],
                       penalized_e2e_seconds=score, on_time=item["finish"] is not None and
                       item["finish"] <= row["score_deadline"])
    if next(ledger, None) is not None:
        raise ValueError("Extra physical requests")


def main(args):
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    policies = []
    for path in args.checkpoint:
        path = path.resolve()
        policies.append(dict(kind="checkpoint", path=str(path), sha256=file_hash(path)))
    for seed in args.initial:
        policies.append(dict(kind="random", seed=seed))
    for seed, filename in args.prior_initial:
        path = Path(filename).resolve()
        policies.append(dict(kind="prior_initial", seed=int(seed), scale_path=str(path),
                             scale_sha256=file_hash(path)))
    for seed, filename in getattr(args, "system_initial", []):
        path = Path(filename).resolve()
        policies.append(dict(kind="system_initial", seed=int(seed), scale_path=str(path),
                             scale_sha256=file_hash(path)))
    if not policies:
        raise ValueError("Specify at least one policy")
    if not 1 <= args.periods <= 168 or args.case_index < 0:
        raise ValueError("Invalid time horizon or case index")

    case = exp115_train.make_case(args.demand_seed, "test", args.case_index, h=168)
    candidate = native.read("runs/results/EXP112/protocol.json")["candidate"]
    plan = dict(case=case, periods=args.periods, diagnostic=args.periods < 168,
                policy=args.policy, candidate=candidate, models=policies)
    if args.check_only:
        for spec in policies:
            _, identity = load_policy(spec)
            print(dumps(dict(zero_physical_gs=True, policy=spec, identity=identity)), flush=True)
        return
    root = args.output.resolve()
    root.mkdir(parents=True, exist_ok=False)
    save(root / "registration.json", plan)
    comparison = []
    reference = None
    for index, spec in enumerate(policies, 1):
        folder = root / f"policy_{index:02d}"
        folder.mkdir()
        native.ROOT = folder / "private"
        native.install("multi")
        # Every run has an exclusively created directory and is evaluated sequentially.
        exp115_parallel.plan_guard = lambda seed: nullcontext()
        learner, identity = load_policy(spec)
        save(folder / "model.json", identity)
        with gzip.open(folder / "settled_periods.jsonl.gz", "xt", encoding="utf-8", compresslevel=2) as stream:
            def record(row):
                stream.write(dumps(row) + "\n")
                stream.flush()
            result = physical_evaluation(learner, case, candidate, periods=args.periods,
                                         policy=args.policy, on_settled=record, include_ledger=True)
        hashes = result["external_step_hashes"]
        if reference is not None and reference != hashes:
            raise ValueError("Models received different period-by-period external arrivals")
        reference = hashes
        save(folder / "flow_hashes.json", hashes)
        with gzip.open(folder / "requests.jsonl.gz", "xt", encoding="utf-8", compresslevel=2) as stream:
            for item in request_records(result):
                stream.write(dumps(item) + "\n")
        m = result["metrics"]
        save(folder / "metrics.json", m)
        comparison.append(dict(index=index, kind=spec["kind"], seed=learner.seed,
                               reward=m["reward"], penalized_ms=1000 * m["task_penalized"],
                               completed_ms=1000 * m["task_e2e"] if m["task_e2e"] is not None else None,
                               p99_ms=1000 * m["p99"], worst_reward=m["worst_reward"], severe=m["severe"],
                               censored=m["censored"], dropped=m["dropped"], terminal_backlog=m["terminal"],
                               total_cost=m["total"], holding_cost=m["holding"], switching_cost=m["switch"]))
        print(dumps(comparison[-1]), flush=True)
    save(root / "comparison.json", dict(all_external_hashes_equal=True, summary=comparison))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, action="append", default=[])
    parser.add_argument("--system-initial", nargs=2, metavar=("SEED", "TRAINING_SCALES_JSON"),
                        action="append", default=[])
    parser.add_argument("--initial", type=int, action="append", default=[])
    parser.add_argument("--prior-initial", nargs=2, metavar=("SEED","TRAINING_SCALES_JSON"),
                        action="append", default=[])
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--demand-seed", type=int, required=True)
    parser.add_argument("--case-index", type=int, required=True)
    parser.add_argument("--periods", type=int, default=168)
    parser.add_argument("--policy", choices=("joint", "2h", "keep"), default="joint")
    parser.add_argument("--check-only", action="store_true")
    main(parser.parse_args())
