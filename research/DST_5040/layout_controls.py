"""Hold the 1,712-GS scheduler and timing fixed while crossing replica counts with locations."""
import argparse
from contextlib import nullcontext
from dataclasses import replace
import gzip
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import csr_matrix
import torch

from edge_joint import matched_service as native
from edge_joint.adaptive_training import matrix_hex
from edge_joint.joint_report import physical_evaluation
from scripts import exp088_run as physics, exp115_parallel, exp115_train
from scripts.joint_compare_frozen import dumps, file_hash, load_policy, request_records, save
from scripts.prepare_joint_inputs import prepare


CASES = {"A": (20261113, 0), "test2": (20261117, 2)}
ARMS = ("current_low", "history_low", "current_high", "history_high")


def stable_tiebreak(stage, node):
    """A rank independent of case, model, demand intensity, and observed outcomes."""
    payload = f"dst-location-count-v1:{stage}:{node}".encode("ascii")
    return int.from_bytes(hashlib.sha256(payload).digest()[:4], "big") / 2**32


def feasible(matrix, resources, capacity):
    return matrix.any(axis=1).all() and np.all(matrix.T @ resources <= capacity + 1e-8)


def crossed_layouts(current, historical, resources, capacity, expansion_quarters):
    """Preserve one current and one historical subset at each registered stage count."""
    if current.shape != historical.shape or current.dtype != bool or historical.dtype != bool:
        raise ValueError("Expected matching stage-by-node boolean matrices")
    if not all(feasible(m, resources, capacity) for m in (current, historical)):
        raise ValueError("Both reference layouts must cover every stage and fit the case")
    nstages, nnodes = current.shape
    if expansion_quarters not in (1, 2, 3, 4):
        raise ValueError("Expansion fraction must be in quarters")
    lo, full = current.sum(1), historical.sum(1)
    hi = lo + ((full - lo) * expansion_quarters) // 4
    if np.any(lo > full):
        raise ValueError("A historical stage has fewer replicas than its current counterpart")

    # The intersection is kept for every stage. Under low counts the remaining hosts
    # are chosen strictly inside the historical layout, which guarantees feasibility.
    thin = current & historical
    ranks = np.array([[stable_tiebreak(i, j) for j in range(nnodes)] for i in range(nstages)])
    hist_high = thin.copy()
    for stage, wanted in enumerate(lo - thin.sum(1)):
        options = np.flatnonzero(historical[stage] & ~thin[stage])
        ordered = options[np.argsort(ranks[stage, options], kind="stable")]
        thin[stage, ordered[:wanted]] = True
        needed_high = hi[stage] - hist_high[stage].sum()
        hist_high[stage, ordered[:needed_high]] = True

    # The high-count hybrid contains every original host. First maximize agreement
    # with historical positions under per-node capacities, then use the stable rank.
    si, ni = np.nonzero(~current)
    grow = current.copy()
    if np.any(hi != lo):
        resource_types = resources.shape[1]
        nchoices = len(si)
        rows = np.zeros((nstages + nnodes * resource_types, nchoices))
        col = np.arange(nchoices)
        rows[si, col] = 1
        for r in range(resource_types):
            rows[nstages + ni * resource_types + r, col] = resources[si, r]
        room = (capacity - current.T @ resources).ravel()
        needed = hi - lo
        bounds = LinearConstraint(csr_matrix(rows),
                                  np.r_[needed, np.full(len(room), -np.inf)], np.r_[needed, room])
        objective = (~historical[si, ni]) * (nchoices + 1.) + ranks[si, ni]
        result = milp(objective, integrality=np.ones(nchoices), bounds=Bounds(0, 1),
                      constraints=bounds, options={"mip_rel_gap": 0.0})
        if not result.success:
            raise ValueError(f"No optimal nested resource-feasible expansion: {result.message}")
        chosen = result.x > .5
        grow[si[chosen], ni[chosen]] = True

    if not (np.array_equal(thin.sum(1), lo) and np.array_equal(grow.sum(1), hi)
            and np.all(current <= grow) and np.all(thin <= hist_high) and np.all(hist_high <= historical)
            and np.array_equal(hist_high.sum(1), hi)
            and all(feasible(m, resources, capacity) for m in (thin, grow, hist_high))):
        raise AssertionError("Crossed-layout count, nesting, or resource check failed")
    return dict(zip(ARMS, (current, thin, grow, hist_high), strict=True))


def read_hist(path):
    history = json.loads(path.read_bytes())
    rows = history["rows"]
    observed = {r["active_matrix"] for r in rows}
    if (history["case"]["id"] != "EXP115.20261117.test.2" or history["seed"] != 20261117
            or history["training_gs"] != 5040 or not history["complete_episode"]
            or history["scored_periods"] != list(range(1, 169)) or len(rows) != 168 or len(observed) != 1):
        raise ValueError("Expected registered EXP115 test.2 GS5040 constant deployment")
    matrix = np.unpackbits(np.frombuffer(bytes.fromhex(observed.pop()), np.uint8)).reshape(28, 32).astype(bool)
    if matrix.sum(1).tolist() != rows[0]["stage_replicas"] or matrix.sum() != 599:
        raise ValueError("Historical layout and stage counts disagree")
    return matrix


def summarize_geometry(layouts, resources, capacity):
    arms = {
        name: dict(matrix=matrix_hex(matrix), replicas=int(matrix.sum()),
                   per_stage=matrix.sum(1).tolist(), per_node=matrix.sum(0).tolist(),
                   node_resource_usage=(matrix.T @ resources).tolist())
        for name, matrix in layouts.items()
    }
    geometry = {}
    for first, second in (("current_low", "history_low"), ("current_high", "history_high"),
                          ("current_low", "current_high"), ("history_low", "history_high")):
        a, b = layouts[first], layouts[second]
        geometry[f"{first}__{second}"] = dict(
            hamming=int((a != b).sum()), shared=int((a & b).sum()),
            first_subset_of_second=bool(np.all(a <= b)),
            per_node_replica_delta=(b.sum(0) - a.sum(0)).tolist(),
        )
    return dict(arms=arms, comparisons=geometry, capacity=capacity.tolist(), resources=resources.tolist())


def run(args):
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    prepare()
    case_seed, index = CASES[args.case]
    case = exp115_train.make_case(case_seed, "test", index, h=168)
    candidate = native.read("runs/results/EXP112/protocol.json")["candidate"]
    args.output.mkdir(parents=True, exist_ok=False)
    native.ROOT = args.output / "private"
    native.install("multi")
    exp115_parallel.plan_guard = lambda seed: nullcontext()
    checkpoint = args.checkpoint.resolve(strict=True)
    spec = dict(kind="checkpoint", path=str(checkpoint), sha256=file_hash(checkpoint))
    learner, identity = load_policy(spec)
    if identity["training_gs"] != 1712:
        raise ValueError("Expected the paused common 1712-GS checkpoint")
    reference = json.loads(args.flow_reference.read_bytes())
    hashes = reference["external_step_hashes"] if isinstance(reference, dict) else reference
    if len(hashes) != 168:
        raise ValueError("An archived 168-window flow reference is required")
    env = native.world(case, candidate)
    model = (replace(learner.cfg, freeze_ds=True), learner.d, learner.s, learner.gate)
    current = physics.observation(env, None, physics.context(), 1, case, model)["candidate"].copy()
    historical = read_hist(args.historical)
    layouts = crossed_layouts(current, historical, env.spec, env.capacity, args.expansion_quarters)
    if args.expansion_quarters < 4:
        layouts["historical_599"] = historical
    save(args.output / "registration.json", dict(
        case=case, checkpoint=spec, model=identity, policy="keep",
        historical_compact_sha256=file_hash(args.historical), reference_flow_hashes=hashes,
        expansion_quarters=args.expansion_quarters, **summarize_geometry(layouts, env.spec, env.capacity),
    ))
    for name, matrix in layouts.items():
        folder = args.output / name
        folder.mkdir()
        with patch.object(physics, "decode_placement", return_value=SimpleNamespace(matrix=matrix)):
            trajectory = physical_evaluation(learner, case, candidate, policy="keep", include_ledger=True)
        if not trajectory["complete_episode"] or trajectory["external_step_hashes"] != hashes:
            raise AssertionError(f"Historical arrival identities did not match in {name}")
        packed = matrix_hex(matrix)
        if any(r["active_matrix"] != packed for r in trajectory["rows"]):
            raise AssertionError(f"Physical layout did not stay constant in {name}")
        if [r["action"] for r in trajectory["rows"]] != ["BOOTSTRAP"] + ["KEEP"] * 167:
            raise AssertionError("Fixed timing changed")
        with gzip.open(folder / "requests.jsonl.gz", "xt", compresslevel=2) as stream:
            for item in request_records(trajectory):
                stream.write(dumps(item) + "\n")
        keys = ("period", "action", "requests", "completed", "censored", "drops", "backlog_in", "backlog_out",
                "reward_raw", "e2e_penalized", "p99", "holding_cost", "switch_cost", "active_matrix")
        save(folder / "periods.json", {
            "external_step_hashes": trajectory["external_step_hashes"],
            "rows": [{k: r[k] for k in keys} for r in trajectory["rows"]],
        })
        save(folder / "metrics.json", trajectory["metrics"])
        print(args.case, identity["seed"], name, round(trajectory["metrics"]["task_penalized"] * 1000, 3), flush=True)
        del trajectory


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", choices=CASES, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--historical", type=Path, required=True, help="EXP115 original test.2.mid compact JSON")
    parser.add_argument("--flow-reference", type=Path, required=True, help="168 hashes or a compact trajectory with external_step_hashes")
    parser.add_argument("--expansion-quarters", type=int, choices=(1, 2, 3, 4), required=True)
    parser.add_argument("--output", type=Path, required=True)
    run(parser.parse_args())
