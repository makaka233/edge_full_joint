"""Replay logged candidate matrices with a frozen scheduler and vary the holding horizon."""

import argparse
from copy import deepcopy
from dataclasses import replace
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
import torch

from edge_joint import matched_service as native
from edge_joint.adaptive_storage import random_state, restore_random
from edge_joint.adaptive_training import matrix_hex
from edge_joint.paired_runner import DEMAND_SEED
from scripts import exp088_run as timing
from scripts.exp027_cases import fork
from scripts.exp115_train import make_case
from scripts.joint_compare_frozen import file_hash, load_policy, save
from scripts.prepare_joint_inputs import prepare


def read_jsonl(path):
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def archived_candidates(records, seed, cycle):
    selected = {}
    controls = []
    for row in records:
        keep, redeploy = row["arms"]
        if row["probability"] < .5 and redeploy["reward_sum"] > keep["reward_sum"]:
            if row["period"] in selected:
                raise ValueError("Duplicate archived candidate")
            selected[row["period"]] = row
        elif row["probability"] < .5 and row["period"] <= 161:
            identity = f"{seed}/{cycle}/{row['period']}/{row['old_matrix']}/{row['proposed_matrix']}"
            controls.append((sha256(identity.encode("ascii")).digest(), row))
    if controls:
        chosen = min(controls, key=lambda item: item[0])[1]
        selected[chosen["period"]] = chosen
    return selected


def eligible_horizons(period):
    return [hold for hold in (2, 8) if period + hold - 1 <= 168]


def opening(env, sim, period, packed):
    """Supply the original decoded action matrix directly at the usual physical boundary."""
    if sim is not None and sim.now != (period - 1) * 24:
        raise ValueError("Simulation is not at the opening boundary")
    env.w.t = (period - 1) * 24
    if sim is not None:
        env.old = sim.deployment.copy()
        sim.refresh_pressure()
    matrix = np.unpackbits(np.frombuffer(bytes.fromhex(packed), dtype=np.uint8)).reshape(28, 32).astype(bool)
    if not matrix.any(axis=1).all() or np.any(matrix.T @ env.spec > env.capacity + 1e-8):
        raise ValueError("Archived matrix violates placement feasibility")
    return dict(candidate=matrix, decode_seconds=0., demand=env.w.node_demand(), x=None, audit=None)


def metrics(rows, terminal=None):
    delays = [delay for row in rows for delay in row["penalized_delays"]]
    requests = sum(row["requests"] for row in rows)
    if requests != len(delays) or requests == 0:
        raise ValueError("Incomplete request ledger")
    return dict(
        raw_reward=float(np.mean([row["reward_raw"] for row in rows])),
        penalized_ms=float(np.mean(delays)) * 1000, p99_ms=float(np.quantile(delays, .99)) * 1000,
        hold_cost=sum(row["holding_cost"] for row in rows), switch_cost=sum(row["switch_cost"] for row in rows),
        requests=requests, severe=sum(row["reward_raw"] <= -20 for row in rows),
        censored=sum(row["censored"] for row in rows), dropped=sum(row["drops"] for row in rows),
        terminal_backlog=terminal,
    )


def branch(case, model, env, sim, ctx, period, pair, action, hold):
    env, sim = fork(env, sim)
    sim.dispatch_tags = None
    ctx = deepcopy(ctx)
    rows = []
    previous_cohort = None
    target = pair["proposed_matrix"] if action else pair["old_matrix"]
    for offset in range(hold):
        tick = period + offset
        prepared = opening(env, sim, tick, pair["proposed_matrix"] if offset == 0 else target)
        sim, row, cohort = timing.step(env, sim, ctx, tick, case, model, prepared,
                                      action if offset == 0 else 0, finalize=offset == hold - 1)
        if row["active_matrix"] != target or matrix_hex(sim.deployment) != target:
            raise RuntimeError("Branch did not hold its assigned layout")
        if rows:
            timing.settle(env, rows[-1], previous_cohort)
        rows.append(row)
        previous_cohort = cohort
    if sim.now != (period + hold - 1) * 24 + env.tail:
        raise RuntimeError("Short horizon did not receive its native scoring tail")
    fields = ("period", "requests", "reward_raw", "e2e_penalized", "p99", "trace_sha256",
              "holding_cost", "switch_cost", "censored", "drops", "backlog_in", "backlog_out")
    return dict(metrics=metrics(rows, sim.active_requests),
                continuous_first_two=metrics(rows[:2]) if hold > 2 else None,
                rows=[{k: row[k] for k in fields} for row in rows])


def physical_fingerprint(env, sim, ctx):
    return native.c.r.fp(dict(
        physical=sim.snapshot(), macro=env.w.audit_state(), node_demand=env.w.node_demand().tolist(),
        center_rng=env.w.center_rng.bit_generator.state, noise_rng=env.w.noise_rng.bit_generator.state,
        history={k: v.tolist() if isinstance(v, np.ndarray) else v for k, v in ctx.items()},
        requests=[(r.id, r.arrival.time, r.finish) for r in sim.requests],
        deployment=matrix_hex(sim.deployment),
    ))


def replay_cycle(learner, cycle, worker, output):
    pairs = read_jsonl(worker / f"pairs.{cycle}.jsonl")
    facts = read_jsonl(worker / f"timing.{cycle}.jsonl")
    selected = archived_candidates(pairs, learner.seed, cycle)
    if [f["period"] for f in facts] != list(range(1, len(facts) + 1)):
        raise ValueError("Incomplete factual prefix")
    case = make_case(DEMAND_SEED, "T", cycle, 168)
    case.setdefault("index", 0)
    candidate = native.read("runs/results/EXP112/protocol.json")["candidate"]
    env = native._world(case, candidate)
    model = replace(learner.cfg, freeze_ds=True), learner.d, learner.s, learner.gate
    ctx, sim = timing.context(), None
    last_opening = max(selected, default=0)
    if last_opening > len(facts) + 1:
        raise ValueError("Cannot reconstruct the prefix of an archived opening")
    with (output / "openings.jsonl").open("x") as out:
        for period in range(1, last_opening + 1):
            if period in selected:
                pair = selected[period]
                if sim is None or matrix_hex(sim.deployment) != pair["old_matrix"]:
                    raise RuntimeError("Frozen path did not reproduce the original old matrix")
                fingerprint = physical_fingerprint(env, sim, ctx)
                by_horizon = {}
                for hold in eligible_horizons(period):
                    arms = [branch(case, model, env, sim, ctx, period, pair, action, hold) for action in (0, 1)]
                    for offset in range(hold):
                        a, b = (item["rows"][offset] for item in arms)
                        if (a["trace_sha256"], a["requests"]) != (b["trace_sha256"], b["requests"]):
                            raise RuntimeError("Counterfactual branches received different requests")
                        if offset < 2:
                            recorded = pair["arms"][0]["rows"][offset]
                            if (a["trace_sha256"], a["requests"]) != (recorded["trace_sha256"], recorded["requests"]):
                                raise RuntimeError("Branch differs from archived pair demand")
                        if period + offset <= len(facts):
                            recorded = facts[period + offset - 1]
                            if (a["trace_sha256"], a["requests"]) != (recorded["trace_sha256"], recorded["requests"]):
                                raise RuntimeError("Branch differs from archived factual demand")
                    by_horizon[hold] = arms
                if physical_fingerprint(env, sim, ctx) != fingerprint:
                    raise RuntimeError("Counterfactual evaluation perturbed factual opening")
                record = dict(seed=learner.seed, cycle=cycle, period=period, opening_state=fingerprint,
                              old_matrix=pair["old_matrix"], proposed_matrix=pair["proposed_matrix"],
                              sample=("historical_positive" if pair["arms"][1]["reward_sum"] > pair["arms"][0]["reward_sum"]
                                      else "historical_nonpositive_control"),
                              historical_action=facts[period-1]["action"] if period <= len(facts) else None,
                              original_adoption_probability=pair["probability"],
                              original_two_window_rewards=[arm["reward_sum"] / 2 for arm in pair["arms"]],
                              historical_trace_windows_available=min(8, max(0, len(facts) - period + 1)),
                              horizons=by_horizon)
                out.write(json.dumps(record, separators=(",", ":"), allow_nan=False) + "\n")
                out.flush()
            if period == last_opening:
                break
            factual = facts[period - 1]
            prepared = opening(env, sim, period, factual["candidate_matrix"])
            if sim is not None and factual["old_matrix"] != matrix_hex(sim.deployment):
                raise RuntimeError("Replay drifted from the logged predecision placement")
            action = int(factual["action"] in ("BOOTSTRAP", "REDEPLOY"))
            sim, observed, cohort = timing.step(env, sim, ctx, period, case, model, prepared, action)
            if (observed["active_matrix"], observed["trace_sha256"], len(cohort)) != (
                    factual["active_matrix"], factual["trace_sha256"], factual["requests"]):
                raise RuntimeError("Replay diverged from factual layout or arrivals")
    return dict(cycle=cycle, case=case["id"], original_pairs=len(pairs), selected=len(selected),
                eight_window_eligible=sum(period <= 161 for period in selected), factual_prefix_replayed=last_opening-1)


def run(args):
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    prepare()
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    native.ROOT = output / "private"
    native.install("multi")
    spec = dict(kind="checkpoint", path=str(args.checkpoint.resolve()), sha256=file_hash(args.checkpoint))
    learner, identity = load_policy(spec)
    if identity["training_gs"] != 1712 or str(learner.seed) != args.worker.name:
        raise ValueError("Expected this seed's paused 1712-GS checkpoint")
    save(output / "registration.json", dict(
        checkpoint_sha256=spec["sha256"], identity=identity, cycle=args.cycle, horizons=[2, 8],
        selection="all archived positive two-window REDEPLOY candidates with greedy KEEP",
        controls="first SHA256(seed/cycle/period/old_hex/new_hex) among eight-window-eligible historical nonpositive candidates with greedy KEEP, per seed/cycle",
        scheduler="same seed frozen 1712-GS S", factual_path="archived factual actions and matrices",
        pair_file_sha256=file_hash(args.worker / f"pairs.{args.cycle}.jsonl"),
        facts_sha256=file_hash(args.worker / f"timing.{args.cycle}.jsonl")))
    rng = random_state()
    actions = learner.s.actions
    before = native.digest(learner.state())
    try:
        with torch.no_grad():
            result = replay_cycle(learner, args.cycle, args.worker, output)
    finally:
        learner.s.actions = actions
        restore_random(rng)
        if native.digest(learner.state()) != before or file_hash(args.checkpoint) != spec["sha256"]:
            raise RuntimeError("Frozen counterfactual evaluation changed model state")
    save(output / "complete.json", dict(**result, unchanged_learner_digest=before))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--worker", type=Path, required=True, help="Original worker directory named by seed")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--cycle", type=int, required=True)
    parser.add_argument("--output", type=Path, required=True)
    run(parser.parse_args())
