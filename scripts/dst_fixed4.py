"""Frozen fixed4 evaluation on the two registered EXP115 stable trajectories."""
import argparse
from dataclasses import replace
from datetime import timedelta
import json
from pathlib import Path
import subprocess
import time
import traceback

import numpy as np
import torch

from edge_joint import matched_service as mature
from edge_joint.adaptive_physics import switch_cost
from edge_joint.adaptive_storage import append, atomic, random_state, restore_random, run_lock
from scripts import exp106_physics as legacy


ROOT = Path("runs/results/DST_FIXED4")
BASE = "5dabc081f7ed7a7a67bce2bf984e6b87430451fc"
ARCHIVE = "4295cb816fa14b62cf8e069e44567c98393e86fe"
MODEL_SHA = {
    20261113: "657162537f6e0d59d6fb8a5953013e35f6248126f6c19baa3812a50ceb1220ad",
    20261117: "07dc7039ff1a56c9204016019e003488fad6da21d0136fea0b45f44449b139c3",
}
PERIODS = 168
LIMIT = PERIODS * len(MODEL_SHA)
physics = legacy.timing.physics
fp = mature.c.r.fp


def require(condition, message):
    if not condition:
        raise ValueError(message)


def git(*args):
    return subprocess.check_output(["git", *args])


def head():
    return git("rev-parse", "HEAD").decode().strip()


def write(path, value):
    path = Path(path)
    payload = json.dumps(value, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
    atomic(path, lambda file: file.write(payload.encode("utf-8") + b"\n"))


def fixed4_action(gs):
    if not 1 <= gs <= PERIODS:
        raise ValueError(f"GS out of range: {gs}")
    return int(gs % 2 == 1)


def legal(matrix, env):
    require(matrix.shape == (28, 32) and np.isin(matrix, [0, 1]).all()
            and matrix.any(axis=1).all()
            and np.all(matrix.T @ env.spec <= env.capacity + 1e-8),
            "Deployment violates binary, coverage, RAM or SSD constraints")


def archived(name):
    return json.loads(git("show", f"{ARCHIVE}:research/EXP122/evidence/{name}.json"))


def request_ids(ledger):
    return [[r[k] for k in ("id", "arrival", "service", "access", "user")] for r in ledger]


def history(seed):
    folder = mature.ROOT / "multi" / f"seed{seed}"
    files = {p: folder / "episodes" / f"test.0.{p}.json" for p in ("last", "2h")}
    return files, {p: mature.read(path) for p, path in files.items()}


def loaded(seed, protocol, reference):
    path = mature.ROOT / "multi" / f"seed{seed}" / "models/last.pt"
    require(mature.sha(path) == MODEL_SHA[seed], f"Seed {seed} checkpoint SHA")
    saved = torch.load(path, map_location="cpu", weights_only=False)
    require(saved["identity"] == fp(protocol) and saved["seed"] == seed
            and saved["arm"] == "multi", "Mature checkpoint identity")
    state = saved["state"]
    models = mature.Learners(seed, state["t"]["meta"]["scales"], arm="multi")
    models.restore(state)
    digest = mature.digest(state)
    require(mature.digest(models.state()) == digest
            and models.hashes() == reference["model_hashes"]
            and models.counts() == reference["model_counts"], "Complete model restore or historical identity")
    return path, models, digest


def model_tuple(models):
    return (replace(models.cfg, freeze_ds=True), models.d, models.s, models.gate)


def verify_history(seed, old, keep, case):
    fixed, learned = old["2h"], old["last"]
    for result in (fixed, learned):
        require(result["case"] == case and result["scored_periods"] == list(range(1, PERIODS + 1))
                and result["rows"][-1]["score_deadline"] == 4040.0
                and not result["train"] and result["new_T_updates"] == 0
                and result["full_DS_state_frozen"], "Original frozen protocol")
    require(fixed["model_hashes"] == learned["model_hashes"]
            and fixed["external_step_hashes"] == learned["external_step_hashes"]
            and request_ids(fixed["ledger"]) == request_ids(learned["ledger"])
            and fixed["rows"][0]["active_matrix"] == learned["rows"][0]["active_matrix"],
            "Historical EXP115 pairing")
    require(fixed["metrics"]["redeploy"] == 167 and fixed["rows"][0]["action"] == "BOOTSTRAP"
            and all(row["action"] == "REDEPLOY" for row in fixed["rows"][1:]), "Historical fixed2 cadence")
    require(keep["source_sha256"] == MODEL_SHA[seed] and keep["observed_until"] == 4040.0
            and keep["scored_periods"] == list(range(1, PERIODS + 1))
            and keep["audit"]["complete_168"] and keep["audit"]["reward_and_cost_reconciled"]
            and keep["metrics"]["requests"] == fixed["metrics"]["requests"], "Archived KEEP pairing receipt")
    trace = [[r[k] for k in ("id", "user", "arrival", "service", "access")] for r in fixed["ledger"]]
    require(fp(trace) == keep["audit"]["recomputed_sha256"], "Archived KEEP ordered request identity")


def preflight():
    require(not git("status", "--porcelain", "--untracked-files=no"), "Commit tracked code before sealing")
    for path in ("scripts/exp106_physics.py", "scripts/exp107_engine.py", "edge_d/_engine",
                 "edge_s", "comparison", "configs/exp114_resources.json", "configs/exp112_lifecycle.json"):
        require(not git("diff", BASE, "HEAD", "--name-only", "--", path), f"Frozen base difference: {path}")
    commands = [gs for gs in range(1, PERIODS + 1) if fixed4_action(gs)]
    require(commands == [1, *range(3, 168, 2)] and len(commands) - 1 == 83, "Fixed4 schedule")
    require(not (ROOT / "seal.json").exists() and not (ROOT / "attempts.jsonl").exists(), "Already sealed or attempted")
    p = mature.read(mature.ROOT / "protocol.json")
    keep_archive = archived("physical_light_evidence")["records"]
    keep_cases = archived("physical_protocol")["cases"]
    inputs = {str(mature.ROOT / "protocol.json"): mature.sha(mature.ROOT / "protocol.json")}
    resource = Path("runs/results/EXP114/resource_tables.json")
    require(mature.sha(resource) == p["resource_table_sha"], "Original resource table")
    inputs[str(resource)] = mature.sha(resource)
    evidence = {}
    starts_seconds = []
    for seed in MODEL_SHA:
        files, old = history(seed)
        fixed = old["2h"]
        case = next(x for x in p["cases"] if x["id"] == f"EXP115.{seed}.test.0")
        require(case["lifecycle"]["mode"] == "stable" and case["slots"] == PERIODS, "Only stable test.0")
        keep = keep_archive[f"D0_KEEP_S.{seed}"]
        verify_history(seed, old, keep, case)
        keep_case = next(x for x in keep_cases if x["seed"] == seed)
        require(keep_case == case, "Archived KEEP demand case")
        plan_seed = case["lifecycle"]["plan_seed"]
        path = mature.ROOT / "plans" / f"{plan_seed}.json"
        receipt = mature.ROOT / "plan_identities" / f"{plan_seed}.json"
        require(path.is_file() and receipt.is_file() and mature.sha(path) == mature.read(receipt)["sha256"],
                "Mature user plan hash")
        checkpoint, models, digest = loaded(seed, p, fixed)
        placement_seconds = []
        for _ in range(3):
            env = mature._world(case, p["candidate"])
            start = time.perf_counter()
            proposal = physics.observation(env, None, physics.context(), 1, case, model_tuple(models))
            placement_seconds.append(time.perf_counter() - start)
            legal(proposal["candidate"], env)
            require(switch_cost(env, proposal["candidate"], proposal["candidate"]) == 0,
                    "Unchanged layout has a switching cost")
            require(physics.matrix_hex(proposal["candidate"]) == fixed["rows"][0]["active_matrix"],
                    f"Seed {seed} opening deployment differs")
        for row in old["last"]["rows"][1:]:
            action, q, explored = models.t.act([*row["timing_observation"], (169 - row["period"]) / 167], 0.)
            require(action == row["t_action"] and not explored
                    and np.allclose(q, row["q_centered"], rtol=1e-6, atol=1e-6),
                    f"Historical learned T replay seed {seed} GS{row['period']}")
        require(mature.digest(models.state()) == digest, "Zero-GS check altered the checkpoint state")
        for file in (*files.values(), path, receipt, checkpoint):
            inputs[str(file)] = mature.sha(file)
        starts_seconds.append(fixed["seconds"])
        evidence[str(seed)] = dict(case=case, case_hash=fp(case), restored_state_digest=digest,
            model_hashes=models.hashes(), model_counts=models.counts(), checkpoint_sha256=MODEL_SHA[seed],
            request_sequence_sha256=fp(request_ids(fixed["ledger"])), user_trace_hash=fixed["user_trace_hash"],
            external_step_hashes=fixed["external_step_hashes"], user_plan=mature.read(receipt),
            opening_matrix=fixed["rows"][0]["active_matrix"], opening_candidate_seconds=placement_seconds,
            learned_actions_replayed=167, historical_fixed2_seconds=fixed["seconds"],
            historical_fixed2_seconds_per_gs=fixed["seconds"] / PERIODS)
    total_seconds = sum(starts_seconds)
    now = mature.now()
    sources = ["scripts/dst_fixed4.py", "scripts/dst_fixed4_report.py", "scripts/exp088_run.py",
               "scripts/exp106_physics.py", "edge_joint/adaptive_training.py", "edge_joint/adaptive_physics.py",
               "edge_joint/matched_service.py", "edge_d/placement.py", "edge_s/agent.py"]
    seal = dict(source_sha=head(), formal_base=BASE, keep_archive_sha=ARCHIVE, registered_at=now.isoformat(),
        physical_limit=LIMIT, attempts_per_seed=PERIODS, tail_seconds_per_seed=8, training_updates=0,
        policy="fixed4 only; historical policies remain in their original modules",
        bootstrap=1, redeploy_gs=commands[1:], cases=evidence, input_sha256=inputs,
        source_sha256={path: mature.sha(path) for path in sources},
        timing=dict(historical_seconds=total_seconds, historical_mean_seconds_per_gs=total_seconds / LIMIT,
                    estimate_seconds=[round(total_seconds), round(total_seconds * 1.5)],
                    estimated_end_if_started_now=[(now + timedelta(seconds=s)).isoformat()
                                                 for s in (total_seconds, 1.5 * total_seconds)]),
        actual_preflight_physical_gs=0, torch=torch.__version__, threads=torch.get_num_threads())
    write(ROOT / "seal.json", seal)
    print(json.dumps({k: seal[k] for k in ("source_sha", "registered_at", "physical_limit", "timing")}, indent=2))


def budget_begin(seed, gs):
    path = ROOT / "attempts.jsonl"
    seen = legacy.rows_read(path)
    starts = [(r["seed"], r["gs"]) for r in seen if r["status"] == "started"]
    expected = [(s, p) for s in MODEL_SHA for p in range(1, PERIODS + 1)]
    require(len(starts) < LIMIT and starts == expected[:len(starts)] and expected[len(starts)] == (seed, gs),
            "Out of order, duplicate, or over-budget physical attempt")
    append(path, [dict(seed=seed, gs=gs, status="started", at=mature.now().isoformat(),
                       tail_seconds=8 if gs == PERIODS else 0)])


def evaluate(seed, p, seal, fixed):
    result = evaluate_frozen(seed, p, seal["source_sha"], seal["cases"][str(seed)], fixed, "fixed4",
        fixed4_action, 83, ROOT / f"scored.seed{seed}.jsonl", ROOT / "attempts.jsonl", budget_begin)
    write(ROOT / f"test.0.seed{seed}.fixed4.json", result)


@torch.no_grad()
def evaluate_frozen(seed, p, source_sha, registered, fixed, policy, action_for, commands,
                    period_log, attempt_log, begin, observe_dispatch=None, progress=None):
    """Original frozen physical loop with caller-owned schedule and attempt ledger."""
    case = registered["case"]
    _, models, before = loaded(seed, p, fixed)
    require(before == registered["restored_state_digest"], "Unsealed learning state")
    rng = random_state()
    counts = models.counts()
    env = mature._world(case, p["candidate"])
    model = model_tuple(models)
    sim, ctx = None, physics.context()
    rows = []
    previous = None
    tick = time.perf_counter()
    for gs in range(1, PERIODS + 1):
        start = time.perf_counter()
        prepared = physics.observation(env, sim, ctx, gs, case, model)
        candidate = prepared["candidate"]
        legal(candidate, env)
        if gs == 1:
            require(physics.matrix_hex(candidate) == registered["opening_matrix"], "Opening matrix")
        action = action_for(gs)
        require(action in (0, 1) and (gs != 1 or action == 1), "Invalid deterministic deployment command")
        old_matrix = physics.matrix_hex(sim.deployment) if sim is not None else None
        begin(seed, gs)
        sim, row, cohort = physics.step(env, sim, ctx, gs, case, model, prepared, action, finalize=gs == PERIODS)
        legal(sim.deployment, env)
        expected = "BOOTSTRAP" if gs == 1 else ("REDEPLOY" if action else "KEEP")
        planned = row["candidate_matrix"] if action else old_matrix
        require(row["action"] == expected and row["active_matrix"] == planned, f"GS{gs} deployment action")
        require(row["active_matrix"] != old_matrix or row["switch_cost"] == 0, f"GS{gs} same-matrix switch fee")
        external = fp([[a[0], a[1], a[2], round(a[3] - row["start"], 9)] for a in row["arriving_users"]])
        require(external == registered["external_step_hashes"][gs - 1]
                and row["arriving_users"] == fixed["rows"][gs - 1]["arriving_users"],
                f"GS{gs} exogenous arrivals do not match")
        # The original step has already settled and verified all resources.
        error = max(abs(r.submitted - r.served - sum(j.remaining for j in r.jobs.values()))
                    for r in sim.resources)
        capacity = max(r.max_capacity_error for r in sim.resources)
        checks = (error, capacity, row["conservation_error"], row["capacity_error"],
                  row["holding_cost"], row["switch_cost"])
        require(all(np.isfinite(checks)) and max(error, row["conservation_error"]) <= 1e-6
                and max(capacity, row["capacity_error"]) <= 1e-8, f"GS{gs} physical conservation")
        require(sim.now == gs * 24 + (8 if gs == PERIODS else 0), f"GS{gs} continuous clock")
        current_counts = models.counts()
        require(all(current_counts[k] == counts[k] for k in counts if k != "S_actions"),
                f"GS{gs} training counters changed")
        row.update(request_hash=external, tail_end_conservation_error=error, tail_end_capacity_error=capacity)
        if observe_dispatch is not None:
            row.update(observe_dispatch(sim, env, row))
        rows.append(row)
        if previous is not None:
            old_row, old_cohort = previous
            physics.settle(env, old_row, old_cohort)
            record_settlement(period_log, old_row)
        if gs == PERIODS:
            record_settlement(period_log, row)
        previous = row, cohort
        append(attempt_log, [dict(seed=seed, gs=gs, status="completed", at=mature.now().isoformat(),
            seconds=time.perf_counter() - start, events=row["events"], checked_request_hash=external)])
        if progress is not None:
            progress(gs, row, time.perf_counter() - tick)
        if gs in (8, PERIODS):
            print(f"seed={seed} gs={gs} seconds_per_gs={(time.perf_counter() - tick) / gs:.3f}", flush=True)
    ledger = legacy.timing.ds.attach_real_completions(rows, sim)
    for entry, request in zip(ledger, sim.requests, strict=True):
        entry["user"] = request.arrival.user
    require(fp(request_ids(ledger)) == registered["request_sequence_sha256"]
            and request_ids(ledger) == request_ids(fixed["ledger"]), "Full request ledger does not match")
    metrics = legacy.timing.statistics(rows, ledger, sim.active_requests)
    require(metrics["redeploy"] == commands and metrics["bootstrap"] == 1
            and metrics["keep"] == PERIODS - 1 - commands, f"Observed {policy} cadence")
    rng_unchanged = mature.digest(random_state()) == mature.digest(rng)
    models.s.actions = counts["S_actions"]
    restore_random(rng)
    after = mature.digest(models.state())
    require(before == after, "Inference changed complete checkpoint state")
    return dict(seed=seed, case=case, policy=policy, source_sha=source_sha,
        model_sha256=MODEL_SHA[seed], state_digest_before=before, state_digest_after=after,
        counts_before=counts, counts_after=models.counts(), global_rng_unchanged_before_restore=rng_unchanged,
        new_training_updates=dict(D=0, S=0, T=0), seconds=time.perf_counter() - tick,
        physical_next_period=169, tail_seconds=8, observed_until=sim.now,
        request_sequence_sha256=registered["request_sequence_sha256"], rows=rows, ledger=ledger, metrics=metrics)


def record_settlement(path, row):
    append(path, [row])
    require(np.isfinite(row["reward_raw"]) and (
        abs(row["reward_raw"] + row["delay_cost"] + row["holding_cost"] + row["switch_cost"]) <= 1e-10),
        f"GS{row['period']} invalid original Reward")


def run():
    seal = mature.read(ROOT / "seal.json")
    require(seal["source_sha"] == head() and not git("status", "--porcelain", "--untracked-files=no"),
            "Execution source is different from the sealed commit")
    require(seal["physical_limit"] == LIMIT and seal["attempts_per_seed"] == PERIODS
            and seal["redeploy_gs"] == list(range(3, 168, 2)), "Invalid sealed budget or cadence")
    require(not (ROOT / "attempts.jsonl").exists() and not (ROOT / "failure.json").exists(),
            "Prior physical attempt found; no retries")
    for path, digest in (seal["input_sha256"] | seal["source_sha256"]).items():
        require(mature.sha(path) == digest, f"Sealed input changed: {path}")
    p = mature.read(mature.ROOT / "protocol.json")
    start = mature.now()
    try:
        for seed in MODEL_SHA:
            _, old = history(seed)
            evaluate(seed, p, seal, old["2h"])
    except Exception:
        write(ROOT / "failure.json", dict(at=mature.now().isoformat(), traceback=traceback.format_exc()))
        raise
    records = legacy.rows_read(ROOT / "attempts.jsonl")
    require(len(records) == LIMIT * 2, "Incomplete physical budget ledger")
    write(ROOT / "completion.json", dict(source_sha=head(), attempted=LIMIT, completed=LIMIT, training_updates=0,
        tail_seconds_total=16, started=start.isoformat(), finished=mature.now().isoformat(),
        wall_seconds=(mature.now() - start).total_seconds(),
        result_sha256={str(s): mature.sha(ROOT / f"test.0.seed{s}.fixed4.json") for s in MODEL_SHA}))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("preflight", "run", "report"))
    args = parser.parse_args()
    torch.set_num_threads(1)
    ROOT.mkdir(parents=True, exist_ok=True)
    with run_lock(ROOT):
        if args.phase == "preflight":
            preflight()
        elif args.phase == "run":
            run()
        else:
            from scripts.dst_fixed4_report import report
            report()


if __name__ == "__main__":
    main()
