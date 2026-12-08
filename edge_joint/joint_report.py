"""Report physical trajectories using settled EXP116 rows and its request statistics."""
from __future__ import annotations

import argparse
import csv
import json
import math
from collections import defaultdict
from pathlib import Path


def frozen_evaluation(engine, learners, case, run_name, policy=None):
    """Original 168-period EXP115/116 test with an 8 s tail. No gradient updates."""
    if int(case["slots"]) != 168:
        raise ValueError("The native timing evaluator requires a 168-period case.")
    if case["split"] not in {"holdout", "fixed"}:
        raise ValueError("Pass a registered validation or holdout case.")
    result = engine.evaluate(learners, case, run_name, policy)
    if not result.get("complete_episode") or len(result["rows"]) != 168:
        raise ValueError(f"Incomplete native evaluation: {run_name}")
    if result.get("train") or result.get("new_T_updates", 0):
        raise ValueError(f"Evaluation performed learning updates: {run_name}")
    return result


def physical_evaluation(learners, case, candidate, *, periods=168, policy="joint",
                        on_period=None, on_settled=None, include_ledger=False,
                        placement_transform=None, allow_training_demand=False):
    """Frozen EXP116 physics with exact settlement and per-request denominators.

    Call matched_service.install("multi") in the worker beforehand. For a short
    diagnostic the last window receives the real eight-second tail. T observes
    the ordinary 168-period clock throughout. The record labels that horizon.
    on_period receives one completed physical period at a time for accounting.
    placement_transform(env, native_matrix, period) can refine D's proposal
    before timing observations, action selection and physical installation.
    """
    from dataclasses import replace
    from edge_joint import matched_service as native
    from edge_joint.adaptive_storage import random_state, restore_random
    from scripts import exp088_run as physics, exp090_run as metrics, exp093_learning as ds

    allowed_splits = {"holdout", "fixed"}
    if allow_training_demand:
        allowed_splits.add("train")
    if case["split"] not in allowed_splits or not 1 <= periods <= 168 or periods > case["slots"]:
        raise ValueError("Use a registered evaluation case and a horizon within that case.")
    if policy not in {"joint", "2h", "keep"}:
        raise ValueError("Unsupported timing policy")
    rng = random_state()
    actions = learners.s.actions
    before = native.digest(learners.state())
    try:
        env = native.world(case, candidate)
        model = (replace(learners.cfg, freeze_ds=True), learners.d, learners.s, learners.gate)
        ctx = physics.context()
        rows = []
        step_hashes = []
        sim = None
        previous_cohort = None
        placement_options = {} if placement_transform is None else {"placement_transform": placement_transform}
        for period in range(1, periods + 1):
            prepared = physics.observation(env, sim, ctx, period, case, model, **placement_options)
            if period == 1 or policy == "2h":
                action = 1
            elif policy == "keep":
                action = 0
            else:
                observation = [*prepared["x"], (169 - period) / 167]
                action = learners.t.act(observation, 0.0)[0]
            sim, row, cohort = physics.step(env, sim, ctx, period, case, model, prepared,
                                            action, finalize=period == periods)
            if previous_cohort is not None:
                physics.settle(env, rows[-1], previous_cohort)
                if on_settled is not None:
                    on_settled(rows[-1])
            if period == periods and on_settled is not None:
                on_settled(row)
            rows.append(row)
            previous_cohort = cohort
            step_hashes.append(native.c.r.fp([[a[0], a[1], a[2], round(a[3] - row["start"], 9)]
                                               for a in row["arriving_users"]]))
            if on_period is not None:
                on_period(period)
        if sim.now != 24 * periods + 8:
            raise RuntimeError("Final physical time does not include the real tail")
        ledger = ds.attach_real_completions(rows, sim)
        values = metrics.statistics(rows, ledger, sim.active_requests)
        return dict(case=case, rows=rows, metrics=values, complete_episode=True,
                    **({"ledger": ledger} if include_ledger else {}),
                    evaluation_horizon=periods, timing_clock=168, new_T_updates=0, train=False,
                    external_step_hashes=step_hashes,
                    trace_hash=native.c.r.fp([[r[k] for k in ("id", "arrival", "service", "access")]
                                              for r in ledger]))
    finally:
        learners.s.actions = actions
        restore_random(rng)
        if native.digest(learners.state()) != before:
            raise RuntimeError("Frozen evaluation altered the learner state")


def _ms(delay):
    return None if delay is None else float(delay) * 1000


def _write_json(path, data):
    path.parent.mkdir(exist_ok=True, parents=True)
    temporary = path.with_suffix(".json.tmp")
    with temporary.open("w", encoding="utf-8") as handle:
        json.dump(data, handle, ensure_ascii=False, allow_nan=False)
    temporary.replace(path)


def record_episode(folder, result, *, seed, arm, run_name, phase, checkpoint_gs,
                   training_start=None, policy="joint"):
    """Save the statistics of one physical episode; keep every settled period.

    Training requires the number of training GS completed before this episode.
    Evaluation requires its frozen model's checkpoint GS. A partial result keeps
    terminal backlog unset; observed backlog at its last boundary remains visible.
    """
    if phase not in {"training", "validation", "holdout"}:
        raise ValueError("phase must be training, validation, or holdout")
    if phase == "training" and training_start is None:
        raise ValueError("training_start must be set to align global training GS")
    if Path(run_name).name != run_name or any(Path(str(x)).name != str(x) for x in (arm, seed)):
        raise ValueError("Episode identifiers cannot contain directories")
    metrics = result["metrics"]
    rows = result["rows"]
    if not rows:
        raise ValueError("No settled periods supplied")
    case = result.get("case") or {}
    full = result.get("complete_episode", result.get("true_terminal", False))
    metadata = dict(seed=int(seed), arm=arm, phase=phase, run=run_name, policy=policy,
                    case_id=case.get("id"), checkpoint_gs=int(checkpoint_gs),
                    training_start=training_start, complete_episode=bool(full),
                    measured_periods=len(rows), registered_horizon=case.get("slots"),
                    timing_clock=result.get("timing_clock"))
    per_period = []
    for index, row in enumerate(rows):
        # e2e_completed uses the original deadline convention. true_completed_sum
        # additionally counts physical finishes that may occur after the cutoff.
        actual_count = row.get("true_completed")
        actual_sum = row.get("true_completed_sum")
        actual_delay = actual_sum / actual_count if actual_count and actual_sum is not None else None
        per_period.append(dict(
            period=int(row["period"]),
            training_gs=(int(training_start) + index + 1 if phase == "training" else None),
            raw_reward=float(row["reward_raw"]), action=row.get("action"),
            requests=int(row["requests"]), completed_by_deadline=row.get("completed"),
            true_completed=actual_count, completed_e2e_ms=_ms(actual_delay),
            scored_completed_e2e_ms=_ms(row.get("e2e_completed")),
            penalized_e2e_ms=_ms(row["e2e_penalized"]),
            censored=int(row["censored"]), dropped=row.get("drops"),
            backlog_in=row.get("backlog_in"), backlog_out=row.get("backlog_out"),
            holding_cost=row.get("holding_cost"), switch_or_initial_cost=row.get("switch_cost"),
        ))
    rewards = [row["raw_reward"] for row in per_period]
    if not all(math.isfinite(v) for v in rewards):
        raise ValueError("Nonfinite raw reward")
    backlogs = [r["backlog_out"] for r in per_period if r["backlog_out"] is not None]
    summary = dict(
        periods=len(rows), requests=metrics["requests"], completed=metrics["completed"],
        completed_e2e_ms=_ms(metrics["task_e2e"]),
        penalized_e2e_ms=_ms(metrics["task_penalized"]),
        penalized_p95_ms=_ms(metrics.get("p95")), penalized_p99_ms=_ms(metrics.get("p99")),
        reward_sum=metrics["reward_sum"], reward_mean=sum(rewards)/len(rewards),
        worst_reward=min(rewards), worst_period=per_period[rewards.index(min(rewards))]["period"],
        severe_reward_periods=sum(x <= -20 for x in rewards),
        censored=metrics["censored"], dropped=metrics.get("dropped"),
        terminal_backlog=metrics.get("terminal") if full else None,
        peak_boundary_backlog=max(backlogs, default=None), last_boundary_backlog=per_period[-1]["backlog_out"],
        initial_cost=metrics.get("initial"), holding_cost=metrics.get("holding"),
        switching_cost=metrics.get("switch"), total_cost=metrics["total"],
        changes=metrics.get("changes"), redeploy_commands=metrics.get("redeploy"),
        keep_commands=metrics.get("keep"),
    )
    output = Path(folder) / "episodes" / str(arm) / str(seed) / phase / f"{run_name}.json"
    _write_json(output, dict(meta=metadata, summary=summary, rows=per_period,
                             external_step_hashes=result.get("external_step_hashes"), trace_hash=result.get("trace_hash")))
    return output


def _csv(path, records):
    if records:
        with path.open("w", newline="", encoding="utf-8") as out:
            fields = list(dict.fromkeys(key for record in records for key in record))
            writer = csv.DictWriter(out, fieldnames=fields)
            writer.writeheader()
            writer.writerows(records)


def build_report(root):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    root = Path(root)
    records = [json.loads(path.read_text(encoding="utf-8")) for path in sorted((root/"episodes").glob("*/*/*/*.json"))]
    if not records:
        raise ValueError(f"No recorded physical episodes under {root/'episodes'}")
    table = [dict(**r["meta"], **r["summary"]) for r in records]
    _csv(root/"episode_metrics.csv", table)
    _csv(root/"raw_periods.csv", [dict(**r["meta"], **p) for r in records for p in r["rows"]])
    groups = defaultdict(list)
    for r in records:
        m = r["meta"]
        groups[(m["arm"], m["seed"], m["phase"])].append(r)
    figures = root/"figures"
    figures.mkdir(exist_ok=True)
    for (arm, seed, phase), series in groups.items():
        ordered = sorted(series, key=lambda r: (r["meta"]["checkpoint_gs"], r["meta"]["run"]))
        target = figures / str(arm) / str(seed) / phase
        target.mkdir(parents=True, exist_ok=True)
        if phase == "training":
            bundles = [("training", ordered)]
        else:
            bundles = [(r["meta"]["run"], [r]) for r in ordered]
        for name, bundle in bundles:
            fig, axes = plt.subplots(2, 1, sharex=True, figsize=(9, 5.8), constrained_layout=True)
            for j, r in enumerate(bundle):
                points = r["rows"]
                x = [p["training_gs"] if phase == "training" else p["period"] for p in points]
                for ax, field, label, color in [(axes[0], "raw_reward", "Raw reward", "#2a5599"),
                    (axes[1], "penalized_e2e_ms", "Penalized E2E", "#b3461b"),
                    (axes[1], "completed_e2e_ms", "Completed E2E", "#22795e")]:
                    ax.plot(x, [p[field] for p in points], color=color, marker=".", linewidth=0.85,
                            markersize=2.5, label=label if j == 0 else None)
            axes[0].set_ylabel("Raw reward")
            axes[1].set_ylabel("E2E (ms)")
            axes[1].set_xlabel("Training GS" if phase == "training" else "Independent evaluation period")
            axes[1].legend()
            for ax in axes:
                ax.grid(axis="y", alpha=.23)
            fig.suptitle(f"{arm} | {seed} | {phase}" + (f" | {name}" if phase != "training" else ""))
            fig.savefig(target/f"{name}.png", dpi=150)
            plt.close(fig)
    # Compare checkpoint trends only within the same independent demand trace and
    # evaluation horizon. Training traces are intrinsically separate episodes.
    traces = defaultdict(list)
    for record in records:
        meta = record["meta"]
        hashes = record.get("external_step_hashes")
        if meta["phase"] == "training" or not hashes:
            continue
        key = (meta["arm"], meta["seed"], meta["phase"], meta["policy"], meta["case_id"], tuple(hashes))
        traces[key].append(record)
    comparisons = []
    for (arm, seed, phase, policy, case_id, _), series in traces.items():
        runs = sorted(series, key=lambda x: x["meta"]["checkpoint_gs"])
        xs = [r["meta"]["checkpoint_gs"] for r in runs]
        if len(set(xs)) < 2:
            continue
        if len(set(xs)) != len(xs):
            continue  # Distinct replications at a checkpoint are not one trajectory.
        first, last = runs[0]["summary"], runs[-1]["summary"]
        compare = dict(arm=arm, seed=seed, phase=phase, policy=policy, case_id=case_id,
                       first_gs=xs[0], last_gs=xs[-1], periods=last["periods"])
        for field in ("reward_mean", "penalized_e2e_ms", "completed_e2e_ms", "total_cost",
                      "censored", "terminal_backlog", "worst_reward"):
            a, b = first[field], last[field]
            compare[field + "_first"] = a
            compare[field + "_last"] = b
            compare[field + "_change"] = b - a if a is not None and b is not None else None
        comparisons.append(compare)
        fig, axes = plt.subplots(2, 1, sharex=True, figsize=(8, 5.2), constrained_layout=True)
        for ax, field, label, color in [
            (axes[0], "reward_mean", "Mean raw reward", "#2a5599"),
            (axes[1], "penalized_e2e_ms", "Penalized E2E", "#b3461b"),
            (axes[1], "completed_e2e_ms", "Completed E2E", "#22795e"),
        ]:
            ax.plot(xs, [r["summary"][field] for r in runs], "o-", ms=4.5, color=color, label=label)
            ax.grid(axis="y", alpha=.23)
        axes[0].set_ylabel("Mean raw reward")
        axes[1].set_ylabel("Request-weighted E2E (ms)")
        axes[1].set_xlabel("Frozen checkpoint (training GS)")
        axes[1].legend()
        fig.suptitle(f"{arm} | {seed} | {phase} | {case_id} | {policy}")
        # Case IDs are input data. Use an internal index for the file name.
        folder = figures / str(arm) / str(seed) / phase
        fig.savefig(folder/f"checkpoints_{len(comparisons)}.png", dpi=150)
        plt.close(fig)
    _csv(root/"paired_checkpoint_changes.csv", comparisons)
    return table


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    build_report(parser.parse_args().root)
