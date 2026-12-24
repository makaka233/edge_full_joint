"""Read saved REBUILD159 evidence and draw raw, uncensored-by-selection trends.

Run from the project root: python -B research/REBUILD159/analyze.py --run PATH
No model is loaded and no simulator is imported or advanced.
"""
import argparse
from collections import Counter, defaultdict
import hashlib
import json
import math
from pathlib import Path
import re

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

TAG = re.compile(r"^(\d+)-(train|dev|test)(?:-(\d+))?$")
INTERPRETATION = (
    "All saved episodes, including risk stops and unfinished requests, enter population accounting. "
    "Observed residence is completed delay plus unfinished age; a window or risk-stop A/N is not "
    "naturally settled full-population end-to-end latency. Completed-request means exclude unfinished "
    "requests by definition and are displayed with pending counts. No smoothing, best-checkpoint "
    "selection or success-only filtering is performed."
)
QUALITY = "Descriptive proxy only: status window/settled and observed residence per arrival < 1 s."
POSITION = (
    "Matched model seed, scenario, draw and period across adjacent development checkpoints. "
    "moved=(Hamming-sum_i abs(delta K_i))/2 counts paired removal/addition choices after count changes "
    "are removed. This is a structural diagnostic, not a causal performance contribution. Later "
    "periods can have different queues and observations because previous deployments differ. "
    "Missing pairs due to early termination remain explicitly counted."
)


def mean(values):
    values = [float(v) for v in values if v is not None and math.isfinite(float(v))]
    return float(np.mean(values)) if values else None


def ratio(a, b):
    return float(a/b) if b else None


def decode(packed):
    raw = np.frombuffer(bytes.fromhex(packed), dtype=np.uint8)
    if raw.size != 88:
        raise ValueError("saved deployment does not contain exactly 704 bits")
    return np.unpackbits(raw).reshape(22, 32).astype(np.int64)


def final_report(row):
    steps = row.get("steps", [])
    if steps:
        report = steps[-1]["report"]
        a, c, p = (int(report[k]) for k in ("arrived", "completed", "pending"))
        delay, age = float(report["delay"]), float(report["age"])
    else:
        a = int(row.get("arrivals", 0))
        c = int(row.get("completed", 0))
        p = int(row.get("pending", a-c))
        delay = float(row.get("delay") or 0.)
        age = float(row.get("area", delay))-delay
    area = delay+age
    if a != c+p or min(a, c, p, delay, age) < 0 or not math.isfinite(area):
        raise ValueError("invalid saved request accounting")
    if "area" in row and not math.isclose(float(row["area"]), area, rel_tol=1e-8, abs_tol=1e-5):
        raise ValueError("saved row area differs from final completed delay plus unfinished age")
    return dict(arrivals=a, completed=c, pending=p, delay=delay, age=age, area=area)


def summarize(rows):
    totals = dict.fromkeys(("arrivals", "completed", "pending", "delay", "age", "area"), 0)
    statuses = Counter()
    residence, completed_mean, costs, rewards, severe, quality = [], [], [], [], [], []
    copies, locations, solver_times, gaps, relative_gaps, optimal = [], [], [], [], [], []
    scenes = []
    calls = solver_calls = 0
    for row in rows:
        report = final_report(row)
        status = row.get("status", "unknown")
        statuses[status] += 1
        for key in totals:
            totals[key] += report[key]
        r = ratio(report["area"], report["arrivals"])
        d = ratio(report["delay"], report["completed"])
        residence.append(r)
        completed_mean.append(d)
        severe.append(bool(row.get("severe", status == "risk" or (r is not None and r >= 10))))
        quality.append(status in ("window", "settled") and r is not None and r < 1)
        cost = row.get("cost")
        costs.append(cost)
        rewards.append(row.get("return", None if cost is None else -float(cost)))
        steps = row.get("steps", [])
        calls += int(row.get("calls", len(steps)))
        own_solver = 0
        for step in steps:
            if "copies" in step:
                counts = np.asarray(step["copies"], dtype=np.int64)
                if counts.shape != (22,) or (counts < 1).any():
                    raise ValueError("invalid saved stage counts")
                copies.append(counts)
                if "packed" in step:
                    matrix = decode(step["packed"])
                    if not np.array_equal(matrix.sum(1), counts):
                        raise ValueError("saved stage counts disagree with saved matrix")
                    locations.append(matrix)
            meta = step.get("solver")
            if meta:
                own_solver += int(meta.get("solver", {}).get("calls", 1))
                solver_times.append(meta.get("elapsed_seconds", meta.get("solver_wall_seconds")))
                gaps.append(meta.get("gap"))
                relative_gaps.append(meta.get("relative_gap"))
                optimal.append(bool(meta.get("optimal", False)))
        solver_calls += int(row.get("solver_calls", own_solver))
        scenes.append(dict(scene=row.get("seed"), draw=row.get("draw", row.get("rep", 0)),
                           status=status, observed_residence_per_arrival_s=r,
                           completed_requests_mean_s=d, **report))
    n = len(rows)
    all_settled = bool(n and statuses["settled"] == n)
    count_array = np.stack(copies) if copies else None
    return dict(
        episodes=n, outcomes=dict(statuses), calls=calls, solver_calls=solver_calls,
        observed_arrivals=totals["arrivals"], observed_completions=totals["completed"],
        pending=totals["pending"], completed_delay_seconds=totals["delay"],
        unfinished_age_seconds=totals["age"], observed_residence_seconds=totals["area"],
        observed_residence_per_arrival_s=ratio(totals["area"], totals["arrivals"]),
        scene_mean_observed_residence_s=mean(residence),
        scene_median_observed_residence_s=float(np.median([r for r in residence if r is not None])) if any(r is not None for r in residence) else None,
        completed_requests_mean_s=ratio(totals["delay"], totals["completed"]),
        scene_mean_completed_requests_s=mean(completed_mean),
        zero_arrival_scenes=sum(v is None for v in residence),
        zero_completion_scenes=sum(v is None for v in completed_mean),
        all_episodes_naturally_settled=all_settled,
        full_population_end_to_end_mean_s=ratio(totals["area"], totals["arrivals"]) if all_settled else None,
        request_latency_quantiles_s=None,
        quantiles_unavailable_reason="Request-level observations are not present in saved aggregate reports.",
        protected_stop_fraction=ratio(statuses["risk"], n), severe_fraction=mean(severe),
        severe_definition="Saved severe flag; when absent, risk stop or observed residence per arrival >= 10 s.",
        quality_fraction=mean(quality), quality_definition=QUALITY,
        mean_copies=float(count_array.sum(1).mean()) if copies else None,
        mean_single_stages=float((count_array == 1).sum(1).mean()) if copies else None,
        mean_per_stage_copies=count_array.mean(0).tolist() if copies else None,
        per_stage_single_fraction=(count_array == 1).mean(0).tolist() if copies else None,
        placement_selection_frequency=np.mean(locations, axis=0).tolist() if locations else None,
        saved_deployments=len(copies), mean_episode_cost=mean(costs), mean_episode_reward=mean(rewards),
        missing_cost_episodes=sum(v is None for v in costs),
        solver_mean_seconds=mean(solver_times), solver_mean_gap_integer=mean(gaps),
        solver_mean_relative_gap=mean(relative_gaps), solver_optimal_fraction=mean(optimal),
        scenes=scenes, interpretation=INTERPRETATION)


def movements(records):
    by_seed = defaultdict(list)
    for record in records:
        if record["kind"] == "dev" and record.get("rows"):
            by_seed[record["model_seed"]].append(record)
    result = []
    for seed, sequence in by_seed.items():
        sequence.sort(key=lambda r: r["update"])
        for previous, current in zip(sequence, sequence[1:]):
            def matrices(record):
                saved = {}
                for row in record["rows"]:
                    for j, step in enumerate(row.get("steps", [])):
                        if "packed" not in step or step.get("latent_decision") is False:
                            continue
                        key = (row.get("seed"), row.get("draw", row.get("rep", 0)), step.get("period", j))
                        if key in saved:
                            raise ValueError("duplicate development scene/draw/period")
                        saved[key] = decode(step["packed"])
                return saved
            left, right = matrices(previous), matrices(current)
            common = sorted(left.keys() & right.keys())
            paired = []
            for key in common:
                a, b = left[key], right[key]
                hamming = int(np.count_nonzero(a != b))
                quantity = int(np.abs(b.sum(1)-a.sum(1)).sum())
                if (hamming-quantity) < 0 or (hamming-quantity) % 2:
                    raise ArithmeticError("invalid quantity-independent move decomposition")
                paired.append(dict(scene=key[0], draw=key[1], period=key[2], hamming=hamming,
                                   quantity_l1_change=quantity, moved=(hamming-quantity)//2,
                                   total_copy_change=int(b.sum()-a.sum())))
            result.append(dict(model_seed=seed, from_update=previous["update"], update=current["update"],
                               paired_decisions=len(common), previous_only=len(left.keys()-right.keys()),
                               current_only=len(right.keys()-left.keys()),
                               mean_hamming=mean([p["hamming"] for p in paired]),
                               mean_quantity_l1_change=mean([p["quantity_l1_change"] for p in paired]),
                               mean_moved=mean([p["moved"] for p in paired]), pairs=paired))
    return result


def load_run(run):
    warnings, sources, records, partials, ignored_partials = [], [], {}, {}, []
    def read(path):
        try:
            raw = path.read_bytes()
            obj = json.loads(raw)
        except (OSError, json.JSONDecodeError) as exc:
            warnings.append(f"Unreadable/incomplete file {path.name}: {exc}")
            return None
        sources.append(dict(path=path.name, sha256=hashlib.sha256(raw).hexdigest(), bytes=len(raw)))
        return obj
    status = read(run/"status.json") if (run/"status.json").exists() else {}
    for path in sorted(run.glob("*.json")):
        match = TAG.match(path.stem)
        if not match:
            continue
        obj = read(path)
        if not isinstance(obj, dict):
            continue
        model_seed, kind, update = match.groups()
        rows = obj.get("rows", [])
        metrics = summarize(rows) if rows else dict(obj.get("metrics", {}))
        records[path.stem] = dict(tag=path.stem, model_seed=int(model_seed), kind=kind,
                                 update=int(update) if update is not None else None,
                                 rows=rows, metrics=metrics, learning=obj.get("learning") or {},
                                 raw_population_available=bool(rows), source=path.name)
    # Final raw population files take precedence. A completed partial is the
    # same rollout, not an additional evaluation or an additional native call.
    for path in sorted(run.glob("*-partial.json")):
        tag = path.stem[:-len("-partial")]
        match = TAG.match(tag)
        if not match:
            continue
        obj = read(path)
        if not isinstance(obj, dict):
            continue
        if tag in records and records[tag]["raw_population_available"]:
            ignored_partials.append(dict(tag=tag, source=path.name, phase=obj.get("phase"),
                                         complete=bool(obj.get("complete", False)),
                                         final_source=records[tag]["source"],
                                         reason="Final raw population exists; partial is not counted again."))
            continue
        seed, kind, update = match.groups()
        rows = obj.get("rows", [])
        metrics = summarize(rows) if rows else None
        if metrics is not None:
            # An unfinished rollout initially labels active rows 'window'.
            # That provisional label cannot establish a completed good window.
            metrics["quality_fraction"] = None
            metrics["quality_definition"] = "Unavailable: no final population record for this rollout."
            metrics["outcome_scope"] = "Observed prefix only; nonterminal row outcome labels may be provisional."
        interface_failure = obj.get("phase") == "solver_failure" or any(
            row.get("termination_reason") == "solver_failure_no_action" for row in rows)
        partials[tag] = dict(tag=tag, model_seed=int(seed), kind=kind,
                             update=int(update) if update is not None else None,
                             phase=obj.get("phase"), complete=bool(obj.get("complete", False)),
                             interface_failure=interface_failure, error=obj.get("error"),
                             solver_failure_evidence=obj.get("evidence"), rows=rows, metrics=metrics,
                             row_termination_reasons=[dict(scene=row.get("seed"),
                                                           reason=row.get("termination_reason"))
                                                      for row in rows if row.get("termination_reason")],
                             source=path.name, included_in_training_trend=False,
                             final_record_missing=True)
        # If a final file contained aggregates but no raw rows, keep its
        # metadata without counting a second population of the same tag.
        if tag in records:
            partials[tag]["saved_final_metrics_without_rows"] = records.pop(tag)["metrics"]
        warnings.append(f"{tag}: only partial raw evidence is available; retained separately from final trends")
    metrics_path = run/"metrics.jsonl"
    if metrics_path.exists():
        raw = metrics_path.read_bytes()
        sources.append(dict(path=metrics_path.name, sha256=hashlib.sha256(raw).hexdigest(), bytes=len(raw)))
        for line_no, line in enumerate(raw.decode("utf-8").splitlines(), 1):
            try:
                metric = json.loads(line)
            except json.JSONDecodeError:
                warnings.append(f"Incomplete metrics.jsonl line {line_no}; retained complete records only")
                continue
            tag = metric.get("tag", "")
            match = TAG.match(tag)
            if tag in partials:
                partials[tag]["saved_metrics_jsonl"] = metric
                continue
            if match and tag not in records:
                seed, kind, update = match.groups()
                records[tag] = dict(tag=tag, model_seed=int(seed), kind=kind,
                                    update=int(update) if update else None, rows=[], metrics=metric,
                                    learning={}, raw_population_available=False, source="metrics.jsonl")
                warnings.append(f"{tag}: raw population JSON unavailable; using saved aggregate metrics")
    probe_rows = []
    if not records and not partials:
        if (run/"results.json").exists():
            obj = read(run/"results.json")
            probe_rows = (obj or {}).get("rows", [])
        else:
            for path in sorted(run.glob("*.json")):
                if path.name.endswith("-progress.json") or path.name in ("status.json", "analysis.json", "probe-analysis.json"):
                    continue
                obj = read(path)
                if isinstance(obj, dict) and "mode" in obj and "steps" in obj and "status" in obj:
                    probe_rows.append(obj)
    return (status or {}, list(records.values()), probe_rows, list(partials.values()),
            ignored_partials, warnings, sources)


def evidence_overview(status, records, probes, partials):
    """Separate executed-prefix evidence, missing evidence and interface errors."""
    final_rows = [row for record in records for row in record.get("rows", [])]
    partial_rows = [row for partial in partials for row in partial.get("rows", [])]
    all_rows = final_rows+partial_rows+probes
    saved_calls = sum(int(row.get("calls", len(row.get("steps", [])))) for row in all_rows)
    reported_calls = status.get("calls")
    unmatched = max(0, int(reported_calls)-saved_calls) if reported_calls is not None else None
    native_risks = sum(row.get("status") == "risk" for row in all_rows)
    interface_tags = [p["tag"] for p in partials if p["interface_failure"]]
    error = str(status.get("error", ""))
    status_solver_error = bool(error and any(word in error.lower() for word in ("solver", "cp-sat")))
    accounting = summarize(all_rows) if all_rows else None
    if accounting is not None and partials:
        accounting["quality_fraction"] = None
        accounting["quality_definition"] = "Unavailable for combined prefixes: unfinished rollouts are present."
        accounting["outcome_scope"] = "All available final and partial request evidence; partial labels may be provisional."
    missing_metrics = []
    missing_raw = [r["tag"] for r in records if not r.get("raw_population_available")]
    if unmatched or reported_calls is None or missing_raw:
        missing_metrics = ["outcomes_of_calls_without_rows", "arrivals_of_calls_without_rows",
                           "completed_delays_of_calls_without_rows", "unfinished_ages_of_calls_without_rows",
                           "pending_requests_of_calls_without_rows", "whole_run_native_risk_fraction",
                           "whole_run_observed_residence_per_arrival_s", "whole_run_quality_fraction"]
    return dict(
        reported_native_calls=reported_calls,
        native_calls_with_saved_row_evidence=saved_calls,
        reported_native_calls_without_row_evidence=unmatched,
        evidence_complete_relative_to_reported_calls=(unmatched == 0 and not missing_raw) if reported_calls is not None else None,
        records_without_raw_rows=missing_raw,
        completed_policy_update_records=sum(r["kind"] == "train" and bool(r.get("learning")) for r in records),
        recorded_current_update=status.get("current", {}).get("update"),
        partial_rollouts=len(partials), interface_failure_partial_tags=interface_tags,
        status_reports_solver_failure=status_solver_error,
        known_interface_failure_events_lower_bound=max(len(interface_tags), int(status_solver_error)),
        native_risk_episodes_in_saved_evidence=native_risks,
        observed_request_accounting=accounting,
        missing_evidence_metrics={name: None for name in missing_metrics},
        status_error=status.get("error"),
        call_accounting_note=(
            "status.calls is preserved as reported and is never replaced by zero when rows are missing. "
            "Saved-row calls count only recoverable observations. In a running process, reservations "
            "can include in-flight calls. A stopped run with unmatched calls has missing request evidence; "
            "outcomes and latency are unknown and are not reconstructed. Solver/interface failure is "
            "reported separately and is never relabeled as a native protection stop."))


def line(ax, rows, field, label, style="-", *, location="metrics"):
    valid = [(r["update"], r.get(location, {}).get(field)) for r in rows
             if r.get("update") is not None and r.get(location, {}).get(field) is not None]
    if valid:
        x, y = zip(*sorted(valid))
        ax.plot(x, y, style, marker="o", markersize=3, linewidth=1.1, label=label)


def finish(fig, axes, path, title):
    fig.suptitle(title, fontsize=12)
    for ax in np.asarray(axes).flat:
        ax.grid(alpha=.22)
        if ax.get_legend_handles_labels()[0]:
            ax.legend(fontsize=7, loc="best")
        elif not ax.has_data():
            ax.text(.5, .5, "No completed saved observations", ha="center", va="center", transform=ax.transAxes)
        ax.set_xlabel(ax.get_xlabel() or "Training update")
    fig.tight_layout(rect=(0, 0, 1, .96))
    fig.savefig(path, dpi=160, facecolor="white")
    plt.close(fig)


def training_figures(run, records, move_rows):
    folder = run/"figures"
    folder.mkdir(exist_ok=True)
    by_seed = defaultdict(list)
    for record in records:
        by_seed[record["model_seed"]].append(record)
    fig, ax = plt.subplots(figsize=(9, 4))
    for seed, rows in sorted(by_seed.items()):
        line(ax, [r for r in rows if r["kind"] == "train"], "return_mean", str(seed), location="learning")
    ax.set_ylabel("Mean negative cost")
    finish(fig, [ax], folder/"train-reward.png", "Raw train reward (-cost), decision-weighted; no smoothing")
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    for seed, rows in sorted(by_seed.items()):
        train = [r for r in rows if r["kind"] == "train"]
        line(axes[0], train, "observed_residence_per_arrival_s", f"{seed} request-weighted")
        line(axes[0], train, "scene_mean_observed_residence_s", f"{seed} scene mean", "--")
        line(axes[1], train, "completed_requests_mean_s", f"{seed} request-weighted")
        line(axes[1], train, "scene_mean_completed_requests_s", f"{seed} scene mean", "--")
    axes[0].set_title("Observed residence / arrived requests")
    axes[1].set_title("Completed requests only; unfinished remain in accounting")
    for ax in axes:
        ax.set_ylabel("Seconds")
    finish(fig, axes, folder/"train-residence.png", "All train scenes including risk stops; censored windows, not full E2E")
    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    for seed, rows in sorted(by_seed.items()):
        dev = [r for r in rows if r["kind"] == "dev"]
        line(axes[0, 0], dev, "observed_residence_per_arrival_s", f"{seed} request-weighted")
        line(axes[0, 0], dev, "scene_mean_observed_residence_s", f"{seed} scene mean", "--")
        scene_values = defaultdict(list)
        for record in dev:
            for scene in record["metrics"].get("scenes", []):
                scene_values[(scene["scene"], scene["draw"])].append(
                    dict(update=record["update"], metrics=scene))
        for (scene, draw), points in sorted(scene_values.items()):
            line(axes[0, 1], points, "observed_residence_per_arrival_s", f"{seed}:{scene}:{draw}")
        line(axes[1, 0], dev, "protected_stop_fraction", f"{seed} protected stop")
        line(axes[1, 0], dev, "quality_fraction", f"{seed} <1s window proxy", "--")
        line(axes[1, 1], dev, "pending", f"{seed} unfinished")
    axes[0, 0].set_title("Fixed development population: aggregate observed residence")
    axes[0, 1].set_title("Each fixed scene/draw: observed residence")
    axes[1, 0].set_title("Reliability and descriptive quality proxy")
    axes[1, 1].set_title("Unfinished requests at recorded endpoints")
    axes[0, 0].set_ylabel("Seconds")
    axes[0, 1].set_ylabel("Seconds")
    axes[1, 0].set_ylim(-.03, 1.03)
    finish(fig, axes, folder/"development.png", "Fixed development scenes; all outcomes retained, censored-window metrics")
    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    for seed, rows in sorted(by_seed.items()):
        for kind, style in (("train", "-"), ("dev", "--")):
            subset = [r for r in rows if r["kind"] == kind]
            line(axes[0, 0], subset, "mean_copies", f"{seed} {kind}", style)
            line(axes[0, 1], subset, "mean_single_stages", f"{seed} {kind}", style)
            line(axes[1, 0], subset, "protected_stop_fraction", f"{seed} {kind} risk", style)
            line(axes[1, 0], subset, "severe_fraction", f"{seed} {kind} severe", ":")
            line(axes[1, 1], subset, "quality_fraction", f"{seed} {kind} <1s proxy", style)
    for ax, title in zip(axes.flat, ("Mean copies per decision", "Mean single-copy stages per decision", "Protected-stop / severe fractions", "Window/settled A/N < 1s: descriptive proxy")):
        ax.set_title(title)
    axes[1, 0].set_ylim(-.03, 1.03)
    axes[1, 1].set_ylim(-.03, 1.03)
    finish(fig, axes, folder/"copies-and-reliability.png", "Raw deployment counts and all-episode proportions")
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    for seed in sorted(by_seed):
        points = [dict(update=r["update"], metrics=r) for r in move_rows if r["model_seed"] == seed]
        line(axes[0], points, "mean_moved", str(seed))
        line(axes[1], points, "mean_quantity_l1_change", str(seed))
    axes[0].set_title("Mean paired relocations: (Hamming - count L1)/2")
    axes[1].set_title("Mean stage-count L1 change (separate quantity term)")
    finish(fig, axes, folder/"position-count-decomposition.png", "Adjacent dev checkpoints, matched scene/period; structural, not causal")
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    for seed, rows in sorted(by_seed.items()):
        for kind, style in (("train", "-"), ("dev", "--")):
            subset = [r for r in rows if r["kind"] == kind]
            line(axes[0], subset, "solver_mean_seconds", f"{seed} {kind}", style)
            line(axes[1], subset, "solver_mean_relative_gap", f"{seed} {kind}", style)
    axes[0].set_title("Mean solver wall time (seconds)")
    axes[1].set_title("Mean reported relative optimality gap")
    finish(fig, axes, folder/"solver.png", "Solver execution diagnostics; feasible does not mean optimal")


def probe_analysis(run, rows):
    modes = sorted({r["mode"] for r in rows})
    groups = {mode: summarize([r for r in rows if r["mode"] == mode]) for mode in modes}
    result = dict(kind="fixed-policy physical probe", modes=groups, interpretation=INTERPRETATION,
                  inference="No reinforcement learning or final reliability conclusion follows from this probe.")
    folder = run/"figures"
    folder.mkdir(exist_ok=True)
    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    for mode in modes:
        subset = [r for r in rows if r["mode"] == mode]
        for row in subset:
            last_area = last_arrivals = 0
            x, observed, pending, copies = [], [], [], []
            for period, step in enumerate(row.get("steps", []), 1):
                report = step["report"]
                area = report["delay"]+report["age"]
                x.append(period)
                observed.append(ratio(area-last_area, report["arrived"]-last_arrivals))
                pending.append(report["pending"])
                copies.append(sum(step.get("copies", [])))
                last_area, last_arrivals = area, report["arrived"]
            label = f"{mode}:{row['seed']}"
            axes[0, 0].plot(x, observed, marker="o", markersize=3, label=label)
            axes[0, 1].plot(x, pending, marker="o", markersize=3, label=label)
            axes[1, 0].plot(x, copies, marker="o", markersize=3, label=label)
    axes[0, 0].set_title("Period residence increment / period arrivals (not cohort E2E)")
    axes[0, 0].set_yscale("log")
    axes[0, 0].set_ylabel("Seconds; logarithmic axis")
    axes[0, 1].set_title("Unfinished requests at each period end")
    axes[1, 0].set_title("Copies in the one submitted matrix")
    for ax in (axes[0, 0], axes[0, 1], axes[1, 0]):
        ax.set_xlabel("Observed decision period")
    xpos = np.arange(len(modes))
    axes[1, 1].bar(xpos-.18, [groups[m]["observed_residence_per_arrival_s"] for m in modes], .36, label="request-weighted")
    axes[1, 1].bar(xpos+.18, [groups[m]["scene_mean_observed_residence_s"] for m in modes], .36, label="scene mean")
    axes[1, 1].set_xticks(xpos, modes)
    axes[1, 1].set_ylabel("Seconds; logarithmic axis")
    axes[1, 1].set_yscale("log")
    axes[1, 1].set_xlabel("Fixed probe policy")
    axes[1, 1].set_title("Whole-window observed residence; all scenes")
    finish(fig, axes, folder/"probe.png", "Physical probe, no training: observed residence in censored windows")
    (run/"probe-analysis.json").write_text(json.dumps(result, indent=2, allow_nan=False)+"\n", encoding="utf-8")
    return result


def partial_figure(run, partials):
    folder = run/"figures"
    folder.mkdir(exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    for partial in partials:
        for row in partial["rows"]:
            steps = row.get("steps", [])
            if not steps:
                continue
            reports = [step["report"] for step in steps]
            times = [r["time"]/3600 for r in reports]
            residence = [ratio(r["delay"]+r["age"], r["arrived"]) for r in reports]
            label = f"{partial['tag']}:{row.get('seed')} ({partial['phase']})"
            axes[0].plot(times, residence, marker="o", markersize=3, label=label)
            axes[1].plot(times, [r["pending"] for r in reports], marker="o", markersize=3, label=label)
    axes[0].set_title("Observed residence / arrivals in saved prefix")
    axes[0].set_ylabel("Seconds; not full E2E")
    axes[1].set_title("Unfinished requests in saved prefix")
    for ax in axes:
        ax.set_xlabel("Observed simulated hours")
    finish(fig, axes, folder/"partial-prefixes.png", "Partial rollouts retained separately; solver failure is not native risk")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    args = parser.parse_args()
    run = args.run.resolve()
    if not run.is_dir():
        parser.error("--run must be an existing results directory")
    status, records, probes, partials, ignored_partials, warnings, sources = load_run(run)
    moved = movements(records)
    coverage = evidence_overview(status, records, probes, partials)
    if coverage["reported_native_calls_without_row_evidence"]:
        warnings.append(f"{coverage['reported_native_calls_without_row_evidence']} reported native calls have no saved row evidence; their request outcomes are unknown")
    result = dict(schema="REBUILD159-analysis-v2", run=str(run), run_state=status.get("state"),
                  execution_commit=status.get("version", {}).get("commit"),
                  status_reported_calls=status.get("calls"),
                  observed_saved_calls=coverage["native_calls_with_saved_row_evidence"],
                  evidence_coverage=coverage,
                  interpretation=INTERPRETATION, quality_definition=QUALITY,
                  position_interpretation=POSITION, records=[{k: v for k, v in r.items() if k != "rows"} for r in records],
                  partial_records=[{k: v for k, v in p.items() if k != "rows"} for p in partials],
                  ignored_duplicate_partials=ignored_partials,
                  development_position_changes=moved, warnings=warnings, sources=sources)
    if records:
        training_figures(run, records, moved)
    if probes:
        result["probe"] = probe_analysis(run, probes)
    if partials:
        partial_figure(run, partials)
    if not records and not probes and not partials:
        warnings.append("No saved request rows are available. This does not mean zero native calls or zero failures.")
    (run/"analysis.json").write_text(json.dumps(result, indent=2, allow_nan=False)+"\n", encoding="utf-8")
    print(json.dumps(dict(analysis=str(run/"analysis.json"), training_records=len(records),
                          probe_episodes=len(probes), partial_records=len(partials),
                          reported_calls=status.get("calls"), saved_row_calls=result["observed_saved_calls"],
                          calls_without_row_evidence=coverage["reported_native_calls_without_row_evidence"],
                          warnings=warnings)))


if __name__ == "__main__":
    main()
