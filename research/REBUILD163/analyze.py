"""Read-only REBUILD163 analysis: raw points, all outcomes, no model loading.

Usage: python -B research/REBUILD163/analyze.py --run runs/results/REBUILD163/run-...
The output is confined to that run's ``analysis`` directory.  A protected or
unfinished trajectory has no true all-request end-to-end latency estimate.
"""
import argparse
from collections import Counter, defaultdict
import csv
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import re

import numpy as np


ROOT = Path(__file__).resolve().parents[2]
RESULTS = ROOT / "runs/results/REBUILD163"
TAG = re.compile(r"(?P<seed>\d+)-(?P<label>train|development|test)-"
                 r"(?P<update>\d+)-(?P<scene>\d+)"
                 r"(?:-(?P<group>pair|count|position)(?:-(?P<arm>[01]))?)?")
GROUP_ORDER = {"pair": 0, "count": 1, "position": 2}
COLORS = {"training": "#777777", "development": "#1768ac", "test": "#168558"}


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def jsonl(path, notices):
    if not path.exists():
        return []
    content = path.read_text(encoding="utf-8")
    result = []
    lines = content.splitlines()
    for index, line in enumerate(lines):
        if not line.strip():
            continue
        try:
            result.append(json.loads(line))
        except json.JSONDecodeError:
            if index == len(lines) - 1 and not content.endswith("\n"):
                notices.append(f"Ignored an incomplete final write in {path.name}.")
            else:
                raise
    return result


def tag_fields(tag):
    match = TAG.fullmatch(tag)
    if match is None:
        raise ValueError("unrecognized trajectory identity: " + tag)
    row = match.groupdict()
    for name in ("seed", "update", "scene"):
        row[name] = int(row[name])
    row["population"] = ("probe" if row["group"] else
                         "training" if row["label"] == "train" else row["label"])
    row["policy_update"] = row["update"] - int(row["label"] == "train")
    return row


def finite(value):
    return value is not None and math.isfinite(float(value))


def ratio(numerator, denominator):
    return float(numerator / denominator) if denominator else None


def write_csv(path, rows):
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with path.open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow({key: json.dumps(value, ensure_ascii=False)
                             if isinstance(value, (dict, list)) else value
                             for key, value in row.items()})


def matrix_statistics(run, notices):
    """Count every submitted matrix, including calls ending in protection."""
    calls, summaries, occupancy = [], {}, defaultdict(list)
    groups = defaultdict(list)
    for path in sorted((run / "trajectories").glob("*.choices.jsonl")):
        tag = path.name.removesuffix(".choices.jsonl")
        identity = tag_fields(tag)
        executed = {row["period"] for row in jsonl(path.parent / (tag + ".steps.jsonl"), notices)}
        for row in jsonl(path, notices):
            counts = np.asarray(row["counts"], dtype=np.int64)
            if counts.shape != (22,) or np.any(counts < 1) or counts.sum() != row["total"]:
                raise ValueError("invalid submitted-matrix count record: " + tag)
            item = dict(tag=tag, **identity, period=row["period"], total=row["total"],
                        singleton_stages=int((counts == 1).sum()), counts=counts.tolist(),
                        physical_step_recorded=row["period"] in executed)
            calls.append(item)
            if item["physical_step_recorded"]:
                groups[(identity["seed"], identity["update"], identity["population"])].append(item)
    for key, rows in groups.items():
        values = [row["total"] for row in rows]
        summaries[key] = dict(calls=len(rows), copies_mean=float(np.mean(values)),
                             copies_min=min(values), copies_max=max(values),
                             singleton_stages_mean=float(np.mean([r["singleton_stages"] for r in rows])))
    for path in sorted((run / "trajectories").glob("*.steps.jsonl")):
        identity = tag_fields(path.name.removesuffix(".steps.jsonl"))
        if identity["population"] != "development":
            continue
        for row in jsonl(path, notices):
            if "packed" not in row:
                continue
            bits = np.unpackbits(np.frombuffer(bytes.fromhex(row["packed"]), dtype=np.uint8))
            if len(bits) != 704:
                raise ValueError("invalid deployment length in " + path.name)
            occupancy[(identity["seed"], identity["update"])].append(bits.reshape(22, 32))
    return calls, summaries, occupancy


def pair_statistics(run):
    pairs, grouped = [], defaultdict(list)
    for path in sorted((run / "pairs").glob("*.json")):
        raw = read_json(path)
        identity = tag_fields(path.stem)
        signal = raw["signal"]
        if raw["same_first_matrix"] and signal["delta_g"] != 0:
            raise ValueError("identical submitted matrices changed their common-random continuation: " + path.name)
        current, future = raw["current_period_observed_delta_s"], raw["later_observed_delta_s"]
        row = dict(pair_file=path.name, **identity, kind=raw["kind"], period=raw["period"],
                   same_first_matrix=raw["same_first_matrix"], same_counts=raw["same_counts"],
                   pure_current_position=raw["pure_current_position"],
                   current_period_observed_delta_s=current, later_observed_delta_s=future,
                   observed_future_absolute_share=ratio(abs(future), abs(current) + abs(future)),
                   **signal)
        row["desired_log_ratio_change"] = -signal["eta_delta_g"]
        row["actual_log_ratio_change"] = None
        row["actual_over_desired"] = None
        row["flow_log_ratio_change"] = None
        row["actor_only_log_ratio_change"] = None
        row["fit_pair_available"] = False
        pairs.append(row)
        grouped[(identity["seed"], identity["update"])].append(row)
    fit_rows, gradient_rows = [], []
    for path in sorted(run.glob("*-update-*.json")):
        update = read_json(path)
        fit = update["fit"]
        key = (update["seed"], update["update"])
        measured = sorted(grouped[key], key=lambda row: (row["scene"], GROUP_ORDER[row["group"]]))
        if len(measured) != len(fit["pairs"]):
            raise ValueError("pair evidence and fitted pairs differ: " + path.name)
        for row, record in zip(measured, fit["pairs"]):
            for name in ("group", "kind", "period"):
                if row[name] != record[name]:
                    raise ValueError("ambiguous pair identity in " + path.name)
            if row["delta_g"] != record["signal"]["delta_g"]:
                raise ValueError("pair signal did not match saved fit: " + path.name)
            actual, desired = record["actual_log_ratio_change"], record["desired_log_ratio_change"]
            row.update(fit_pair_available=True, actual_log_ratio_change=actual,
                       actual_over_desired=ratio(actual, desired),
                       flow_log_ratio_change=record["post_flow_log_ratio"] - record["old_log_ratio"],
                       actor_only_log_ratio_change=record["actor_only_log_ratio_change"],
                       target_direction_improved=record["target_direction_improved"],
                       target_distance_reduced=record["target_distance_reduced"])
            fit_rows.append(dict(seed=key[0], update=key[1], pair_file=row["pair_file"], **record))
        for group, epochs in fit["heads"].items():
            gradient_rows.extend(dict(seed=key[0], update=key[1], group=group, **epoch) for epoch in epochs)
    return pairs, fit_rows, gradient_rows


def curves(events, copy_stats):
    rows, seen = [], set()
    for event in events:
        kind = event["kind"]
        if kind not in COLORS:
            continue
        key = event["seed"], event["update"], kind
        if key in seen:
            raise ValueError("duplicate event: " + str(key))
        seen.add(key)
        metrics = event["metrics"]
        endpoints = event.get("endpoints")
        row = dict(seed=key[0], update=key[1], population=kind,
                   policy_update=key[1] - int(kind == "training"),
                   reward_negative_cost=-metrics["mean_cost"] if metrics["mean_cost"] is not None else None,
                   **metrics, **copy_stats.get(key, {}))
        row["observed_severe_fraction"] = (sum(item["observed_severe"] for item in endpoints) / len(endpoints)
                                            if endpoints else None)
        row["natural_settlement_fraction"] = metrics["outcomes"].get("settled", 0) / metrics["episodes"]
        rows.append(row)
    return sorted(rows, key=lambda row: (row["seed"], row["population"], row["update"]))


def save_plots(output, rows, pairs, gradients, occupancy):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import MaxNLocator

    def scatter_lines(axis, selected, field, label, style="-"):
        for population in COLORS:
            group = [row for row in selected if row["population"] == population]
            if not group:
                continue
            x = [row["policy_update"] for row in group]
            y = [row.get(field) if finite(row.get(field)) else np.nan for row in group]
            axis.plot(x, y, marker="o", linestyle=style, color=COLORS[population],
                      label=population + ": " + label, markersize=4)

    seeds = sorted({row["seed"] for row in rows} | {row["seed"] for row in pairs})
    for seed in seeds:
        selected = [row for row in rows if row["seed"] == seed]
        fig, axes = plt.subplots(3, 2, figsize=(14, 11), constrained_layout=True)
        specifications = [
            [("reward_negative_cost", "-C, failure utility included", "-")],
            [("observed_residence_per_arrival_s", "observed residence/all arrived", "-"),
             ("completed_requests_mean_s", "completed-only mean", ":"),
             ("full_population_end_to_end_mean_s", "true all-request E2E, only if all settled", "--")],
            [("observed_protected_stop_fraction", "protected stop fraction", "-"),
             ("observed_severe_fraction", "severe outcome fraction", ":"),
             ("natural_settlement_fraction", "natural settlement fraction", "--")],
            [("pending", "unfinished requests (sum)", "-")],
            [("copies_mean", "copies per submitted matrix (mean)", "-"),
             ("copies_min", "minimum", ":"), ("copies_max", "maximum", "--")],
            [("singleton_stages_mean", "single-copy stages per matrix (mean)", "-")],
        ]
        titles = ["Reward is negative declared cost, not measured latency", "Measured latency / residence (seconds)",
                  "All trajectory outcomes retained", "Unfinished requests at stopping time", "Replica counts", "Single-copy stages"]
        for axis, fields, title in zip(axes.flat, specifications, titles):
            for field, label, style in fields:
                scatter_lines(axis, selected, field, label, style)
            axis.set_title(title)
            axis.set_xlabel("Policy update (training baselines precede their fit)")
            axis.grid(alpha=.25)
            axis.legend(fontsize=7)
        axes[0, 1].set_yscale("symlog", linthresh=.1)
        axes[1, 1].set_yscale("symlog", linthresh=1)
        axes[0, 1].yaxis.set_major_locator(MaxNLocator(5))
        axes[1, 1].yaxis.set_major_locator(MaxNLocator(5))
        axes[1, 0].set_ylim(-.03, 1.03)
        fig.suptitle(f"REBUILD163 seed {seed}: raw observations, no smoothing; unknown E2E is a gap")
        fig.savefig(output / f"{seed}-performance.png", dpi=160)
        plt.close(fig)

        measured = [row for row in pairs if row["seed"] == seed]
        if measured:
            fig, axes = plt.subplots(2, 3, figsize=(16, 9), constrained_layout=True)
            for group, color in zip(GROUP_ORDER, ("#1768ac", "#cd6b1c", "#168558")):
                values = [row for row in measured if row["group"] == group]
                for settled, marker in ((True, "o"), (False, "x")):
                    part = [row for row in values if row["both_settled"] == settled]
                    axes[0, 0].scatter([r["current_period_observed_delta_s"] for r in part],
                                       [r["later_observed_delta_s"] for r in part], marker=marker,
                                       color=color, alpha=.75, label=group + (" settled" if settled else " censored"))
                fitted = [row for row in values if row["fit_pair_available"]]
                axes[0, 1].scatter([r["desired_log_ratio_change"] for r in fitted],
                                   [r["actual_log_ratio_change"] for r in fitted], color=color, label=group)
                for axis, field in ((axes[0, 2], "actual_over_desired"),
                                    (axes[1, 0], "observed_future_absolute_share"),
                                    (axes[1, 1], "desired_log_ratio_change")):
                    known = [row for row in values if finite(row[field])]
                    axis.scatter([r["update"] for r in known], [r[field] for r in known], color=color, label=group)
                grad = [row for row in gradients if row["seed"] == seed and row["group"] == group]
                axes[1, 2].scatter([r["update"] for r in grad], [r["gradient_norm"] for r in grad],
                                   color=color, label=group)
            axes[0, 0].set(xlabel="Current interval delta / nominal period arrivals (s)",
                           ylabel="Later observed area delta / nominal period arrivals (s)",
                           title="Later differences are causal outcomes, not proven noise")
            axes[0, 1].set(xlabel="Desired log-ratio change", ylabel="Actual log-ratio change",
                           title="Includes zero targets; no direction-only replacement")
            axes[0, 2].set(xlabel="Update", ylabel="Actual / desired change",
                           title="Zero denominators are unknown, listed in summary")
            axes[1, 0].set(xlabel="Update", ylabel="|later| / (|current| + |later|)",
                           title="Observed residence share; censored pairs are retained")
            axes[1, 1].set(xlabel="Update", ylabel="Desired log-ratio change", title="Full target, including failure contrasts")
            axes[1, 2].set(xlabel="Update", ylabel="Gradient norm before clipping", title="Every fitted head/epoch")
            for axis in axes.flat:
                axis.grid(alpha=.25)
                axis.legend(fontsize=7)
            for axis in (axes[0, 0], axes[0, 1]):
                axis.set_xscale("symlog", linthresh=.01)
                axis.set_yscale("symlog", linthresh=.01)
            for axis in (axes[0, 2], axes[1, 1], axes[1, 2]):
                axis.set_yscale("symlog", linthresh=.01)
            fig.suptitle(f"REBUILD163 seed {seed}: every saved pair; symlog axes preserve zeros and signs")
            fig.savefig(output / f"{seed}-paired-credit.png", dpi=160)
            plt.close(fig)

        available = sorted(update for candidate, update in occupancy if candidate == seed)
        if available:
            versions = sorted({available[0], available[-1]})
            fig, axes = plt.subplots(1, len(versions), figsize=(8 * len(versions), 6),
                                     squeeze=False, constrained_layout=True)
            for axis, version in zip(axes.flat, versions):
                matrices = occupancy[(seed, version)]
                handle = axis.imshow(np.mean(matrices, axis=0), vmin=0, vmax=1, aspect="auto", cmap="viridis")
                axis.set(title=f"Development update {version}; {len(matrices)} submitted matrices",
                         xlabel="Physical node", ylabel="Service stage")
                fig.colorbar(handle, ax=axis, label="Deployment frequency per actual call")
            fig.suptitle("Descriptive placement frequency; variable trajectory length is retained, not a causal position test")
            fig.savefig(output / f"{seed}-placement.png", dpi=160)
            plt.close(fig)


def analyze(run):
    run = Path(run).resolve()
    if not run.is_relative_to(RESULTS.resolve()) or run == RESULTS.resolve():
        raise ValueError("run must be a directory below runs/results/REBUILD163")
    cfg = read_json(run / "config.json")
    if cfg.get("experiment") != "REBUILD163":
        raise ValueError("analysis is restricted to REBUILD163")
    notices = []
    events = jsonl(run / "events.jsonl", notices)
    for event in events:
        if event.get("kind") == "training" and "endpoints" not in event:
            evidence = run / f'{event["seed"]}-update-{event["update"]}.json'
            if evidence.exists():
                event["endpoints"] = read_json(evidence)["baseline_endpoints"]
    calls, copy_stats, occupancy = matrix_statistics(run, notices)
    rows = curves(events, copy_stats)
    pairs, fits, gradients = pair_statistics(run)
    endpoints, interrupted = [], []
    for path in sorted((run / "trajectories").glob("*.terminal.json")):
        endpoints.append(dict(tag=path.name.removesuffix(".terminal.json"), **read_json(path)))
    for path in sorted((run / "trajectories").glob("*.steps.jsonl")):
        tag = path.name.removesuffix(".steps.jsonl")
        if not (path.parent / (tag + ".terminal.json")).exists():
            steps = jsonl(path, notices)
            interrupted.append(dict(tag=tag, recorded_physical_steps=len(steps),
                                    last_report=steps[-1]["report"] if steps else None,
                                    true_end_to_end_mean_s=None, cost=None))
    output = run / "analysis"
    output.mkdir(exist_ok=True)
    for filename, data in (("curves.csv", rows), ("deployment-calls.csv", calls),
                           ("pairs.csv", pairs), ("fit-pairs.csv", fits),
                           ("gradients.csv", gradients), ("endpoints.csv", endpoints)):
        write_csv(output / filename, data)
    strata = []
    for key in sorted({(row["seed"], row["group"], row["kind"]) for row in pairs}):
        sample = [row for row in pairs if (row["seed"], row["group"], row["kind"]) == key]
        fitted_nonzero = [row for row in sample if row["fit_pair_available"] and row["desired_log_ratio_change"] != 0]
        strata.append(dict(seed=key[0], group=key[1], kind=key[2], pairs=len(sample),
            identical_first_matrix_pairs=sum(row["same_first_matrix"] for row in sample),
            zero_target_pairs=sum(row["delta_g"] == 0 for row in sample),
            different_first_matrix_but_zero_target_pairs=sum(not row["same_first_matrix"] and row["delta_g"] == 0 for row in sample),
            both_settled_pairs=sum(row["both_settled"] for row in sample),
            desired_abs_max=max(abs(row["desired_log_ratio_change"]) for row in sample),
            fitted_nonzero_targets=len(fitted_nonzero),
            fitted_direction_fraction=(sum(row["target_direction_improved"] for row in fitted_nonzero) / len(fitted_nonzero)
                                       if fitted_nonzero else None),
            fitted_distance_reduction_fraction=(sum(row["target_distance_reduced"] for row in fitted_nonzero) / len(fitted_nonzero)
                                                if fitted_nonzero else None)))
    summary = dict(experiment="REBUILD163", run=str(run), run_state=read_json(run / "status.json").get("state"),
                   analysis_utc=datetime.now(timezone.utc).isoformat(),
                   analysis_source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                   event_count=len(events), completed_endpoint_count=len(endpoints),
                   choice_records_without_physical_step=sum(not row["physical_step_recorded"] for row in calls),
                   all_saved_endpoint_outcomes=dict(Counter(row["status"] for row in endpoints)),
                   unfinished_trajectory_files=interrupted, paired_observations=len(pairs),
                   zero_target_pairs=sum(row["desired_log_ratio_change"] == 0 for row in pairs),
                   zero_observed_residence_difference_pairs=sum(row["observed_future_absolute_share"] is None for row in pairs),
                   fitted_pairs=sum(row["fit_pair_available"] for row in pairs),
                   pair_strata=strata,
                   clipped_gradient_steps=sum(row["clipped"] for row in gradients),
                   recorded_gradient_steps=len(gradients), request_latency_quantiles_s=None,
                   quality_deployment_probability=None,
                   conclusions=[
                       "No smoothing, success-only latency aggregation, checkpoint selection, model loading or simulation was performed.",
                       "Reward is -C. Failure cost is a declared utility, never a measured final end-to-end delay.",
                       "True all-request E2E is unknown when any episode in the population has not naturally settled.",
                       "Request latency median/tails are unavailable in the native aggregate records.",
                       "There is no preregistered quality threshold; quality-deployment probability is therefore unknown.",
                       "Probe outcomes are exploration-conditional and do not estimate deployed-policy reliability.",
                       "Large later differences may be causal effects; independent future-CRN repetitions are needed to estimate noise.",
                       "For protected branches, residence decomposition is censored and is not a decomposition of absorbing failure cost.",
                       "Training baseline at update u was generated by policy u-1. Development at u uses the fitted policy.",
                       "Placement frequency averages actual calls; different stopping times affect its state population.",
                       "Choices without a completed physical-step record are retained in CSV but excluded from submitted-matrix summaries.",
                       "A live run is read without pausing its writer; these files are a provisional view, not an atomic final audit.",
                   ], notices=notices)
    (output / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, allow_nan=False, indent=2) + "\n", encoding="utf-8")
    save_plots(output, rows, pairs, gradients, occupancy)
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(analyze(args.run), ensure_ascii=False, indent=2))
