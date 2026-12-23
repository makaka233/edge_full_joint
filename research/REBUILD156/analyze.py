"""Unsmoothed REBUILD156/157/158 evidence, including rejected proposals and failures.

Run from the project root:
    python research/REBUILD156/analyze.py --run runs/results/REBUILD156/<run>
This script reads saved evidence and final tensors only. It never executes a
policy forward pass, samples a new action or starts a simulator.
"""
from __future__ import annotations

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


STAGES = {"initial": 0, "constraint": 1, "physical": 2}
NOTES = [
    "All saved episodes and raw proposals are included, including illegal outputs and risk stops.",
    "Observed residence / arrivals includes unfinished request ages, but is truncated at each stop; it is not naturally settled end-to-end latency.",
    "Zero-arrival populations have null residence ratios, never zero latency.",
    "Initial, constraint-only and physical-learning development evaluations are separate checkpoints.",
    "No smoothing, best-checkpoint selection, successful-only filtering or candidate selection is used.",
    "Proposal frequencies are descriptive and cannot establish position learning, state matching or reliable deployment.",
    "Request latency medians and tails cannot be reconstructed from the available aggregate delay sums.",
]


def stage(record):
    return record.get("stage", "constraint" if record["kind"] == "constraint" else "physical")


def key(record):
    return str(record["seed"]), record["kind"], stage(record), int(record["update"])


def order(record):
    return STAGES.get(stage(record), 3), int(record["update"])


def number(value):
    return float("nan") if value is None else float(value)


def decode(packed):
    raw = bytes.fromhex(packed)
    if len(raw) != 88:
        raise ValueError("a 22 x 32 proposal must contain exactly 88 packed bytes")
    return np.unpackbits(np.frombuffer(raw, dtype=np.uint8)).reshape(22, 32)


def load(run):
    records, raw, sources, missing = {}, {}, [], []
    path = run / "metrics.jsonl"
    for line_number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        try:
            item = json.loads(line)
        except json.JSONDecodeError as exc:
            raise ValueError(f"{path.name}:{line_number} is incomplete or invalid; no rows were skipped") from exc
        identity = key(item)
        if identity in records:
            raise ValueError(f"duplicate metric checkpoint {identity}")
        records[identity] = item
    paths = sorted({p for pattern in ("*-train-*.json", "*-dev-*.json", "*-test-*.json", "*-interrupted-*.json")
                    for p in run.glob(pattern)})
    for path in paths:
        item = json.loads(path.read_text(encoding="utf-8"))
        metric = item.get("metrics")
        if metric is None:
            match = re.fullmatch(r"(-?\d+)-interrupted-(\d+)\.json", path.name)
            if match is None:
                raise ValueError(f"missing metrics in {path.name}")
            metric = dict(seed=int(match[1]), update=int(match[2]), kind="train", stage="physical",
                          interrupted_evidence=True)
        identity = key(metric)
        if identity in raw:
            raise ValueError(f"duplicate raw checkpoint {identity}")
        rows = item["rows"]
        if not isinstance(rows, list) or not rows:
            raise ValueError(f"empty raw population in {path.name}")
        if "episodes" in metric and metric["episodes"] != len(rows):
            raise ValueError(f"episode count mismatch in {path.name}")
        if "decisions" in metric and metric["decisions"] != sum(len(row.get("proposal_packed", [])) for row in rows):
            raise ValueError(f"proposal decision count mismatch in {path.name}")
        if identity not in records:
            records[identity] = metric
            missing.append(path.name)
        elif records[identity] != metric:
            raise ValueError(f"metrics.jsonl disagrees with {path.name}")
        raw[identity] = rows
        sources.append(path.name)
    return list(records.values()), raw, sources, missing


def population(rows):
    counts = Counter(row["status"] for row in rows)
    arrivals = sum(row["arrivals"] for row in rows)
    area = sum(row["area"] for row in rows)
    costs = [row.get("cost") for row in rows]
    all_known = bool(rows) and all(c is not None for c in costs)
    settled = bool(rows) and counts["settled"] == len(rows)
    reports = [row["steps"][-1]["report"] for row in rows if row.get("steps")]
    completed = sum(report["completed"] for report in reports)
    completed_delay = math.fsum(report["delay"] for report in reports)
    unfinished_age = math.fsum(report["age"] for report in reports)
    pending = sum(row["pending"] for row in rows)
    if arrivals != completed + pending or not math.isclose(area, completed_delay + unfinished_age, rel_tol=1e-8, abs_tol=1e-6):
        raise ValueError("request counts or residence accounting disagree with final reports")
    return dict(episodes=len(rows), statuses=dict(counts), arrivals=arrivals,
                simulator_calls=sum(row["calls"] for row in rows),
                raw_proposals=sum(len(row.get("proposal_packed", [])) for row in rows),
                proposals_after_initial=sum(max(len(row.get("proposal_packed", []))-1, 0) for row in rows),
                pending=pending, observed_residence_seconds=area,
                observed_completions=completed, completed_delay_seconds=completed_delay,
                unfinished_age_seconds=unfinished_age,
                completed_requests_mean_s=completed_delay / completed if completed else None,
                request_delay_quantiles_s=None,
                request_quantiles_unavailable_reason="Aggregate counts and delay sums do not identify request delay quantiles.",
                observed_residence_per_arrival_s=area / arrivals if arrivals else None,
                full_population_end_to_end_mean_s=area / arrivals if settled and arrivals else None,
                all_naturally_settled=settled,
                mean_reward=-float(np.mean(costs)) if all_known else None,
                unknown_cost_episodes=sum(c is None for c in costs),
                illegal_fraction=counts["illegal"] / len(rows) if rows else None,
                risk_fraction=counts["risk"] / len(rows) if rows else None)


def proposals(rows):
    matrices, rejected = [], 0
    for row in rows:
        packed = row.get("proposal_packed", [])
        if not packed:
            raise ValueError("raw episode has no recorded proposal_packed evidence")
        matrices.extend(decode(value) for value in packed)
        rejected += row["status"] == "illegal"
    return np.stack(matrices), rejected


def distribution(matrices, rejected):
    copies = matrices.sum((1, 2)).astype(int)
    per_stage = matrices.sum(2).astype(int)
    count = len(matrices)
    return dict(proposals=count, rejected_illegal_proposals=int(rejected), includes_illegal=True,
                mean_copies=float(copies.mean()), min_copies=int(copies.min()), max_copies=int(copies.max()),
                copies_histogram=np.bincount(copies, minlength=705).tolist(),
                per_stage_mean_copies=per_stage.mean(0).tolist(),
                per_stage_copy_histogram=[np.bincount(per_stage[:, i], minlength=33).tolist() for i in range(22)],
                stage_node_proposal_frequency=matrices.mean(0).tolist(),
                per_node_mean_stages=matrices.sum(1).mean(0).tolist(),
                interpretation="All raw proposals; frequency shifts alone do not prove location learning.")


def final_static(run, status):
    """Inspect final tensors only: no policy forward pass, sampling or simulation."""
    import torch

    result = {}
    for seed, metadata in status.get("final", {}).items():
        path = run / f"{seed}-final.pt"
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        if digest != metadata["weights_sha256"]:
            raise ValueError(f"final weight digest mismatch for seed {seed}")
        tensors = torch.load(path, map_location="cpu", weights_only=True)
        logits = tensors["endpoint_logits"].double()
        probability = logits.sigmoid().numpy()
        optional = (logits >= 0).numpy()
        base_logits = tensors.get("coverage_logits")
        base_probability = np.zeros((22, 32))
        base = np.zeros((22, 32), dtype=bool)
        if base_logits is not None:
            base_probability = base_logits.double().softmax(-1).numpy()
            base[np.arange(22), base_logits.argmax(-1).numpy()] = True
        bits = optional | base[None]
        blocks = bits.reshape(2, 22, 16, 2).sum(3)
        # Gate choices are shared across stages: total extrema must first sum
        # within each endpoint block, not sum separate per-stage extrema.
        total_blocks = blocks.sum(1)
        expected = base_probability[None] + (1 - base_probability[None]) * probability
        expected_total_blocks = expected.reshape(2, 22, 16, 2).sum((1, 3))
        need, caps = tensors["need"].numpy(), tensors["caps"].numpy()
        use = bits.transpose(0, 2, 1).astype(int) @ need
        coverage_lower = blocks.min(0).sum(1)
        violations = np.argwhere(use > caps[None])
        certificate = bool((coverage_lower >= 1).all() and not len(violations))
        if certificate != metadata["certificate"]["legal"]:
            raise ValueError(f"static certificate disagrees with status for seed {seed}")
        quantiles = [0, .01, .1, .25, .5, .75, .9, .99, 1]
        item = dict(weights=path.name, weights_sha256=digest, certificate=certificate,
                    has_categorical_base=base_logits is not None,
                    raw_optional_hard_copies_per_endpoint=optional.sum((1, 2)).tolist(),
                    optional_hard_copies_outside_frozen_base=(optional & ~base[None]).sum((1, 2)).tolist(),
                    frozen_complete_endpoint_copies=bits.sum((1, 2)).tolist(),
                    frozen_total_copies_min=int(total_blocks.min(0).sum()),
                    frozen_total_copies_max=int(total_blocks.max(0).sum()),
                    frozen_per_stage_copies_min=coverage_lower.tolist(),
                    frozen_per_stage_copies_max=blocks.max(0).sum(1).tolist(),
                    frozen_base_slot_per_stage=base.argmax(1).tolist() if base_logits is not None else None,
                    frozen_endpoint_hamming_distance=int((bits[0] != bits[1]).sum()),
                    optional_logit_quantiles=dict(zip(map(str, quantiles), np.quantile(logits.numpy(), quantiles).tolist(), strict=True)),
                    optional_probability_quantiles=dict(zip(map(str, quantiles), np.quantile(probability, quantiles).tolist(), strict=True)),
                    expected_raw_optional_copies_per_endpoint=probability.sum((1, 2)).tolist(),
                    expected_stochastic_complete_endpoint_copies=expected.sum((1, 2)).tolist(),
                    final_stochastic_expected_total_K_gate_envelope=[float(expected_total_blocks.min(0).sum()), float(expected_total_blocks.max(0).sum())],
                    resource_violations=[dict(endpoint=int(e), slot=int(j), resource=int(q), used=int(use[e, j, q]), capacity=int(caps[j, q])) for e, j, q in violations],
                    interpretation="Exact frozen gate count extrema; per-stage extrema need not be jointly attainable. Expected stochastic counts describe final parameters, not empirical training means. Physical node permutations preserve all copy counts.")
        if base_logits is not None:
            item["categorical_base_mean_entropy_nats"] = float(-(base_probability * np.log(np.maximum(base_probability, np.finfo(float).tiny))).sum(1).mean())
            item["categorical_base_mean_max_probability"] = float(base_probability.max(1).mean())
        result[seed] = item
    return result


def summarize(records, raw):
    grouped = defaultdict(list)
    for record in records:
        grouped[key(record)[:3]].append(record)
    result = []
    for (seed, kind, phase), entries in sorted(grouped.items()):
        entries.sort(key=order)
        rows = [row for item in entries for row in raw.get(key(item), [])]
        part = dict(seed=seed, kind=kind, stage=phase, recorded_checkpoints=len(entries),
                    updates=[item["update"] for item in entries],
                    certified_recorded_checkpoints=sum(bool(item.get("certificate")) for item in entries),
                    metric_records=entries)
        if any("decisions" in item for item in entries):
            part["reported_decisions"] = sum(item.get("decisions", 0) for item in entries)
            part["reported_history_decisions"] = sum(item.get("history_decisions", 0) for item in entries)
        if rows:
            matrices, rejected = proposals(rows)
            part.update(population=population(rows), raw_proposals=distribution(matrices, rejected))
            if kind in ("dev", "test"):
                part["checkpoint_accounting"] = [dict(update=item["update"], **population(raw[key(item)]))
                                                  for item in entries if key(item) in raw]
        else:
            part["population"] = None
            part["raw_proposals"] = None
        result.append(part)
    return result


def finish(fig, path):
    fig.savefig(path, dpi=160, bbox_inches="tight")
    plt.close(fig)


def training_plot(run, records, raw, colors):
    fig, axes = plt.subplots(2, 2, figsize=(13, 8), constrained_layout=True)
    for seed, color in colors.items():
        entries = sorted((r for r in records if str(r["seed"]) == seed and r["kind"] == "train"), key=order)
        if not entries:
            continue
        x, reward, copies, illegal, risk = [], [], [], [], []
        for item in entries:
            rows = raw.get(key(item))
            if rows is None:
                raise ValueError(f"training raw evidence missing at {key(item)}")
            summary = population(rows)
            matrices, _ = proposals(rows)
            counts = matrices.sum((1, 2))
            x.append(item["update"])
            reward.append(number(summary["mean_reward"]))
            copies.append(float(counts.mean()))
            illegal.append(summary["illegal_fraction"])
            risk.append(summary["risk_fraction"])
            axes[0, 1].scatter([item["update"]] * len(counts), counts, color=color, alpha=.22, s=12)
        label = f"seed {seed}"
        axes[0, 0].plot(x, reward, ".-", color=color, label=label)
        axes[0, 1].plot(x, copies, ".-", color=color, label=f"{label}, raw proposal mean")
        axes[1, 0].plot(x, illegal, ".-", color=color, label=label)
        axes[1, 1].plot(x, risk, ".-", color=color, label=label)
    for ax, title, ylabel in zip(axes.flat,
            ("Reward: every episode, unsmoothed", "Raw copies: all proposals including illegal outputs",
             "Illegal episode fraction: all episodes", "Risk stop fraction: all episodes"),
            ("Mean negative cost", "Raw proposal bits K", "Fraction", "Fraction"), strict=True):
        ax.set(title=title, xlabel="Physical policy update", ylabel=ylabel)
        ax.grid(alpha=.2)
        if ax.lines:
            ax.legend(fontsize=8)
    for ax in axes[1]:
        ax.set_ylim(-.03, 1.03)
    train_calls = sum(row["calls"] for identity, rows in raw.items() if identity[1] == "train" for row in rows)
    fig.suptitle("Physical-learning phase; constraint-only initialization is reported separately" if train_calls
                 else "No simulator execution: reward changes reflect legality penalties only; zero risk is not evidence of safety")
    finish(fig, run / "training_trends.png")


def development_plot(run, records, colors):
    entries = [r for r in records if r["kind"] == "dev"]
    checkpoints = sorted({(stage(r), int(r["update"])) for r in entries}, key=lambda pair: (STAGES.get(pair[0], 3), pair[1]))
    positions = {point: i for i, point in enumerate(checkpoints)}
    fig, axes = plt.subplots(2, 1, figsize=(12, 8), constrained_layout=True, sharex=True)
    absent = []
    markers = {"initial": "X", "constraint": "s", "physical": "o"}
    for seed, color in colors.items():
        selected = sorted((r for r in entries if str(r["seed"]) == seed), key=order)
        for phase in dict.fromkeys(stage(r) for r in selected):
            points = [r for r in selected if stage(r) == phase]
            x = [positions[(phase, int(r["update"]))] for r in points]
            y = [number(r.get("observed_residence_per_arrival_s")) for r in points]
            axes[0].plot(x, y, marker=markers.get(phase, "o"), color=color,
                         label=f"seed {seed}: {phase}", linestyle="-" if phase == "physical" else "none")
            for r, value in zip(points, y, strict=True):
                if np.isnan(value):
                    absent.append(f"seed {seed}, {phase} {r['update']}")
        if selected:
            x = [positions[(stage(r), int(r["update"]))] for r in selected]
            for field, style in (("illegal", "-"), ("risk", "--")):
                axes[1].plot(x, [r[field] / r["episodes"] for r in selected], marker="o", linestyle=style,
                             color=color, label=f"seed {seed}: {field}")
    axes[0].set(title="Fixed development set: observed residence / observed arrivals",
                ylabel="Seconds; truncated residence, NOT settled E2E")
    axes[1].set(title="Same development populations: failures are retained", ylabel="Episode fraction", ylim=(-.03, 1.03),
                xlabel="Categorical checkpoints (initial / constraint / physical update; not elapsed time)")
    axes[1].set_xticks(range(len(checkpoints)), [f"{phase}\n{update}" for phase, update in checkpoints], rotation=45)
    for ax in axes:
        ax.grid(alpha=.2)
        if ax.lines:
            ax.legend(fontsize=8)
    if absent:
        fig.suptitle(f"{len(absent)} / {len(entries)} residence ratios undefined (zero arrivals); these checkpoints remain in the failure panel", fontsize=10)
    if entries and len(absent) == len(entries):
        axes[0].text(.5, .5, "No observed requests; no latency evidence", ha="center", va="center", transform=axes[0].transAxes)
        axes[0].set_yticks([])
    finish(fig, run / "development_trends.png")


def constraint_plot(run, records, colors, coverage=False):
    fig, axes = plt.subplots(1, 2, figsize=(12, 4), constrained_layout=True)
    for seed, color in colors.items():
        entries = sorted((r for r in records if str(r["seed"]) == seed and r["kind"] == "constraint"), key=order)
        if entries:
            x = [r["update"] for r in entries]
            axes[0].plot(x, [r["mean_cost"] for r in entries], ".-", color=color, label=f"seed {seed}")
            for endpoint, style in ((0, "-"), (1, "--")):
                axes[1].plot(x, [r["hard_copies"][endpoint] for r in entries], marker=".", linestyle=style,
                             color=color, label=f"seed {seed}, endpoint {endpoint}")
    axes[0].set(title="Constraint-only sampled cost: recorded batches", ylabel="Mean certificate violation cost")
    axes[1].set(title="Raw optional bits only; categorical base EXCLUDED" if coverage else "Thresholded endpoints; NOT physical proposal counts",
                ylabel="Hard optional copies (not full matrix K)" if coverage else "Endpoint copies")
    for ax in axes:
        ax.set_xlabel("Constraint update")
        ax.grid(alpha=.2)
        if ax.lines:
            ax.legend(fontsize=8)
    finish(fig, run / "constraint_trends.png")


def development_accounting_plot(run, records, raw, colors):
    entries = [r for r in records if r["kind"] == "dev"]
    checkpoints = sorted({(stage(r), int(r["update"])) for r in entries}, key=lambda pair: (STAGES.get(pair[0], 3), pair[1]))
    positions = {point: i for i, point in enumerate(checkpoints)}
    fig, axes = plt.subplots(1, 2, figsize=(13, 5), constrained_layout=True)
    markers = {"initial": "X", "constraint": "s", "physical": "o"}
    for seed, color in colors.items():
        selected = sorted((r for r in entries if str(r["seed"]) == seed), key=order)
        for phase in dict.fromkeys(stage(r) for r in selected):
            points = [r for r in selected if stage(r) == phase]
            x = [positions[(phase, int(r["update"]))] for r in points]
            populations = [population(raw[key(r)]) if key(r) in raw else None for r in points]
            for ax, field in zip(axes, ("completed_requests_mean_s", "pending"), strict=True):
                values = [number(p[field]) if p else float("nan") for p in populations]
                ax.plot(x, values, marker=markers.get(phase, "o"), color=color,
                        label=f"seed {seed}: {phase}", linestyle="-" if phase == "physical" else "none")
    axes[0].set(title="Completed requests only: NOT all-request E2E", ylabel="Completed delay sum / completed count (s)")
    axes[1].set(title="Unfinished requests at each observed stop", ylabel="Pending request count")
    for ax in axes:
        ax.set_xticks(range(len(checkpoints)), [f"{phase}\n{update}" for phase, update in checkpoints], rotation=45)
        ax.set_xlabel("Categorical fixed-development checkpoints")
        ax.grid(alpha=.2)
        if ax.lines:
            ax.legend(fontsize=8)
    fig.suptitle("All development episodes retained. Different stopping times imply different observed request populations.")
    finish(fig, run / "development_accounting.png")


def distribution_plot(run, raw, colors):
    available = [(seed, color) for seed, color in colors.items() if any(k[0] == seed and k[1] == "train" for k in raw)]
    if not available:
        return
    fig, axes = plt.subplots(len(available), 3, figsize=(17, 4 * len(available)), constrained_layout=True, squeeze=False)
    for row_index, (seed, color) in enumerate(available):
        rows = [row for identity, population_rows in raw.items() if identity[0] == seed and identity[1] == "train" for row in population_rows]
        matrices, rejected = proposals(rows)
        counts = matrices.sum((1, 2)).astype(int)
        values, frequencies = np.unique(counts, return_counts=True)
        axes[row_index, 0].bar(values, frequencies / len(counts), color=color)
        axes[row_index, 0].set(title=f"Seed {seed}: all {len(counts)} proposals; {rejected} illegal", xlabel="Total copies K", ylabel="Proposal fraction")
        axes[row_index, 1].bar(range(22), matrices.sum(2).mean(0), color=color)
        axes[row_index, 1].set(title="Per-stage raw copy means (illegal included)", xlabel="Service stage index", ylabel="Copies", ylim=(0, 32))
        picture = axes[row_index, 2].imshow(matrices.mean(0), vmin=0, vmax=1, aspect="auto", cmap="viridis")
        axes[row_index, 2].set(title="Raw stage-node frequency (illegal included)", xlabel="Physical node index", ylabel="Service stage index")
        fig.colorbar(picture, ax=axes[row_index, 2], label="Fraction of raw proposals")
    fig.suptitle("Training proposals only. Marginal frequencies cannot prove position learning or state matching.")
    finish(fig, run / "proposal_distributions.png")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    args = parser.parse_args()
    records, raw, sources, missing = load(args.run)
    if not records:
        raise ValueError("no records to analyze")
    seeds = sorted({str(r["seed"]) for r in records}, key=int)
    colors = {seed: plt.get_cmap("tab10")(i % 10) for i, seed in enumerate(seeds)}
    status_path = args.run / "status.json"
    status = json.loads(status_path.read_text(encoding="utf-8")) if status_path.exists() else {}
    experiment = status.get("experiment", args.run.parent.name)
    coverage = experiment in ("REBUILD157", "REBUILD158")
    train_rows = [row for identity, rows in raw.items() if identity[1] == "train" for row in rows]
    all_rows = [row for rows in raw.values() for row in rows]
    analysis = dict(experiment=experiment, interpretation=list(NOTES), seeds=seeds,
                    analysis_script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                    sources=["metrics.jsonl", *sources], raw_records_missing_from_jsonl=missing,
                    run_state=status.get("state"), run_commit=status.get("commit"),
                    initial_fingerprints=status.get("initial"),
                    final_certificates={seed: data["certificate"] for seed, data in status.get("final", {}).items()},
                    final_static_parameters=final_static(args.run, status),
                    training_population=population(train_rows), all_saved_populations=population(all_rows),
                    recorded_simulator_calls=status.get("calls"), engine_feedback_updates=status.get("engine_feedback_updates"),
                    stage_summaries=summarize(records, raw),
                    missing_raw_checkpoints=[list(key(r)) for r in records if r["kind"] in ("train", "dev", "test") and key(r) not in raw],
                    figures=["training_trends.png", "development_trends.png", "development_accounting.png", "constraint_trends.png"])
    if status_path.exists():
        analysis["sources"].append("status.json")
        if status.get("state") == "completed" and analysis["all_saved_populations"]["simulator_calls"] != status.get("calls"):
            raise ValueError("saved raw simulator calls disagree with completed run status")
    if coverage:
        analysis["interpretation"].append(f"{experiment} hard_copies logs count raw optional bits only and exclude the categorical base; actual proposal K is recomputed from proposal_packed. Frozen categorical/optional endpoints differ from stochastic training distributions.")
    training_plot(args.run, records, raw, colors)
    development_plot(args.run, records, colors)
    development_accounting_plot(args.run, records, raw, colors)
    constraint_plot(args.run, records, colors, coverage)
    distribution_plot(args.run, raw, colors)
    if any(identity[1] == "train" for identity in raw):
        analysis["figures"].append("proposal_distributions.png")
    (args.run / "analysis.json").write_text(json.dumps(analysis, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps(dict(run=str(args.run), seeds=seeds, figures=analysis["figures"], sources=len(sources)), ensure_ascii=False))


if __name__ == "__main__":
    main()
