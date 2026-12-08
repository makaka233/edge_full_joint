"""Audit factual raw windows and matched independent request streams for the cold-start study."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from research.D_LEARNED.evaluate import HOLDOUTS
from research.D_LEARNED.report import training_windows, valid_seeds
from research.S_LEARNED.paired_report import load_arm, read, write
from scripts.joint_compare_frozen import file_hash


def window_metrics(rows):
    worst = max(rows, key=lambda r: r["mean_ms"])
    return dict(windows=len(rows), requests=sum(r["requests"] for r in rows),
                mean_ms=np.average([r["mean_ms"] for r in rows], weights=[r["requests"] for r in rows]),
                worst_ms=worst["mean_ms"], worst_gs=worst["training_gs"],
                mean_reward=np.mean([r["reward"] for r in rows]), worst_reward=min(r["reward"] for r in rows),
                severe=sum(r["reward"] <= -20 for r in rows), censored=sum(r["censored"] for r in rows),
                drops=sum(r["drops"] for r in rows), peak_backlog=max(r["backlog_out"] for r in rows))


def plot_windows(output, windows):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    arms = [arm for arm in ("baseline", "cold") if any(r["arm"] == arm for r in windows)]
    fig, axes = plt.subplots(2, len(arms), squeeze=False, figsize=(5.5 * len(arms), 6.5), layout="constrained")
    for col, arm in enumerate(arms):
        for seed in sorted({r["seed"] for r in windows}):
            prefix = [r for r in windows if r["arm"] == arm and r["seed"] == seed and r["training_gs"] <= 32]
            for ax, metric in zip(axes[:, col], ("mean_ms", "reward"), strict=True):
                ax.plot([r["training_gs"] for r in prefix], [r[metric] for r in prefix], ".-", ms=2, lw=1,
                        label=str(seed)[-2:])
                ax.set_xlabel("Factual training GS")
                ax.grid(alpha=.2)
        axes[0,col].set_title("Original S" if arm == "baseline" else "Revised S")
        axes[0,col].set_ylabel("Window mean penalized E2E (ms)")
        axes[1,col].set_ylabel("Raw window reward")
        if axes[0,col].lines:
            axes[0,col].legend(title="Seed", ncol=3, fontsize=8)
    fig.suptitle("First 32 training windows, every window shown (linear axes; panels scaled independently)")
    fig.savefig(output / "raw_cold_windows.png", dpi=160)
    plt.close(fig)

    fig, axes = plt.subplots(2, 1, sharex=True, figsize=(10, 5.5), layout="constrained")
    for seed in sorted({r["seed"] for r in windows}):
        run = [r for r in windows if r["arm"] == "cold" and r["seed"] == seed]
        for ax, metric in zip(axes, ("mean_ms", "reward"), strict=True):
            ax.plot([r["training_gs"] for r in run], [r[metric] for r in run], lw=.85, alpha=.8, label=str(seed)[-2:])
    for ax in axes:
        for gs in (64, 96):
            ax.axvline(gs, color=".4", linestyle=":", lw=1)
        ax.grid(alpha=.2)
    axes[0].set_ylabel("Window mean penalized E2E (ms)")
    axes[1].set_ylabel("Raw window reward")
    axes[1].set_xlabel("Factual training GS")
    axes[0].legend(title="Seed", ncol=5, fontsize=8)
    fig.suptitle("Revised S in joint training, all windows (linear axes)")
    fig.savefig(output / "full_training.png", dpi=160)
    plt.close(fig)


def deployment_probe_windows(study, seed):
    path = study / "training" / "workers" / "paired" / str(seed) / "direct_deployment_pairs.jsonl"
    probes = {}
    for line in path.read_bytes().splitlines():
        pair = json.loads(line)
        for side in ("plus", "minus"):
            branch = pair[side]
            key = (pair["cycle"], pair["period"], pair["case"], pair["opening"], branch["matrix"])
            # Identical proposals on a given opening reuse the same physical measurement.
            if key in probes:
                if probes[key] != branch:
                    raise ValueError("A reused deployment probe has conflicting measurements")
                continue
            probes[key] = branch
    rows = []
    for (cycle, period, case, opening, matrix), branch in probes.items():
        for i, (reward, ms) in enumerate(zip(branch["rewards_by_period"], branch["penalized_ms"], strict=True)):
            rows.append(dict(seed=seed, cycle=cycle, update_period=period, case=case, matrix=matrix,
                             physical_period=opening+i, reward=reward, mean_ms=ms))
    return rows


def checkpoint_learning(study, seed, endpoint):
    rows = []
    previous = None
    for gs in sorted({0, 32, endpoint}):
        path = study / "snapshots" / str(seed) / f"{gs}.pt"
        meta = read(path.with_suffix(".json"))
        if file_hash(path) != meta["checkpoint_sha256"]:
            raise ValueError("Frozen checkpoint digest changed")
        ckpt = torch.load(path, map_location="cpu", weights_only=False)
        s = ckpt["state"]["s"]
        spec = s["outcome_ranker"]
        if (spec.get("cold_sampling") != "resident-count" or not spec["cold_start"]
                or ckpt["seed"] != seed or ckpt["checkpoint_gs"] != gs or meta["counts"] != ckpt["original_counts"]):
            raise ValueError("Expected the registered cold-start policy and training clock")
        evidence = min(s["groups_measured"]/spec["cold_groups"], s["updates"]/spec["cold_updates"], 1.)
        tau = spec["initial_temperature"] * (1-evidence)
        counts = meta["counts"]
        if gs == 0:
            if any(counts.values()) or s["groups_measured"] or s["history"]:
                raise ValueError("Cold-start checkpoint has prior training experience")
            previous = meta["hashes"]
        if gs == endpoint and (not all(counts[k] > 0 and previous[h] != meta["hashes"][h]
                                       for k,h in (("D","D"),("S","S_online"),("T","T"))) or tau):
            raise ValueError("Expected all three trained modules and completed cold-start annealing")
        rows.append(dict(seed=seed, gs=gs, cold_temperature=tau, measured_groups=s["groups_measured"],
                         D_updates=counts["D"], S_updates=counts["S"], T_updates=counts["T"],
                         checkpoint_sha256=meta["checkpoint_sha256"]))
    return rows


def report(args):
    output = args.output
    output.mkdir(parents=True, exist_ok=False)
    windows, statistics, endpoint_rows, learning, probes = [], [], [], [], []
    for seed in valid_seeds(args.seeds):
        learning.extend(checkpoint_learning(args.study, seed, args.endpoint))
        probes.extend(deployment_probe_windows(args.study, seed))
        current = training_windows(args.study, seed, args.endpoint)
        for n in (8, 32, args.endpoint):
            statistics.append(dict(arm="cold", seed=seed, **window_metrics(current[:n])))
        windows.extend(dict(arm="cold", **r) for r in current)
        old = args.legacy_study if seed in (20261113, 20261117) else args.legacy_prefix
        if old is not None:
            oldrows = training_windows(old, seed, 32)
            for left, right in zip(current[:32], oldrows, strict=True):
                if any(left[k] != right[k] for k in ("case", "period", "requests", "training_gs")):
                    raise ValueError("Unmatched factual training demand")
            for n in (8, 32):
                statistics.append(dict(arm="baseline", seed=seed, **window_metrics(oldrows[:n])))
            windows.extend(dict(arm="baseline", **r) for r in oldrows)
    for demand, index in HOLDOUTS:
        case = f"{demand}.test.{index}"
        population = None
        for seed in valid_seeds(args.seeds):
            arms = [(args.holdout, "cold", 0), (args.holdout, "cold", args.endpoint)]
            if args.legacy_holdout and seed in (20261113, 20261117):
                arms += [(args.legacy_holdout, "baseline", gs) for gs in (0, args.endpoint)]
            for root, arm, gs in arms:
                folder = root / str(seed) / case / f"joint{gs}"
                m, flows, rows, scores = load_arm(folder)
                p = read(folder / "registration.json")
                if p["timing"] != "joint" or p["base"]["training_gs"] != gs or p["base"]["seed"] != seed or len(rows) != 16:
                    raise ValueError("Wrong frozen policy or observation horizon")
                if population is not None and flows != population:
                    raise ValueError("Independent flows differ across arms, seeds or checkpoints")
                population = flows
                endpoint_rows.append(dict(arm=arm, seed=seed, case=case, gs=gs, requests=len(scores),
                    mean_ms=1000*m["task_penalized"], p99_ms=1000*m["p99"], max_ms=1000*max(scores),
                    reward=m["reward"], fees=m["total"], censored=m["censored"], drops=m["dropped"],
                    terminal=m["terminal"], request_sha256=flows["request_identity_sha256"]))
    write(output / "training_windows.csv", windows)
    write(output / "training_summary.csv", statistics)
    write(output / "endpoints.csv", endpoint_rows)
    write(output / "checkpoint_learning.csv", learning)
    write(output / "deployment_probe_windows.csv", probes)
    plot_windows(output, windows)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for arg in ("study", "holdout", "output"):
        cli.add_argument("--"+arg, type=Path, required=True)
    for arg in ("legacy-study", "legacy-prefix", "legacy-holdout"):
        cli.add_argument("--"+arg, type=Path)
    cli.add_argument("--seeds", type=int, nargs="+", default=list(range(20261113,20261118)))
    cli.add_argument("--endpoint", type=int, default=176)
    report(cli.parse_args())
