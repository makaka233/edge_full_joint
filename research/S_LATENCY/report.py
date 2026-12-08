"""Audit paired scheduling traces and export raw windows, metrics and plots."""
import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from .experiment import paired


def write_csv(path, records):
    with path.open("x", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)


def report(args):
    root = args.runs
    output = args.output
    output.mkdir(parents=True, exist_ok=False)
    windows, totals, fits, deltas = [], [], [], []
    names = ["Original S", "P3", "Physical rule", "Fitted rule", "DDQN (8 GS)", "DDQN (0 GS)", "P3 closed", "DDQN closed", "Fitted closed"]
    suffixes = ["", "p3", "physics", "fit", "neural", "neuralinitial", "p3closed", "neuralclosed", "fitclosed"]
    fig, axes = plt.subplots(2, 2, figsize=(12, 6.8), layout="constrained")
    colors = {"Original S": "#80848a", "P3": "#ae5c05", "DDQN (8 GS)": "#00696c", "Fitted rule": "#5d3aa2"}
    for col, (seed, ref) in enumerate(zip([20261113, 20261117], args.references, strict=True)):
        paths = [ref] + [root / f"{k}{seed%100}" for k in suffixes[1:]]
        identity = paired(paths[:6])
        period_values = {}
        for name, path in zip(names, paths, strict=True):
            flow = json.loads((path/"flows.json").read_bytes())
            if flow["request_identity_sha256"] != identity:
                raise ValueError(f"{path}: different external demand")
            m = json.loads((path/"metrics.json").read_bytes())
            rows = [json.loads(line) for line in (path/"periods.jsonl").read_bytes().splitlines()]
            n = np.array([r["requests"] for r in rows])
            mean = np.array([1000*r["e2e_penalized"] for r in rows])
            reward = np.array([r["reward_raw"] for r in rows])
            if len(rows) != 168 or n.sum() != m["requests"]:
                raise ValueError(f"{path}: incomplete cohort")
            np.testing.assert_allclose([np.average(mean, weights=n), reward.mean()],
                                       [1000*m["task_penalized"], m["reward"]], atol=1e-10, rtol=0)
            total = dict(seed=seed, policy=name, requests=m["requests"], completed=m["completed"],
                         E2E_ms=1000*m["task_penalized"], P99_ms=1000*m["p99"], raw_reward=m["reward"],
                         total_cost=m["total"], changes=m["changes"], censored=m["censored"],
                         dropped=m["dropped"], terminal=m["terminal"], severe=m["severe"],
                         request_identity_sha256=identity)
            totals.append(total)
            for r in rows:
                windows.append(dict(seed=seed, policy=name, **{k:r[k] for k in (
                    "period","action","requests","censored","e2e_penalized","p99","reward_raw",
                    "holding_cost","switch_cost","active_matrix","candidate_matrix")}))
            period_values[name] = (mean, reward, n)
            if name in colors:
                for idx, data in enumerate((mean, reward)):
                    axes[idx,col].plot(range(1,169), data, lw=1, alpha=.9,
                                       color=colors[name], label=name)
        for left, right in (("DDQN (8 GS)", "P3"), ("DDQN (8 GS)", "DDQN (0 GS)"),
                            ("DDQN closed","P3 closed"), ("Fitted closed", "P3 closed"), ("Fitted rule", "P3")):
            x, _, n = period_values[left]
            y = period_values[right][0]
            deltas.append(dict(seed=seed, policy=left, reference=right, windows_lower=int((x<y).sum()),
                               windows_equal=int((x==y).sum()), windows_higher=int((x>y).sum()),
                               mean_delta_ms=float(np.average(x-y,weights=n))))
        record = json.loads((root / f"short{seed%100}" / "training.json").read_bytes())
        for r in record["windows"]:
            fits.append(dict(seed=seed, period=r["period"], requests=r["requests"],
                             raw_reward=r["reward_raw"], mean_e2e_ms=1000*r["e2e_penalized"],
                             P99_ms=1000*r["p99"], updates=r["s_boundary"]["optimizer_steps"],
                             completed_transitions=r["s_boundary"]["completed_transitions"]))
        axes[0,col].set_title(f"Seed {seed}  |  {int(n.sum()):,} requests")
        for idx in (0,1):
            axes[idx,col].set_xlim(1,168)
            axes[idx,col].grid(axis="y", alpha=.2)
            axes[idx,col].set_xlabel("Evaluation period")
    axes[0,0].set_ylabel("Mean request E2E (ms)")
    axes[1,0].set_ylabel("Raw system reward")
    axes[0,0].legend(frameon=False, ncol=2, fontsize=8)
    fig.suptitle("Frozen D/T schedules · all 168 original periods · no smoothing")
    fig.savefig(output/"S_latency_raw.png",dpi=180)
    plt.close(fig)
    fig, axes = plt.subplots(2, 2, figsize=(9,5), layout="constrained")
    for col, seed in enumerate([20261113,20261117]):
        records = [r for r in fits if r["seed"] == seed]
        for row_idx, (field, label) in enumerate((("mean_e2e_ms","Mean request E2E (ms)"),
                                                  ("raw_reward","Raw system reward"))):
            ax = axes[row_idx,col]
            ax.plot([r["period"] for r in records], [r[field] for r in records],
                    marker="o", markersize=4, color="#00696c")
            ax.set_xlabel("Training GS")
            ax.set_ylabel(label)
            ax.grid(axis="y",alpha=.2)
        axes[0,col].set_title(f"Seed {seed}")
    fig.suptitle("Short DDQN training · independent demand · all eight windows")
    fig.savefig(output/"S_training_raw.png",dpi=180)
    plt.close(fig)
    write_csv(output/"metrics.csv", totals)
    write_csv(output/"paired_differences.csv", deltas)
    write_csv(output/"raw_windows.csv", windows)
    write_csv(output/"ddqn_training.csv", fits)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--references", type=Path, nargs=2, required=True)
    p.add_argument("--runs", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    report(p.parse_args())
