"""Audit the autonomous four-arm evaluations, write paired comparisons and draw raw trajectories."""
import argparse
import csv
import json
import math
from pathlib import Path
from statistics import mean, median

ARMS = ("baseline", "D", "T", "DT")
SEEDS = range(20261113, 20261118)
FAULTS = ("severe", "censored", "dropped", "terminal")
QUANTITIES = ("reward", "e2e_ms", "p99_ms", "total_cost", "holding", "switch", "initial",
              "mean_replicas", "initial_replicas", "mean_proposed_replicas", "redeploy", "changes")
COLORS = ("#222222", "#0072b2", "#d55e00", "#009e73")


def csv_file(path, rows):
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def read_arm(root, seed, case, arm, *, folder=None):
    if folder is None:
        folder = root / str(seed) / case / arm
    model = json.loads((folder / "registration.json").read_bytes())
    flows = json.loads((folder / "flows.json").read_bytes())
    metrics = json.loads((folder / "metrics.json").read_bytes())
    with (folder / "periods.jsonl").open(encoding="utf-8") as stream:
        periods = [json.loads(line) for line in stream]
    if ((model["seed"], model["arm"], model["case_name"]) != (seed, arm, case)
            or model["training"] or model["policy"] != "joint" or model["periods"] != 168
            or [r["period"] for r in periods] != list(range(1,169))
            or len(flows["external_step_hashes"]) != 168):
        raise RuntimeError(f"Incomplete or mislabeled evaluation: {folder}")
    if (periods[0]["action"] != "BOOTSTRAP" or any(r["action"] not in {"KEEP", "REDEPLOY"}
            for r in periods[1:]) or any(
            (r["active_matrix"] != (r["old_matrix"] if r["action"] == "KEEP" else r["candidate_matrix"]))
            for r in periods)):
        raise ValueError(f"Applied deployment does not match autonomous action: {folder}")
    if (sum(r["requests"] for r in periods) != metrics["requests"]
            or not math.isclose(mean(r["reward_raw"] for r in periods), metrics["reward"], abs_tol=1e-10)
            or not math.isclose(metrics["total"], metrics["holding"] + metrics["switch"] + metrics["initial"],
                                abs_tol=1e-10)):
        raise ValueError(f"Accounting mismatch: {folder}")
    summary = dict(case=case, seed=seed, arm=arm, requests=metrics["requests"],
                   reward=metrics["reward"], e2e_ms=1000*metrics["task_penalized"],
                   p99_ms=1000*metrics["p99"], total_cost=metrics["total"],
                   holding=metrics["holding"], switch=metrics["switch"], initial=metrics["initial"],
                   mean_replicas=mean(sum(r["active_replicas"]) for r in periods),
                   initial_replicas=sum(periods[0]["active_replicas"]),
                   mean_proposed_replicas=mean(int(r["candidate_matrix"],16).bit_count() for r in periods),
                   redeploy=metrics["redeploy"], changes=metrics["changes"], worst=metrics["worst_reward"],
                   **{k:metrics[k] for k in FAULTS})
    return summary, model, flows, periods


def plot_raw(rows, cases, out, *, arms=ARMS, labels=("Original", "D update", "T update", "D + T")):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    for field, title, unit in [("reward_raw", "Raw system reward", "Raw reward"),
                               ("e2e_penalized", "Request-weighted E2E", "E2E (ms)")]:
        fig, axes = plt.subplots(len(SEEDS), len(cases), squeeze=False, sharex=True,
                                 figsize=(5.1*len(cases), 10.5), constrained_layout=True)
        for i, seed in enumerate(SEEDS):
            for j, case in enumerate(cases):
                ax = axes[i,j]
                for arm, label, color in zip(arms, labels, COLORS, strict=True):
                    points = rows[seed, case, arm]
                    scale = 1000 if field == "e2e_penalized" else 1
                    ax.plot([p["period"] for p in points], [scale*p[field] for p in points],
                            color=color, label=label, linewidth=.7, alpha=.85)
                ax.set_title(f"{case}  ·  {seed}", fontsize=10)
                ax.set_xlim(1,168)
                ax.grid(axis="y", alpha=.18)
                if j == 0:
                    ax.set_ylabel(unit)
                if i == len(SEEDS)-1:
                    ax.set_xlabel("Independent evaluation period")
        fig.suptitle(f"{title} on autonomous 168-period evaluations", fontsize=14)
        axes[0,0].legend(fontsize=7, ncol=2)
        fig.savefig(out / f"raw_{field}.png", dpi=160)
        plt.close(fig)


def summarize(root, output, cases):
    output.mkdir(parents=True, exist_ok=True)
    table, paired, means, periods_by_key, flow_by_case = [], [], [], {}, {}
    policy_by_seed_arm = {}
    for case in cases:
        for seed in SEEDS:
            records, metadata = {}, {}
            for arm in ARMS:
                row, model, flows, periods = read_arm(root, seed, case, arm)
                if flow_by_case.setdefault(case, flows) != flows:
                    raise AssertionError(f"External requests differ at {seed}/{case}/{arm}")
                policy_identity = (model["checkpoint"]["sha256"], model["active_hashes"], model["artifact_sha256"])
                if policy_by_seed_arm.setdefault((seed, arm), policy_identity) != policy_identity:
                    raise AssertionError(f"Different frozen policy across demand cases for {seed}/{arm}")
                records[arm], metadata[arm] = row, model
                periods_by_key[seed, case, arm] = periods
                table.append(row)
            original = metadata["baseline"]
            for arm in ARMS:
                model = metadata[arm]
                if (model["original_hashes"] != original["original_hashes"]
                        or model["checkpoint"]["sha256"] != original["checkpoint"]["sha256"]
                        or model["active_hashes"]["S_online"] != original["active_hashes"]["S_online"]
                        or model["active_hashes"]["S_target"] != original["active_hashes"]["S_target"]):
                    raise ValueError("Base or frozen scheduler differs across arms")
                for component in ("D", "T"):
                    if component in arm:
                        if model["artifact_sha256"][component] != metadata["DT"]["artifact_sha256"][component]:
                            raise ValueError(f"Different {component} updates in joint and isolated arms")
                    elif model["active_hashes"][component] != original["original_hashes"][component]:
                        raise ValueError(f"Unexpected {component} change at {seed}/{case}/{arm}")
            for first, second in [("baseline","D"),("baseline","T"),("baseline","DT"),("D","DT"),("T","DT")]:
                a,b = records[first],records[second]
                paired.append(dict(case=case,seed=seed,first=first,second=second,
                                   **{k:b[k]-a[k] for k in (*QUANTITIES, *FAULTS)}))
    for case in cases:
        for arm in ARMS:
            sample = [r for r in table if r["case"] == case and r["arm"] == arm]
            means.append(dict(case=case,arm=arm,n=len(sample),
                              **{k:mean(r[k] for r in sample) for k in QUANTITIES},
                              median_e2e_ms=median(r["e2e_ms"] for r in sample),
                              worst_reward=min(r["worst"] for r in sample),
                              within350=sum(r["e2e_ms"]<=350 for r in sample),
                              within400=sum(r["e2e_ms"]<=400 for r in sample),
                              **{k:sum(r[k] for r in sample) for k in FAULTS}))
    csv_file(output/"per_seed.csv", table)
    csv_file(output/"paired.csv", paired)
    csv_file(output/"five_seed_means.csv", means)
    (output/"verified_flows.json").write_text(json.dumps(flow_by_case,indent=2))
    plot_raw(periods_by_key, cases, output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--cases", nargs="+", default=["A", "test2"])
    args = parser.parse_args()
    summarize(args.root, args.output, args.cases)
