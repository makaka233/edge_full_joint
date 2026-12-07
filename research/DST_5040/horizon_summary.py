"""Aggregate frozen short- and long-hold comparisons after all registered runs finish."""
import argparse
from collections import Counter
import csv
import json
from pathlib import Path
from tempfile import NamedTemporaryFile
from statistics import correlation, mean, median


FIELDS = ("raw_reward", "penalized_ms", "p99_ms", "hold_cost", "switch_cost")
SEEDS = range(20261113, 20261118)
CYCLES = range(2, 6)


def flat_opening(obs):
    row = {k: obs[k] for k in ("seed", "cycle", "period", "sample", "historical_action",
                                "original_adoption_probability", "opening_state",
                                "historical_trace_windows_available")}
    row["archived_reward_delta_2"] = obs["original_two_window_rewards"][1] - obs["original_two_window_rewards"][0]
    row["replicas_old"] = int(obs["old_matrix"], 16).bit_count()
    row["replicas_proposed"] = int(obs["proposed_matrix"], 16).bit_count()
    for key, arms in obs["horizons"].items():
        hold = int(key)
        reference = [(r["requests"], r["trace_sha256"]) for r in arms[0]["rows"]]
        if len(arms) != 2 or len(reference) != hold:
            raise ValueError("Incomplete counterfactual arms")
        for a in arms:
            if [(r["requests"], r["trace_sha256"]) for r in a["rows"]] != reference:
                raise ValueError("Unequal physical request streams")
        for name, a in zip(("keep", "redeploy"), arms, strict=True):
            for field in ("requests", "severe", "censored", "dropped", "terminal_backlog", *FIELDS):
                row[f"{name}_{field}_{hold}"] = a["metrics"][field]
        for field in FIELDS:
            row[f"delta_{field}_{hold}"] = arms[1]["metrics"][field] - arms[0]["metrics"][field]
        row[f"delta_total_cost_{hold}"] = row[f"delta_hold_cost_{hold}"] + row[f"delta_switch_cost_{hold}"]
        if hold == 8:
            prefix = [a["continuous_first_two"] for a in arms]
            row["continuous_prefix_delta_reward_2"] = prefix[1]["raw_reward"] - prefix[0]["raw_reward"]
            row["delta_reward_final_six"] = mean(r["reward_raw"] for r in arms[1]["rows"][2:]) - mean(
                r["reward_raw"] for r in arms[0]["rows"][2:])
    return row


def group_metrics(rows):
    eligible = [r for r in rows if "delta_raw_reward_8" in r]
    pos = [r for r in eligible if r["delta_raw_reward_2"] > 0]
    neg = [r for r in eligible if r["delta_raw_reward_2"] <= 0]
    short = [r["delta_raw_reward_2"] for r in eligible]
    long = [r["delta_raw_reward_8"] for r in eligible]
    rank_correlation = (correlation(short, long, method="ranked")
                        if len(set(short)) > 1 and len(set(long)) > 1 else None)
    result = dict(spearman_two_vs_eight_reward_delta=rank_correlation,
        median_gain_change_per_window=median(y-x for x, y in zip(short, long)) if eligible else None,
        total=len(rows), eligible8=len(eligible), actually_redeployed=sum(
            r["historical_action"] == "REDEPLOY" for r in rows),
        frozen2_positive_all=sum(r["delta_raw_reward_2"] > 0 for r in rows),
        frozen2_matches_archived_sign=sum((r["delta_raw_reward_2"] > 0) ==
                                          (r["archived_reward_delta_2"] > 0) for r in rows),
        eligible_latency_improved_8=sum(r["delta_penalized_ms_8"] < 0 for r in eligible),
        eligible_reward_and_latency_improved_8=sum(r["delta_penalized_ms_8"] < 0 and
                                                   r["delta_raw_reward_8"] > 0 for r in eligible),
        eligible_reward_latency_p99_improved_8=sum(r["delta_penalized_ms_8"] < 0 and r["delta_p99_ms_8"] < 0
                                                   and r["delta_raw_reward_8"] > 0 for r in eligible),
        frozen2_positive_eligible=len(pos), frozen8_positive=sum(r["delta_raw_reward_8"] > 0 for r in eligible),
        positive2_to_positive8=sum(r["delta_raw_reward_8"] > 0 for r in pos),
        positive2_to_nonpositive8=sum(r["delta_raw_reward_8"] <= 0 for r in pos),
        nonpositive2_to_positive8=sum(r["delta_raw_reward_8"] > 0 for r in neg),
        nonpositive2_to_nonpositive8=sum(r["delta_raw_reward_8"] <= 0 for r in neg),
        new_horizon_final_six_positive=sum(r["delta_reward_final_six"] > 0 for r in eligible),
        eight_window_positive_percent=(
            100 * sum(r["delta_raw_reward_8"] > 0 for r in eligible) / len(eligible) if eligible else None),
        terminal_boundary_2_mean_abs_difference=mean(abs(r["continuous_prefix_delta_reward_2"] -
                  r["delta_raw_reward_2"]) for r in eligible) if eligible else None,
    )
    for horizon in (2, 8):
        for field in (*FIELDS, "total_cost"):
            values = [r[f"delta_{field}_{horizon}"] for r in eligible]
            result[f"mean_delta_{field}_{horizon}"] = mean(values) if values else None
            result[f"median_delta_{field}_{horizon}"] = median(values) if values else None
    return result


def save_csv(file, rows):
    keys = list(dict.fromkeys(k for row in rows for k in row))
    with NamedTemporaryFile(mode="w", dir=file.parent, newline="", delete=False) as out:
        writer = csv.DictWriter(out, keys)
        writer.writeheader()
        writer.writerows(rows)
    Path(out.name).replace(file)


def report(root):
    rows = []
    receipts = []
    for seed in SEEDS:
        for cycle in CYCLES:
            folder = root / f"{seed}_c{cycle}"
            receipt = json.loads((folder / "complete.json").read_text())
            registration = json.loads((folder / "registration.json").read_text())
            if registration["identity"]["seed"] != seed or receipt["cycle"] != cycle:
                raise ValueError(f"Unknown seed/cycle in {folder}")
            openings = [flat_opening(json.loads(line)) for line in (folder / "openings.jsonl").read_text().splitlines()]
            if (len(openings) != receipt["selected"] or
                    sum("delta_raw_reward_8" in r for r in openings) != receipt["eight_window_eligible"]):
                raise ValueError("Missing measured openings")
            rows.extend(openings)
            receipts.append(receipt)
    ids = {(r["seed"], r["cycle"], r["period"]) for r in rows}
    samples = Counter(r["sample"] for r in rows)
    if len(ids) != len(rows) or samples["historical_positive"] != 200 or sum(r["original_pairs"] for r in receipts) != 409:
        raise ValueError("Coverage differs from the registered paused experiment")
    save_csv(root / "candidate_outcomes.csv", rows)
    summaries = []
    for group in sorted(samples):
        group_rows = [r for r in rows if r["sample"] == group]
        for seed in [*SEEDS, None]:
            data = group_rows if seed is None else [r for r in group_rows if r["seed"] == seed]
            summaries.append(dict(group=group, seed=seed or "all", **group_metrics(data)))
    save_csv(root / "horizon_groups.csv", summaries)
    faults = {
        f"{action}_{field}_{h}": sum(r.get(f"{action}_{field}_{h}", 0) for r in rows)
        for action in ("keep", "redeploy") for h in (2, 8)
        for field in ("severe", "censored", "dropped", "terminal_backlog")}
    return dict(sample_sizes=dict(samples), original_pairs=409, faults=faults, summaries=summaries,
                horizon_convention="Independent native 8-second terminal tail for each hold. Candidate-weighted means.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    args = parser.parse_args()
    values = report(args.root)
    with NamedTemporaryFile(mode="w", dir=args.root, delete=False) as out:
        json.dump(values, out, indent=2)
    Path(out.name).replace(args.root / "summary.json")
