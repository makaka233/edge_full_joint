"""Summarize matched, complete native vs learned placement trajectories by population."""
import argparse
import csv
import json
from pathlib import Path
from statistics import mean


METRICS = {
    "mean_ms": ("task_penalized", 1000),
    "p99_ms": ("p99", 1000),
    "reward": ("reward", 1),
    "total": ("total", 1),
    "holding": ("holding", 1),
    "initial": ("initial", 1),
    "switch": ("switch", 1),
    "redeploy": ("redeploy", 1),
    "severe": ("severe", 1),
    "censored": ("censored", 1),
    "dropped": ("dropped", 1),
    "terminal": ("terminal", 1),
}
EVENTS = ("severe", "censored", "dropped", "terminal")


def summarize(root, seeds, cases):
    by_seed = []
    by_case = {}
    for case in cases:
        rows = []
        expected_hashes = None
        for seed in seeds:
            path = root / str(seed) / case / "complete.json"
            result = json.loads(path.read_bytes())
            hashes = result["arrival_hashes"]
            if (result["case"] != case or result["model_seed"] != seed or result["periods"] != 168
                    or len(hashes) != 168 or (expected_hashes is not None and hashes != expected_hashes)):
                raise ValueError(f"{path} is incomplete or has different external demand")
            expected_hashes = hashes
            native, learned = result["native"], result["learned"]
            if native["requests"] != learned["requests"] or native["requests"] <= 0:
                raise ValueError(f"Unmatched request counts in {path}")
            row = {"case": case, "seed": seed, "requests": native["requests"]}
            for metric, (key, scale) in METRICS.items():
                row[f"native_{metric}"] = native[key] * scale
                row[f"learned_{metric}"] = learned[key] * scale
                row[f"delta_{metric}"] = (learned[key] - native[key]) * scale
            rows.append(row)
        averages = {key: mean(row[key] for row in rows)
                    for key in rows[0] if key not in ("case", "seed")}
        averages["mean_improved_seeds"] = sum(row["delta_mean_ms"] < 0 for row in rows)
        averages["reward_improved_seeds"] = sum(row["delta_reward"] > 0 for row in rows)
        averages["p99_improved_seeds"] = sum(row["delta_p99_ms"] < 0 for row in rows)
        averages["safety_noninferior_all_seeds"] = all(row[f"delta_{key}"] <= 0 for row in rows for key in EVENTS)
        averages["passes_case_gate"] = (averages["delta_mean_ms"] < 0 and averages["delta_reward"] > 0
                                        and averages["delta_p99_ms"] <= 0 and averages["safety_noninferior_all_seeds"])
        by_seed.extend(rows)
        by_case[case] = averages
    return by_seed, by_case


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--evaluations", type=Path, required=True, help="Contains <seed>/<case>/complete.json")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seeds", type=int, nargs="+", default=list(range(20261113, 20261118)))
    parser.add_argument("--cases", nargs="+", default=["A", "B", "C"])
    args = parser.parse_args()
    if len(set(args.seeds)) != len(args.seeds) or len(set(args.cases)) != len(args.cases):
        parser.error("Expected distinct seeds and cases")
    rows, cases = summarize(args.evaluations, args.seeds, args.cases)
    args.output.mkdir(parents=True, exist_ok=True)
    with (args.output / "per_seed.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    (args.output / "summary.json").write_text(json.dumps(cases, indent=2, allow_nan=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
