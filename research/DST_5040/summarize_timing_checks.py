"""Summarize exact two-arm comparisons and validate current gate decisions against paired outcomes."""
import argparse
from collections import defaultdict
import csv
import json
from pathlib import Path
from statistics import mean, median


def read_json(path):
    return json.loads(path.read_bytes())


def read_lines(path):
    with path.open() as stream:
        for line in stream:
            yield json.loads(line)


def save_csv(destination, rows):
    with destination.open("x", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def exact_rows(root):
    comparisons = []
    for f in sorted(root.glob("*/exact.json")):
        d = read_json(f)
        if not d["original_two_window_exact"]:
            raise ValueError(f"Two-window reconstruction failed in {f}")
        short = d["results"]["2"]["arms"]
        positive = short[1]["reward_sum"] > short[0]["reward_sum"]
        for hold, result in d["results"].items():
            metrics = []
            for arm in result["arms"]:
                windows = arm["rows"]
                n = sum(r["requests"] for r in windows)
                ms = sum(r["requests"] * r["e2e_penalized"] for r in windows) * 1000 / n
                metrics.append((mean(r["reward_raw"] for r in windows), ms))
            comparisons.append(dict(seed=d["seed"], cycle=d["cycle"], period=d["opening"], horizon=int(hold),
                                    original_positive_keep=positive and d["original_redeploy_probability"] < .5,
                                    delta_reward=metrics[1][0] - metrics[0][0], delta_ms=metrics[1][1]-metrics[0][1]))
    keys = {(r["seed"], r["cycle"], r["horizon"]) for r in comparisons}
    if len(comparisons) != 30 or keys != {(s, c, h) for s in range(20261113, 20261118)
                                         for c in (2, 5) for h in (2, 8, 16)}:
        raise ValueError("Incomplete exact historical comparison set")
    return comparisons


def gate_rows(horizon_root, scores_root):
    scores = {}
    measured = {}
    for seed in range(20261113, 20261118):
        sf = scores_root / str(seed)
        if read_json(sf / "complete.json")["seed"] != seed:
            raise ValueError("Score receipt seed mismatch")
        for r in read_lines(sf / "scores.jsonl"):
            key = (r["seed"], r["cycle"], r["period"])
            if r["seed"] != seed or key in scores:
                raise ValueError(f"Invalid timing score key {key}")
            scores[key] = r
        for cycle in range(2, 6):
            hf = horizon_root / f"{seed}_c{cycle}"
            if read_json(hf / "complete.json")["cycle"] != cycle:
                raise ValueError("Branch receipt cycle mismatch")
            for r in read_lines(hf / "openings.jsonl"):
                key = (r["seed"], r["cycle"], r["period"])
                if key in measured or key[:2] != (seed, cycle):
                    raise ValueError(f"Invalid paired outcome key {key}")
                measured[key] = r
    if scores.keys() != measured.keys() or len(scores) != 220:
        raise ValueError(f"Unequal or incomplete score and outcome populations: {len(scores)}, {len(measured)}")
    rows = []
    for key in sorted(scores):
        s, m = scores[key], measured[key]
        if any(s[k] != m[k] for k in ("opening_state", "old_matrix", "proposed_matrix")):
            raise ValueError(f"Gate readout and interventions used different openings: {key}")
        for hold, arms in m["horizons"].items():
            keep, redeploy = (a["metrics"] for a in arms)
            rows.append(dict(seed=key[0], cycle=key[1], period=key[2], horizon=int(hold), sample=m["sample"],
                             current_greedy_redeploy=s["greedy_redeploy"], q_gap=s["q_redeploy"]-s["q_keep"],
                             delta_reward=redeploy["raw_reward"]-keep["raw_reward"],
                             delta_ms=redeploy["penalized_ms"]-keep["penalized_ms"],
                             delta_total_cost=(redeploy["hold_cost"] + redeploy["switch_cost"]
                                               - keep["hold_cost"] - keep["switch_cost"])))
    return rows


def run(args):
    exact = exact_rows(args.exact)
    gate = gate_rows(args.horizon, args.scores)
    args.output.mkdir(exist_ok=False, parents=True)
    save_csv(args.output / "exact_comparisons.csv", exact)
    save_csv(args.output / "current_gate_vs_physics.csv", gate)
    for per_seed, filename in [(False, "current_gate_summary.csv"), (True, "current_gate_by_seed.csv")]:
        groups = defaultdict(list)
        for row in gate:
            group = (row["sample"], row["horizon"], row["seed"] if per_seed else "all")
            groups[group].append(row)
        stats = []
        for (sample, hold, seed), rows in sorted(groups.items()):
            benefit = [r for r in rows if r["delta_reward"] > 0]
            missed = [r for r in benefit if not r["current_greedy_redeploy"]]
            wrong_accepts = [r for r in rows if r["current_greedy_redeploy"] and r["delta_reward"] <= 0]
            stats.append(dict(
                sample=sample, horizon=hold, seed=seed, n=len(rows), gain=len(benefit),
                greedy_redeploy=sum(r["current_greedy_redeploy"] for r in rows),
                greedy_keep_despite_gain=len(missed), greedy_redeploy_despite_nongain=len(wrong_accepts),
                missed_with_lower_e2e_and_cost=sum(r["delta_ms"] < 0 and r["delta_total_cost"] < 0 for r in missed),
                median_missed_delta_reward=median(r["delta_reward"] for r in missed) if missed else None,
            ))
        save_csv(args.output / filename, stats)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("horizon", "scores", "exact", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    run(parser.parse_args())
