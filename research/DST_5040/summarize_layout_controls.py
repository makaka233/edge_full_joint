"""Summarize complete five-seed crossed placement evaluations at a common checkpoint."""
import argparse
import csv
import json
from pathlib import Path
from statistics import mean, median, stdev


SEEDS = tuple(range(20261113, 20261118))
CASES = ("A", "test2")
ARMS = ("current_low", "history_low", "current_high", "history_high", "historical_599")
CONTRASTS = {
    "positions_at_low_count": ("current_low", "history_low"),
    "positions_at_high_count": ("current_high", "history_high"),
    "expand_preserve_current": ("current_low", "current_high"),
    "expand_historical_positions": ("history_low", "history_high"),
    "combined_four_cell_change": ("current_low", "history_high"),
    "final_expand_on_historical_hosts": ("history_high", "historical_599"),
    "full_historical_reference": ("current_low", "historical_599"),
}
MEASURES = ("e2e_ms", "p99_ms", "reward", "holding", "switching", "initial", "total_cost")
FAULTS = ("severe", "censored", "dropped", "terminal")


def read(path):
    return json.loads(path.read_bytes())


def write_csv(path, rows):
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def extract(folder, arm, registration):
    m = read(folder / arm / "metrics.json")
    periods = read(folder / arm / "periods.json")
    matrix = registration["arms"][arm]["matrix"]
    rows = periods["rows"]
    if not (periods["external_step_hashes"] == registration["reference_flow_hashes"]
            and len(rows) == 168 and rows[0]["action"] == "BOOTSTRAP"
            and all(r["action"] == "KEEP" for r in rows[1:])
            and all(r["active_matrix"] == matrix for r in rows)
            and sum(r["requests"] for r in rows) == m["requests"]):
        raise ValueError(f"Demand, timing or physical deployment differs in {folder}/{arm}")
    return dict(arm=arm, requests=m["requests"], replicas=registration["arms"][arm]["replicas"],
                e2e_ms=1000*m["task_penalized"], p99_ms=1000*m["p99"], reward=m["reward"],
                holding=m["holding"], switching=m["switch"], initial=m["initial"], total_cost=m["total"],
                worst_window_reward=m["worst_reward"],
                **{key: m[key] for key in FAULTS})


def summarize(root):
    per_seed, deltas, geometries = [], [], []
    summaries, effects = [], []
    for case in CASES:
        case_hashes = None
        historical_matrix = None
        for seed in SEEDS:
            folder = root / case / str(seed)
            reg = read(folder / "registration.json")
            if (reg["model"]["seed"] != seed or reg["model"]["training_gs"] != 1712
                    or reg["expansion_quarters"] != 3):
                raise ValueError("Expected the 1712-GS checkpoint with the registered 3/4 expansion")
            hashes = reg["reference_flow_hashes"]
            matrix = reg["arms"]["historical_599"]["matrix"]
            if case_hashes is not None and (hashes != case_hashes or matrix != historical_matrix):
                raise ValueError("Seeds received different arrivals or historical reference layouts")
            case_hashes, historical_matrix = hashes, matrix
            arms = {arm: extract(folder, arm, reg) for arm in ARMS}
            for values in arms.values():
                per_seed.append(dict(case=case, seed=seed, **values))
            paired = {}
            for name, (old, new) in CONTRASTS.items():
                paired[name] = {k: arms[new][k] - arms[old][k] for k in MEASURES}
            pairs = {
                "quantity_mean_of_two_paths": ("expand_preserve_current", "expand_historical_positions"),
                "position_mean_of_two_paths": ("positions_at_low_count", "positions_at_high_count"),
            }
            for name, (first, second) in pairs.items():
                paired[name] = {k: (paired[first][k] + paired[second][k]) / 2 for k in MEASURES}
            paired["interaction_change_in_position_effect"] = {
                k: paired["positions_at_high_count"][k] - paired["positions_at_low_count"][k] for k in MEASURES
            }
            for name, values in paired.items():
                deltas.append(dict(case=case, seed=seed, contrast=name, **values))
            for name, data in reg["comparisons"].items():
                a,b=name.split("__")
                geometries.append(dict(case=case, seed=seed, pair=name, first_replicas=arms[a]["replicas"],
                                       second_replicas=arms[b]["replicas"], hamming=data["hamming"],
                                       shared=data["shared"], first_hosts_replaced=arms[a]["replicas"]-data["shared"],
                                       max_abs_node_change=max(abs(x) for x in data["per_node_replica_delta"]),
                                       nested=data["first_subset_of_second"]))
        for arm in ARMS:
            group = [r for r in per_seed if r["case"] == case and r["arm"] == arm]
            summaries.append(dict(case=case, arm=arm, n=len(group),
                                  **{k: mean(r[k] for r in group) for k in ("replicas", *MEASURES)},
                                  sd_e2e_ms=stdev(r["e2e_ms"] for r in group),
                                  median_e2e_ms=median(r["e2e_ms"] for r in group),
                                  median_reward=median(r["reward"] for r in group),
                                  worst_window_reward=min(r["worst_window_reward"] for r in group),
                                  min_e2e_ms=min(r["e2e_ms"] for r in group),
                                  max_e2e_ms=max(r["e2e_ms"] for r in group),
                                  within350=sum(r["e2e_ms"] <= 350 for r in group),
                                  within400=sum(r["e2e_ms"] <= 400 for r in group),
                                  **{k:sum(r[k] for r in group) for k in FAULTS}))
        for name in dict.fromkeys(r["contrast"] for r in deltas):
            group = [r for r in deltas if r["case"] == case and r["contrast"] == name]
            effects.append(dict(case=case, contrast=name, n=len(group),
                                **{k: mean(r[k] for r in group) for k in MEASURES},
                                e2e_median=median(r["e2e_ms"] for r in group),
                                reward_median=median(r["reward"] for r in group),
                                e2e_min=min(r["e2e_ms"] for r in group),
                                e2e_max=max(r["e2e_ms"] for r in group),
                                latency_down=sum(r["e2e_ms"] < 0 for r in group),
                                reward_up=sum(r["reward"] > 0 for r in group),
                                both_improved=sum(r["e2e_ms"] < 0 and r["reward"] > 0 for r in group)))
    for name, rows in (("per_model",per_seed), ("arm_means",summaries), ("paired_changes",deltas),
                       ("paired_means",effects), ("layout_distances",geometries)):
        write_csv(root / f"{name}.csv", rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True, help="Contains <case>/<seed>/ output directories")
    summarize(parser.parse_args().root)
