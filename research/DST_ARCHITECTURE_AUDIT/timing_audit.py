"""Compare T labels, input representation and action gain on archived physical pairs.

Usage: python timing_audit.py --inputs <directory containing improvement-inputs,
improvement-run and resume-s-study> --output <directory>. Reading the original
PyTorch checkpoints requires torch. Once exported, --observations observations.json.gz
reruns the complete numerical comparison with just NumPy.
"""
import argparse
import csv
import gzip
import io
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np

SEEDS = range(20261113, 20261118)
FEATURES = ("stage_median", "stage_p90", "stage_p99", "stage_maximum", "node_mean",
            "node_p90", "node_maximum", "mean_route_gain", "replica_log_ratio")


def json_lines(path):
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def add_pair(row, pair):
    old, new = (np.unpackbits(np.frombuffer(bytes.fromhex(pair[key]), dtype=np.uint8)).reshape(28, 32)
                for key in ("old_matrix", "proposed_matrix"))
    old_counts, new_counts = old.sum(1), new.sum(1)
    keep, deploy = [arm["rows"] for arm in pair["arms"]]
    for rows, key in [(keep, "old_matrix"), (deploy, "proposed_matrix")]:
        assert len(rows) == 2 and all(r["active_matrix"] == pair[key] for r in rows)
    assert [(r["requests"], r["trace_sha256"]) for r in keep] == [
        (r["requests"], r["trace_sha256"]) for r in deploy]
    measured = np.mean([r["reward_raw"] for r in deploy]) - np.mean([r["reward_raw"] for r in keep])
    fee = np.mean([k["holding_cost"] + k["switch_cost"] - d["holding_cost"] - d["switch_cost"]
                   for k, d in zip(keep, deploy, strict=True)])
    np.testing.assert_allclose([measured, fee], [row["y"], row["fee"]], atol=1e-8)
    return dict(**row, stage=(np.log1p(new_counts) - np.log1p(old_counts)).tolist(),
                old_count=int(old.sum()), new_count=int(new.sum()),
                actual_greedy=bool(pair["probability"] > .5),
                delay_ms=float(1000 * (np.mean([r["e2e_penalized"] for r in deploy])
                                       - np.mean([r["e2e_penalized"] for r in keep]))))



def verify_optimizer(start, updates, heldout):
    """Reconstruct the production gap using only earlier completed paired gradients."""
    assert len(heldout) == len(updates) == 21
    agent = start["state"]["t"]
    coef = agent["online"]["correction"].numpy().astype(float).copy()
    scales = agent["online"]["paired_layout_scales"].numpy().astype(float)
    price = agent["online"]["reward_scale"].item()
    opt = agent["optimizer"]["param_groups"][-1]
    assert len(opt["params"]) == 1 and opt["params"][0] not in agent["optimizer"]["state"]
    assert not opt["weight_decay"] and not opt["amsgrad"]
    b1, b2 = opt["betas"]
    m, v = np.zeros_like(coef), np.zeros_like(coef)
    for t, (row, update) in enumerate(zip(heldout, updates, strict=True), start=1):
        info = update["t_paired_log"]
        assert update["period"] == 8*t and 8*t-8 < row["period"] < 8*t
        assert info["source"] == "factual_with_paired_gap"
        x = np.array(row["x"]) / scales
        if t == len(heldout):
            final_opening_head = coef.copy()
        raw_prediction = float(x @ coef + row["fee"])
        logged = info["paired_predicted_gap"] * price
        raw_target = info["paired_target_gap"] * price
        np.testing.assert_allclose(raw_target, row["y"], atol=2e-6)
        np.testing.assert_allclose(raw_prediction, logged, atol=2e-6)
        assert (logged > 0) == row["actual_greedy"]
        row.update(recorded_score=logged, reconstructed_score=raw_prediction)
        gradient = np.clip((raw_prediction - raw_target) / price, -1, 1) * x / price
        gradient *= min(1., 5. / (1e-6 + info["gradient"]))
        m = b1 * m + (1 - b1) * gradient
        v = b2 * v + (1 - b2) * gradient ** 2
        coef -= opt["lr"] * (m / (1-b1**t)) / (np.sqrt(v / (1-b2**t)) + opt["eps"])
    return final_opening_head


def read_inputs(root):
    import torch
    records = []
    for seed in SEEDS:
        src = root / "improvement-inputs/inputs" / str(seed)
        pairs = {(cycle, v["period"]): v for cycle in range(2, 6)
                 for v in json_lines(src / f"pairs.{cycle}.jsonl")}
        table = root / "improvement-run/T" / str(seed) / "opening_predictions.csv"
        with table.open() as stream:
            for r in csv.DictReader(stream):
                cycle, period = int(r["cycle"]), int(r["period"])
                row = dict(seed=seed, cycle=cycle, period=period, group="archive",
                           x=[float(r[name]) for name in FEATURES], fee=float(r["fee_gain"]),
                           y=float(r["measured"]), archived_estimate=float(r["estimated"]))
                pair = pairs[cycle, period]
                assert r["version"] == pair["ds_version"]
                records.append(add_pair(row, pair))

        study = root / "resume-s-study/learn/workers/paired" / str(seed)
        checkpoint = torch.load(study / "last.pt", map_location="cpu", weights_only=False, mmap=True)
        assert checkpoint["checkpoint_gs"] == 2048 and checkpoint["seed"] == seed
        history = checkpoint["state"]["t"]["paired_fit_history"]
        assert history["seen"] == 84
        rows = {r["period"]: r for r in history["rows"] if r["block"][0] == 5}
        pairs = json_lines(study / "pairs.5.jsonl")
        assert len(rows) == len(pairs) == 21
        heldout = []
        for pair in pairs:
            r = rows[pair["period"]]
            row = dict(seed=seed, cycle=5, period=r["period"], group="s_learning",
                       x=r["features"], fee=r["fee_gain"], y=r["measured"])
            heldout.append(add_pair(row, pair))
        start = torch.load(root / "resume-s-study/start" / f"{seed}.pt",
                           map_location="cpu", weights_only=False, mmap=True)
        assert start["checkpoint_gs"] == 1712 and start["seed"] == seed
        spec = json.loads((root / "improvement-run/T" / str(seed) / "calibration.json").read_text())
        weights = start["state"]["t"]["online"]
        for k, values in (("paired_layout_scales", spec["scales"]), ("correction", spec["coefficients"])):
            np.testing.assert_array_equal(weights[k].numpy(), np.array(values, dtype=np.float32))
        verify_optimizer(start, json_lines(study / "updates.jsonl"), heldout)
        records.extend(heldout)

    index = {(r["seed"], r["cycle"], r["period"]): r for r in records if r["group"] == "archive"}
    archive = root / "improvement-inputs/DST_1712_frozen_controls.zip"
    with ZipFile(archive) as z, z.open("horizon/candidate_outcomes.csv") as stream:
        for pair in csv.DictReader(io.TextIOWrapper(stream)):
            if not pair["delta_raw_reward_8"]:
                continue
            key = tuple(int(pair[k]) for k in ("seed", "cycle", "period"))
            r = index[key]
            np.testing.assert_allclose(r["y"], float(pair["archived_reward_delta_2"]), atol=1e-8)
            r["stratum"] = pair["sample"]
            for h in (2, 8):
                r[f"h{h}"] = float(pair[f"delta_raw_reward_{h}"])
                r[f"fee{h}"] = -float(pair[f"delta_total_cost_{h}"]) / h
                r[f"ms{h}"] = float(pair[f"delta_penalized_ms_{h}"])
    return records


def ridge_prediction(train, test, augmented=False, y="y", fee="fee"):
    def matrix(rows):
        return np.array([r["x"] + (r["stage"] if augmented else []) for r in rows])
    x = matrix(train)
    scales = np.sqrt((x * x).mean(0))
    scales[scales <= np.finfo(float).eps] = 1
    design = x / scales
    target = np.array([r[y] - r[fee] for r in train])
    coef = np.linalg.solve(design.T @ design + np.eye(design.shape[1]), design.T @ target)
    return (matrix(test) / scales) @ coef + np.array([r[fee] for r in test])


def evaluate(rows, predictions, outcomes, delays):
    actual = np.asarray(outcomes, dtype=float)
    scores = np.asarray(predictions)
    actions = scores > 0
    chosen = actions * actual
    positive = actual > 0
    return dict(n=len(rows), positive=int(positive.sum()), accept=int(actions.sum()),
                tp=int((actions & positive).sum()), fp=int((actions & ~positive).sum()),
                mean_gain_vs_keep=float(chosen.mean()), oracle_gain=float(np.maximum(actual, 0).mean()),
                regret=float(np.mean(np.maximum(actual, 0) - chosen)),
                mean_ms_vs_keep=float(np.mean(actions * np.asarray(delays))),
                mae=None if scores.dtype == bool else float(np.abs(actual - scores).mean()),
                label_min=float(actual.min()), label_max=float(actual.max()))


def run(records):
    results, openings = [], []
    for seed in SEEDS:
        old = sorted([r for r in records if r["seed"] == seed and r["group"] == "archive"],
                     key=lambda r: (r["cycle"], r["period"]))
        train = [r for r in old if r["cycle"] <= 4]
        assert len(train) == 63
        for group in ("archive", "s_learning"):
            test = sorted([r for r in records if r["seed"] == seed and r["cycle"] == 5
                           and r["group"] == group], key=lambda r: r["period"])
            fixed = ridge_prediction(train, test)
            if group == "archive":
                np.testing.assert_allclose(fixed, [r["archived_estimate"] for r in test], atol=1e-10)
            live = [ridge_prediction((train + test[:i])[-63:], [r])[0] for i, r in enumerate(test)]
            preds = dict(recorded_greedy=[r["actual_greedy"] for r in test],
                         fixed9=fixed, fixed9plus28=ridge_prediction(train, test, True),
                         rolling9=live)
            if group == "s_learning":
                preds["recorded_greedy"] = [r["recorded_score"] for r in test]
            for name, scores in preds.items():
                results.append(dict(seed=seed, group=group, model=name, **evaluate(
                    test, scores, [r["y"] for r in test], [r["delay_ms"] for r in test])))
            for i, row in enumerate(test):
                openings.append(dict(seed=seed, cycle=5, period=row["period"], group=group,
                                     y=row["y"], fee=row["fee"], old_count=row["old_count"],
                                     new_count=row["new_count"], **{k: float(v[i]) for k, v in preds.items()}))

        selected = [r for r in old if "h8" in r]
        train_h = [r for r in selected if r["cycle"] <= 4]
        test_h = [r for r in selected if r["cycle"] == 5]
        # Match label source, time, opening and feature set. Costs in both cases
        # are mean fees per window; the longer hold amortizes its switch over 8.
        scores = {f"trained_h{h}": ridge_prediction(train_h, test_h, y=f"h{h}", fee=f"fee{h}")
                  for h in (2, 8)}
        scores["hindsight_h2"] = [r["h2"] > 0 for r in test_h]
        scores["hindsight_h8"] = [r["h8"] > 0 for r in test_h]
        for name, predicted in scores.items():
            results.append(dict(seed=seed, group="selected_h8", model=name, **evaluate(
                test_h, predicted, [r["h8"] for r in test_h], [r["ms8"] for r in test_h])))
        for i, row in enumerate(test_h):
            openings.append(dict(seed=seed, cycle=5, period=row["period"], group="selected_h8",
                                 stratum=row["stratum"], h2=row["h2"], h8=row["h8"],
                                 ms8=row["ms8"], **{k: float(v[i]) for k, v in scores.items()}))
    return results, openings


def write_rows(path, rows):
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, keys)
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--inputs", type=Path)
    group.add_argument("--observations", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    if args.inputs:
        records = read_inputs(args.inputs)
        with gzip.open(args.output / "timing_observations.json.gz", "wt") as f:
            json.dump(records, f, allow_nan=False, separators=(",", ":"))
    else:
        with gzip.open(args.observations, "rt") as f:
            records = json.load(f)
    results, openings = run(records)
    write_rows(args.output / "timing_metrics_by_seed.csv", results)
    write_rows(args.output / "timing_heldout_predictions.csv", openings)


if __name__ == "__main__":
    main()
