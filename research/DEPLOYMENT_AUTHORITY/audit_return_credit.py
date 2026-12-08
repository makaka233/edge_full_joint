"""Audit the registered 64-GS paired-return pilot against its identical bare initialization."""

import argparse
import csv
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from research.DEPLOYMENT_AUTHORITY.return_credit import random_basis
from research.D_LEARNED.credit import MAX_SCORE_RMS, PERTURBATION
from research.PAIRED_DISPATCH.prior_free_pilot import POINTS, SEEDS, training_rows


def read(path):
    return json.loads(path.read_bytes())


def lines(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def check(condition, message):
    if not condition:
        raise ValueError(message)


def check_fit(update, pairs, seed, expected_amplitude=None):
    period = update["period"]
    amplitude = update.get("perturbation", PERTURBATION)
    check(np.isfinite(amplitude) and amplitude > 0 and (expected_amplitude is None or amplitude == expected_amplitude),
          "Measured perturbation differs from the registered amplitude")
    check(update["gs"] == period and update["cycle"] == -1, "Wrong pre-timing update clock")
    check(len(pairs) == 14, "Expected seven matched directions per training opening")
    basis = np.array(update["basis"])
    np.testing.assert_allclose(basis, random_basis(seed, -1, period, 12), rtol=0, atol=1e-12)
    np.testing.assert_allclose(basis.T @ basis, np.eye(7), rtol=0, atol=1e-12)
    check(update["score_change_rms"] <= MAX_SCORE_RMS + 1e-10, "Unbounded score increment")

    physical_windows = 1
    unique_rewards = []
    outcomes = []
    for i, case in enumerate(update["cases"]):
        sample = sorted((r for r in pairs if r["case"] == case), key=lambda r: r["direction"])
        check([r["direction"] for r in sample] == list(range(7)), "Missing registered direction")
        unique = {}
        for r, delta in zip(sample, update["raw_reward_delta"][i], strict=True):
            check(r["opening"] == i + 1, "Wrong physical opening")
            plus, minus = r["plus"], r["minus"]
            check(all(plus[k] == minus[k] for k in ("trace", "requests", "prefix")), "Unmatched histories")
            for branch in (plus, minus):
                check(len(branch["trace"]) == len(branch["rewards_by_period"]) == 2, "Missing settlement")
                np.testing.assert_allclose(branch["reward"], np.mean(branch["rewards_by_period"]), atol=1e-12, rtol=0)
                prior = unique.setdefault(branch["matrix"], branch)
                check(prior == branch, "A duplicated layout has conflicting physical logs")
            np.testing.assert_allclose([r["reward_delta"], delta], plus["reward"] - minus["reward"], rtol=0, atol=1e-12)
        physical_windows += len(unique) * (2 + i)
        for branch in unique.values():
            unique_rewards.extend(branch["rewards_by_period"])
            outcomes.append(branch)
    check(physical_windows == update["auxiliary_physical_windows"], "Incorrect simulator cost")
    differences = np.array(update["raw_reward_delta"])
    products = differences[0] * differences[1]
    complete_health = all("censored" in branch for branch in outcomes)
    return dict(gs=period, probe_amplitude=amplitude, pairs=len(pairs), physical_windows=physical_windows,
                auxiliary_p05_raw_reward=float(np.quantile(unique_rewards, .05)),
                auxiliary_censored=sum(sum(b["censored"]) for b in outcomes) if complete_health else None,
                auxiliary_dropped=sum(sum(b["dropped"]) for b in outcomes) if complete_health else None,
                auxiliary_peak_boundary_backlog=max(max(b["backlog_out"]) for b in outcomes) if complete_health else None,
                auxiliary_total_terminal_backlog=sum(b["terminal_backlog"] for b in outcomes) if complete_health else None,
                direction_agreement=int(np.sum(products > 0)), direction_disagreement=int(np.sum(products < 0)),
                median_abs_branch_difference=float(np.median(np.abs(differences))),
                nonzero_differences=sum(r["reward_delta"] != 0 for r in pairs),
                auxiliary_unique_settled_windows=len(unique_rewards),
                auxiliary_settled_severe=sum(r <= -20 for r in unique_rewards),
                auxiliary_settled_worst_reward=min(unique_rewards),
                realized_score_rms=update["score_change_rms"])


def write_csv(path, rows):
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, rows[0])
        writer.writeheader()
        writer.writerows(rows)


def audit(root, bare, first_diagnostic=None):
    registration = read(root / "registration.json")
    amplitude = registration.get("return_probe_amplitude", PERTURBATION)
    detailed = []
    main_rows = training_rows(root, "return_only")
    comparator_rows = training_rows(bare, "return_only")
    check(len(main_rows) == 128, "Wrong main training exposure")
    result = {}
    for seed in SEEDS:
        worker = root / "training" / "workers" / "paired" / str(seed)
        updates = lines(worker / "return_deployment_updates.jsonl")
        pairs = lines(worker / "return_deployment_pairs.jsonl")
        check([u["gs"] for u in updates] == [32, 64] and len(pairs) == 28, "Wrong refit or branch count")
        check(not (worker / "online_deployment.jsonl").exists(), "Unexpected engineered auxiliary deployment update")
        audits = [check_fit(u, [p for p in pairs if p["period"] == u["period"]], seed, amplitude) for u in updates]
        seen = set()
        for p in pairs:
            for sign in ("plus", "minus"):
                b = p[sign]
                key = (p["period"], p["case"], b["matrix"])
                if key in seen:
                    continue
                seen.add(key)
                for k, reward in enumerate(b["rewards_by_period"]):
                    detailed.append(dict(seed=seed, fit_gs=p["period"], case=p["case"], opening=p["opening"],
                        direction=p["direction"], sign=sign, layout=b["matrix"], settled_period=p["opening"] + k,
                        reward=reward, severe=int(reward <= -20), requests=b["requests"][k], trace=b["trace"][k],
                        censored=b.get("censored", [None, None])[k], dropped=b.get("dropped", [None, None])[k],
                        backlog_out=b.get("backlog_out", [None, None])[k],
                        terminal_backlog=b.get("terminal_backlog") if k == len(b["rewards_by_period"]) - 1 else None))
        if first_diagnostic is not None:
            frozen_pairs = lines(first_diagnostic / str(seed) / "return_deployment_pairs.jsonl")
            measured = read(first_diagnostic / str(seed) / "measurement.json")
            check(measured["perturbation"] == amplitude and measured["D_before"] == updates[0]["D_before"],
                  "Initial independent diagnostic used a different model or amplitude")
            for frozen, fitted in zip(frozen_pairs, [p for p in pairs if p["period"] == 32], strict=True):
                for k in ("case", "direction", "opening", "reward_delta"):
                    check(fitted[k] == frozen[k], "First fit differs from independently measured opening")
                for side in ("plus", "minus"):
                    check(all(fitted[side][k] == v for k, v in frozen[side].items()),
                          "First fitted branch differs from independent physical replay")
        for gs in POINTS:
            snapshot = root / "snapshots" / str(seed) / f"{gs}.pt"
            meta = read(snapshot.with_suffix(".json"))
            control = read(bare / "snapshots" / str(seed) / f"{gs}.json")
            check(sha256(snapshot.read_bytes()).hexdigest() == meta["checkpoint_sha256"], "Snapshot SHA differs")
            check(meta.get("return_probe_amplitude", PERTURBATION) == amplitude, "Snapshot has a different physical amplitude")
            check(meta["return_only_credit"] and meta["deployment_specification"] == control["deployment_specification"],
                  "Deployment registrations differ")
            check(meta["scheduler_specification"] == control["scheduler_specification"], "Scheduler registrations differ")
            if gs <= 32:
                compare_keys = control["hashes"].keys() - ({"D"} if gs == 32 else set())
                check(all(meta["hashes"][k] == control["hashes"][k] for k in compare_keys), "Pre-refit policies differ")
                check(meta["counts"] == control["counts"], "Pre-refit native counters differ")
            if gs in (32, 64):
                u = next(update for update in updates if update["gs"] == gs)
                check(u["D_after"] == meta["hashes"]["D"], "Snapshot omitted measured update")
                if gs == 32:
                    check(u["D_before"] == control["hashes"]["D"], "First update received a different native actor")
        episode_folder = root / "training" / "episodes" / "paired" / str(seed) / "training"
        episodes = [read(p) for p in episode_folder.glob("*.json")]
        terminal = {e["meta"]["training_start"] + len(e["rows"]): e["summary"]["terminal_backlog"] for e in episodes
                    if e["meta"]["training_start"] < 64}
        check(len(terminal) == 8 and None not in terminal.values(), "Incomplete physical episode boundaries")
        rows = [r for r in main_rows if r["seed"] == seed]
        check([r for r in rows if r["gs"] <= 32] ==
              [r for r in comparator_rows if r["seed"] == seed and r["gs"] <= 32],
              "Main physical input or outcome differs before the first return-only update")
        for r in rows:
            r["episode_terminal_backlog"] = terminal.get(r["gs"])
        receipt = read(worker / "finished.json")
        check(receipt["checkpoint_gs"] == 64 and not receipt["stopped"] and receipt["return_only_credit"],
              "Seed did not complete the registered treatment")
        joint_basis = np.concatenate([np.asarray(u["basis"]) for u in updates], axis=1)
        check(receipt.get("return_probe_amplitude", PERTURBATION) == amplitude, "Wrong receipt amplitude")
        result[str(seed)] = dict(native_counts=receipt["counts"], probe_amplitude=amplitude,
                                 main_total_episode_terminal_backlog=sum(terminal.values()),
                                 main_p05_raw_reward=float(np.quantile([r["reward"] for r in rows], .05)),
                                 main_peak_boundary_backlog=max(r["backlog"] for r in rows),
                                 cumulative_standardized_coefficient_basis_rank=int(np.linalg.matrix_rank(joint_basis)),
                                 main_severe=sum(r["severe"] for r in rows),
                                 main_censored=sum(r["censored"] for r in rows), main_dropped=sum(r["dropped"] for r in rows),
                                 main_worst_reward=min(r["reward"] for r in rows), fits=audits)
    write_csv(root / "training_risk_windows.csv", main_rows)
    write_csv(root / "auxiliary_risk_windows.csv", detailed)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--bare", type=Path, required=True)
    parser.add_argument("--first-diagnostic", type=Path)
    args = parser.parse_args()
    result = audit(args.root, args.bare, args.first_diagnostic)
    output = args.root / "credit_verification.json"
    output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(output)
