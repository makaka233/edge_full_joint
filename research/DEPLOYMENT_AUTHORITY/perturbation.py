"""Measure a smaller deployment perturbation at the same frozen native training openings."""

import argparse
import csv
import json
import os
from tempfile import NamedTemporaryFile
from pathlib import Path

import numpy as np

from edge_joint import matched_service as native
from research.DEPLOYMENT_AUTHORITY.audit_return_credit import check, check_fit, lines
from research.DEPLOYMENT_AUTHORITY.return_credit import online_update
from research.D_LEARNED.evaluate import restored
from scripts.joint_compare_frozen import file_hash
from scripts.prepare_joint_inputs import prepare
from scripts.train_paired_joint import configure


PROTOCOL = json.loads(Path(__file__).with_name("perturbation_protocol.json").read_bytes())


def read(path):
    return json.loads(path.read_bytes())


def write(path, value):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def reference(root, seed):
    worker = root / "training" / "workers" / "paired" / str(seed)
    ref, = [r for r in lines(worker / "return_deployment_updates.jsonl") if r["period"] == 32]
    pairs = [r for r in lines(worker / "return_deployment_pairs.jsonl") if r["period"] == 32]
    check_fit(ref, pairs, seed)
    return ref, pairs


def run_seed(args):
    seed = args.seed
    folder = args.output / str(seed)
    folder.mkdir(exist_ok=False, parents=True)
    configure(folder)
    path = args.bare / "snapshots" / str(seed) / "32.pt"
    learner, identity = restored(path)
    meta = read(path.with_suffix(".json"))
    applied = read(args.reference / "snapshots" / str(seed) / "32.json")
    past, past_pairs = reference(args.reference, seed)
    spec = learner.d.specification()
    check(identity["seed"] == seed and identity["training_gs"] == 32 and
          spec.get("centered_initial_scores") and spec["initial_active_probability"] == .25 and
          not meta.get("return_only_credit"), "Unexpected frozen source model")
    before = learner.hashes()
    check(before["D"] == past["D_before"] and before == meta["hashes"] and
          all(applied["hashes"][k] == v for k, v in before.items() if k != "D"),
          "Historical control started from different weights")
    candidate = native.read("runs/results/EXP112/protocol.json")["candidate"]
    measured = online_update(learner, candidate, folder, -1, 32, diagnostic_perturbation=PROTOCOL["intervention"])
    check(learner.hashes() == before, "Diagnostic altered a model")
    measured.update(gs=32, cycle=-1, period=32, perturbation=PROTOCOL["intervention"], model_updated=False,
                    weights=file_hash(path))
    new_pairs = lines(folder / "return_deployment_pairs.jsonl")
    check_fit(measured, new_pairs, seed)
    for field in ("basis", "cases", "feature_centers", "feature_scales", "D_before"):
        check(measured[field] == past[field], f"Training openings differ in {field}")
    for old, new in zip(past_pairs, new_pairs, strict=True):
        for field in ("case", "period", "opening", "direction"):
            check(old[field] == new[field], f"Different intervention {field}")
        for arm in ("plus", "minus"):
            for field in ("trace", "requests", "prefix"):
                check(old[arm][field] == new[arm][field], f"Different intervention history in {field}")
    write(folder / "measurement.json", measured)


def summary(rows):
    unique = {}
    all_rewards = []
    by_direction = {}
    for seed, r in rows:
        for arm in ("plus", "minus"):
            branch = r[arm]
            unique[seed, r["case"], branch["matrix"]] = branch
            all_rewards.extend(branch["rewards_by_period"])
        by_direction.setdefault((seed, r["direction"]), []).append(r["reward_delta"])
    rewards = [v for branch in unique.values() for v in branch["rewards_by_period"]]
    effects = np.array([r["reward_delta"] for _, r in rows])
    directional = np.array([a * b for a, b in by_direction.values()])
    return dict(pairs=len(rows), unique_settled_windows=len(rewards),
                unique_severe=sum(v <= -20 for v in rewards),
                branch_windows=len(all_rewards), branch_severe=sum(v <= -20 for v in all_rewards),
                worst_raw_reward=min(rewards), p05_raw_reward=float(np.quantile(rewards, .05)),
                decoded_layouts_differ=sum(r["plus"]["matrix"] != r["minus"]["matrix"] for _, r in rows),
                nonzero_reward_contrasts=int(np.count_nonzero(effects)),
                median_abs_reward_contrast=float(np.median(np.abs(effects))),
                agree_across_openings=int((directional > 0).sum()),
                disagree_across_openings=int((directional < 0).sum()),
                ties_across_openings=int((directional == 0).sum()))


def summarize(args):
    amplitudes = (PROTOCOL["reference"], PROTOCOL["intervention"])
    rows = {amplitude: [] for amplitude in amplitudes}
    comparison = []
    sources = {}
    for seed in PROTOCOL["seeds"]:
        old, paired = reference(args.reference, seed)
        folder = args.output / str(seed)
        new = read(folder / "measurement.json")
        fresh = lines(folder / "return_deployment_pairs.jsonl")
        check_fit(new, fresh, seed)
        check(old["D_before"] == new["D_before"] == new["D_after"], "Changed model")
        for amplitude, sample in zip(amplitudes, (paired, fresh), strict=True):
            rows[amplitude].extend((seed, r) for r in sample)
        for a, b in zip(paired, fresh, strict=True):
            keys = ("case", "opening", "direction")
            check(all(a[k] == b[k] for k in keys), "Mismatched physical comparison")
            comparison.append(dict(seed=seed, **{k: a[k] for k in keys},
                                   delta_060=a["reward_delta"], delta_020=b["reward_delta"],
                                   plus_060=a["plus"]["reward"], minus_060=a["minus"]["reward"],
                                   plus_020=b["plus"]["reward"], minus_020=b["minus"]["reward"],
                                   same_sign=int(a["reward_delta"] * b["reward_delta"] > 0),
                                   opposite_sign=int(a["reward_delta"] * b["reward_delta"] < 0)))
        sources[str(seed)] = dict(weights=new["weights"], D_hash=new["D_before"], model_updated=False,
                                  physical_windows_060=old["auxiliary_physical_windows"],
                                  physical_windows_020=new["auxiliary_physical_windows"],
                                  source_060=file_hash(args.reference / "training" / "workers" / "paired" /
                                                       str(seed) / "return_deployment_pairs.jsonl"),
                                  source_020=file_hash(folder / "return_deployment_pairs.jsonl"))
    report = {}
    for seed in [*PROTOCOL["seeds"], "pooled"]:
        groups = {amp: [r for r in sample if seed == "pooled" or r[0] == seed] for amp, sample in rows.items()}
        matched = [v for v in comparison if seed == "pooled" or v["seed"] == seed]
        agreement = sum(v["same_sign"] for v in matched)
        opposition = sum(v["opposite_sign"] for v in matched)
        report[str(seed)] = dict(amplitude_060=summary(groups[amplitudes[0]]),
                                 amplitude_020=summary(groups[amplitudes[1]]), cross_amplitude_pairs=len(matched),
                                 same_sign_between_amplitudes=agreement, opposite_sign_between_amplitudes=opposition,
                                 ties_between_amplitudes=len(matched) - agreement - opposition)
    with (args.output / "paired_directions.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, comparison[0])
        writer.writeheader()
        writer.writerows(comparison)
    write(args.output / "comparison.json", report)
    write(args.output / "verification.json", sources)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bare", type=Path, required=True)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, choices=PROTOCOL["seeds"])
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    registration = args.output / "registration.json"
    if not registration.exists():
        with NamedTemporaryFile("w", dir=args.output, delete=False) as f:
            json.dump(PROTOCOL, f, indent=2)
            temporary = Path(f.name)
        try:
            os.link(temporary, registration)
        except FileExistsError:
            pass
        finally:
            temporary.unlink()
    if read(registration) != PROTOCOL:
        raise ValueError("Register the fixed amplitude diagnostic before running")
    if args.seed is not None:
        prepare()
        run_seed(args)
    else:
        summarize(args)
