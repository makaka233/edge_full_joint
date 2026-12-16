"""Replay committed actions and verify paired evaluation without advancing the DLL."""
import argparse
import json

import numpy as np
import torch

from agents.deployment.feasibility import Feasibility
from agents.deployment.inference import load_weights, sample
from agents.deployment.model import AgentD
from agents.deployment.observation import encode
from training.a2c import cost_targets
from training.environment import load_library, read_catalog
from training.rollout import ROOT, FEEDBACK_ROOT, CENTER_ROOT, digest


@torch.no_grad()
def verify(folder, catalog):
    saved = torch.load(folder / "checkpoint.pt", map_location="cpu", weights_only=False)
    result = json.loads((folder / "results.json").read_text("utf-8"))
    assert saved["updates"] == result["updates"] and saved["tick"] == result["boundaries"]
    manifest = saved["manifest"]
    assert manifest["dll_sha256"] == digest(folder.parent / "engine.dll")
    cfg = manifest["config"]
    train = manifest["weights_sha256"] is None
    model = AgentD(catalog, feedback=cfg.get("feedback", False), center=cfg.get("center", False))
    check = Feasibility(catalog.nodes[:, 1:], catalog.stages[:, 6:])
    rows = {row["seed"]: row for row in result["trajectories"]}
    streams = {k: np.random.default_rng(r["policy_seed"]) for k, r in rows.items()}
    ticks = {k: 0 for k in rows}
    area = {k: 0. for k in rows}
    traces = sorted(folder.glob("actions-*.pt"), key=lambda path: int(path.stem.split("-")[1]))
    traces = [p for p in traces if int(p.stem.split("-")[1]) <= saved["tick"]]
    if train:
        assert len(traces) == len(saved["updates"])
    segments = [torch.load(p, weights_only=False, map_location="cpu") for p in traces]
    if saved["lanes"] and saved["lanes"][0].steps:
        segments.append({lane.seed: lane.steps for lane in saved["lanes"]})

    for i, batch in enumerate(segments):
        version = i if train else 0
        load_weights(model, folder / f"policy-{version:03}.pt")
        metrics = saved["updates"][i] if i < len(saved["updates"]) else None
        targets = []
        for j, (seed, steps) in enumerate(batch.items()):
            for step in steps:
                t = ticks[seed]
                obs = step["observation"]
                assert obs[1] == min(24, 8 * t)
                actual = sample(obs, model, streams[seed], check)
                for key, val in actual["decision"].items():
                    np.testing.assert_array_equal(val, step["decision"][key])
                assert actual["value"] == step["value"] and actual["log_prob"] == step["log_prob"]
                r = step["report"]
                assert r == rows[seed]["steps"][t]["report"]
                assert r["arrived"] == r["pending"] + r["completed"]
                area[seed] += step["cost"] * cfg["cost_scale"]
                np.testing.assert_allclose(area[seed], r["delay"] + r["age"], rtol=1e-12)
                ticks[seed] += 1
            if metrics:
                boot = metrics["bootstrap"][j]
                if steps[-1]["report"]["done"]:
                    assert boot == 0
                targets.extend(cost_targets([s["cost"] for s in steps], boot))
        if metrics:
            np.testing.assert_allclose(targets, metrics["targets"], rtol=1e-6)
    for k, row in rows.items():
        assert ticks[k] == len(row["steps"])
        if row["report"]["done"]:
            assert row["report"]["pending"] == 0 and row["report"]["age"] == 0
    if not train and result["complete"]:
        assert all(row["report"]["done"] for row in rows.values())
        count = sum(row["report"]["arrived"] for row in rows.values())
        np.testing.assert_allclose(1000 * sum(area.values()) / count, result["mean_ms"])
    else:
        assert result["mean_ms"] is None
    print(folder.name, "verified", sum(ticks.values()), "actions,", len(rows), "trajectories")
    return rows, result, manifest


@torch.no_grad()
def critic_check(folder, versions, catalog):
    """Read-only probe on the two previously documented backlog states."""
    old = folder.parent.parent / "REBUILD04" / "seed41-42-r1" / "checkpoint.pt"
    run = torch.load(old, map_location="cpu", weights_only=False)
    peaks = [(0, 10), (1, 3)]
    reference = [s["observation"] for i, lane in enumerate(run["steps"])
                 for t, s in enumerate(lane) if t >= 3 and (i, t) not in peaks]
    reference.extend(run["boundary"])
    assert len(reference) == 18
    obs = [run["steps"][i][t]["observation"] for i, t in peaks] + reference
    model = AgentD(catalog, feedback=folder.parent in (FEEDBACK_ROOT, CENTER_ROOT),
                   center=folder.parent == CENTER_ROOT)
    for version in versions:
        load_weights(model, folder / f"policy-{version:03}.pt")
        values = np.array([model(encode(*x))[1].item() for x in obs])
        print("critic", version, "peak41,peak42,ref_mean,ref_max",
              *values[:2], values[2:].mean(), values[2:].max())


def compare(training, evaluations):
    train_rows, _, _ = training
    train_streams = {row["policy_seed"] for row in train_rows.values()}
    ref = evaluations[0][0]
    for rows, result, _ in evaluations:
        assert set(rows) == set(ref) and not rows.keys() & train_rows.keys()
        assert not train_streams & {row["policy_seed"] for row in rows.values()}
        for k, row in rows.items():
            assert row["policy_seed"] == ref[k]["policy_seed"]
            assert row["report"]["arrived"] == ref[k]["report"]["arrived"]
        print("complete", result["complete"], "mean_ms", result["mean_ms"],
              "peak_pending", max(r["peak_pending"] for r in rows.values()))
        if not result["complete"] or not evaluations[0][1]["complete"]:
            continue
        differences = [row["mean_ms"] - ref[k]["mean_ms"] for k, row in rows.items()]
        errors = []
        for row in rows.values():
            steps = row["steps"]
            true = cost_targets([s["cost"] for s in steps], 0.)
            errors.extend(abs(s["value"] - target) for s, target in zip(steps, true))
        print("lower_than_initial", sum(d < 0 for d in differences),
              "median_change_ms", np.median(differences), "value_MAE", np.mean(errors))
    for seed in sorted(ref):
        print(seed, *(None if rows[seed]["mean_ms"] is None else round(rows[seed]["mean_ms"], 4)
                      for rows, _, _ in evaluations))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("training")
    parser.add_argument("evaluations", nargs="*")
    versions = parser.add_mutually_exclusive_group()
    versions.add_argument("--feedback", action="store_true", help="read REBUILD07 checkpoints")
    versions.add_argument("--center", action="store_true", help="read REBUILD08 checkpoints")
    parser.add_argument("--critic", action="store_true", help="also read the REBUILD04 local checkpoint")
    args = parser.parse_args()
    torch.set_num_threads(1)
    root = FEEDBACK_ROOT if args.feedback else ROOT
    if args.center:
        root = CENTER_ROOT
    catalog = read_catalog(load_library(root / "engine.dll"))
    training = verify(root / args.training, catalog)
    if args.critic:
        n = len(training[1]["updates"])
        critic_check(root / args.training, [0, n // 2, n], catalog)
    if args.evaluations:
        runs = [verify(root / name, catalog) for name in args.evaluations]
        for _, _, info in runs:
            assert info["weights_sha256"] in {
                digest(p) for p in (root / args.training).glob("policy-*.pt")}
        compare(training, runs)
