"""Read existing checkpoints and audit T's action formula. No simulation or updates."""
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from edge_joint.system_timing import SystemTimingNetwork


STUDY = Path("runs/results/DST_cold_v2_4400")
CONTROL = Path("runs/results/DST_cold_v2_validation_4400")
OUT = Path("runs/results/DST_COLD_PLATEAU_AUDIT")
SEEDS = range(20261113, 20261118)
POINTS = (0, 32, 64, 96, 176, 368, 704, 1712)


def read(path):
    return json.loads(path.read_bytes())


def fingerprint(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def inspect():
    rows, probes = [], []
    for seed in SEEDS:
        previous = None
        for gs in POINTS:
            path = STUDY / "snapshots" / str(seed) / f"{gs}.pt"
            meta = read(path.with_suffix(".json"))
            digest = fingerprint(path)
            assert meta["checkpoint_sha256"] == digest
            data = torch.load(path, map_location="cpu", weights_only=False)
            assert (data["seed"], data["checkpoint_gs"]) == (seed, gs)
            state = data["state"]
            sched = state["s"]
            ev = min(sched["groups_measured"] / 192, sched["updates"] / 128, 1.)
            row = dict(seed=seed, gs=gs, sha256=digest, counts=meta["counts"],
                       s_measured_groups=sched["groups_measured"],
                       s_actions_measured=sched["actions_measured"],
                       s_cold_temperature=.5 * (1 - ev),
                       d_lr=state["dopt"]["param_groups"][0]["lr"],
                       s_lr=sched["optimizer"]["param_groups"][0]["lr"],
                       t_has_paired_layout_scales="paired_layout_scales" in state["t"]["online"],
                       s_linear_coefficients=sched["online"]["linear.weight"][0].tolist())
            if previous is not None:
                row["s_parameter_change_from_previous_checkpoint"] = float(torch.cat([
                    (v - previous[k]).flatten() for k, v in sched["online"].items()
                ]).norm())
            previous = sched["online"]
            rows.append(row)
            assert fingerprint(path) == digest
            if gs not in (704, 1712):
                continue
            weights = state["t"]["online"]
            attrs = {k: weights[k] for k in ("correction", "reward_scale", "delay_price",
                       "bounded_queue", "paired_layout_scales") if k in weights}
            net = SimpleNamespace(**attrs)
            obs = torch.tensor([r["obs"] for r in state["t"]["replay"]], dtype=torch.float32)
            original = SystemTimingNetwork.action_gap(net, obs)
            record = dict(seed=seed, gs=gs, real_replay_observations=len(obs),
                          scope="formula sensitivity only; perturbed observations are not physical rollouts")
            for key, col, value in (("pending_queue", 11, np.log1p(10000.)),
                                    ("remaining_horizon", 73, 0.)):
                changed = obs.clone()
                changed[:, col] = float(value)
                gap = SystemTimingNetwork.action_gap(net, changed)
                record[key + "_max_abs_gap_change"] = float((gap - original).abs().max())
                record[key + "_changed_greedy_actions"] = int(((gap > 0) != (original > 0)).sum())
            if gs == 1712:
                assert record["pending_queue_max_abs_gap_change"] == 0
                assert record["remaining_horizon_max_abs_gap_change"] == 0
            probes.append(record)
            assert fingerprint(path) == digest
    return dict(source="2d86f127effbe9536f611ed1dc4d9065115ccd0e",
                physical_GS_added=0, optimizer_steps=0, checkpoints=rows, timing_formula_probes=probes)


def plot():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    early = read(CONTROL / "interim_evaluation/summary.json")["per_seed"]
    later = read(CONTROL / "matched_previous_1712/summary.json")["per_seed"]
    late = [dict(r, gs=1712) for r in later if r["arm"] == "current_1712"]
    records = early + late
    cases = sorted({r["case"] for r in early})
    fig, axes = plt.subplots(2, 2, figsize=(11, 7), layout="constrained")
    for col, case in enumerate(cases):
        subset = [r for r in records if r["case"] == case]
        for row, (key, label) in enumerate((("penalized_ms", "Penalized E2E (ms)"), ("reward", "Raw reward"))):
            ax = axes[row, col]
            for seed in SEEDS:
                vals = sorted((r for r in subset if r["seed"] == seed), key=lambda r: r["gs"])
                ax.plot([v["gs"] for v in vals], [v[key] for v in vals], lw=.8, alpha=.45)
            steps = sorted({r["gs"] for r in subset})
            means = [np.mean([r[key] for r in subset if r["gs"] == gs]) for gs in steps]
            ax.plot(steps, means, "o-", color="#153e75", lw=1.7, markersize=3.4, label="5-seed mean")
            ax.set(xlabel="Training GS", ylabel=label, title=case)
            ax.grid(alpha=.25)
            if row == 0:
                ax.legend(frameon=False)
    fig.suptitle("Same-request frozen checkpoints: no smoothing (16 windows per evaluation)")
    fig.savefig(OUT / "frozen_checkpoint_trends.png", dpi=170)
    for row, key in enumerate(("penalized_ms", "reward")):
        for col, case in enumerate(cases):
            ax = axes[row, col]
            values = [r[key] for r in records if r["case"] == case and r["gs"] >= 32]
            margin = max((max(values) - min(values)) * .1, .001)
            ax.set_xlim(32, 1745)
            ax.set_ylim(min(values)-margin, max(values)+margin)
    fig.suptitle("Post-start detail (GS >= 32): all saved points, no smoothing")
    fig.savefig(OUT / "frozen_checkpoint_after32.png", dpi=170)
    plt.close(fig)


if __name__ == "__main__":
    torch.set_num_threads(1)
    OUT.mkdir(parents=True, exist_ok=True)
    result = inspect()
    (OUT / "checkpoint_audit.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    plot()
    print(json.dumps(dict(checkpoints=len(result["checkpoints"]),
                         formula_probes=len(result["timing_formula_probes"]), physical_GS_added=0)))
