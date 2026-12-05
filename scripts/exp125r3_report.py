"""Produce unsmoothed historical plots and verify protected historical assets."""
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
import gzip
import json
from pathlib import Path
import subprocess

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from edge_joint.decision_credit import GAMMA
from scripts.exp125_guard import sha, write

ROOT = Path("runs/results/EXP125R3")
BASE = "e86f8e8d6fc37145abf9c7616ec7e1a8720720ae"


def physical_rewards(source, job):
    path = Path("runs/results") / source / "raw_steps" / (job + ".jsonl")
    result = {}
    with path.open(encoding="utf8") as stream:
        for line in stream:
            record = json.loads(line)
            for row in (record["previous_scored"], record["row"]):
                if row and "reward_raw" in row:
                    result[row["global_gs"]] = row
    return result, sha(path)


def comparisons():
    with gzip.open(ROOT / "predictions.jsonl.gz", "rt", encoding="utf8") as stream:
        rows = [json.loads(line) for line in stream]
    outputs = ROOT / "figures"
    outputs.mkdir(exist_ok=True)
    summaries, points, cover = {}, [], {}
    for job in sorted({r["job"] for r in rows}):
        selected = [r for r in rows if r["job"] == job]
        rewards, digest = physical_rewards(selected[0]["source"], job)
        cover[job] = dict(source_sha256=digest, n=len(selected),
            actions={str(a):sum(r["action"] == a for r in selected if r["period"] > 1) for a in (0,1)},
            propensity_min=min(r["propensity"] for r in selected if r["period"] > 1),
            joint_behavior_versions=len({tuple(r["versions"]) for r in selected}))
        for segment, world in enumerate(dict.fromkeys(r["world"] for r in selected), 1):
            panel = [r for r in selected if r["world"] == world]
            for row in panel:
                factual = rewards[row["gs"]]
                row["reward_raw"] = factual["reward_raw"]
                row["delay_cost"] = factual["delay_cost"]
                row["deployment_cost"] = factual["holding_cost"] + factual["switch_cost"]
                points.append({k:row[k] for k in ("job","world","period","gs","rho","reward_raw",
                    "target_8","target_32","target","delay_cost","deployment_cost","versions")})
            names = ("reward_raw","rho","target_8","target_32","target")
            series = np.array([[r[k] for r in panel] for k in names])
            discounts = GAMMA ** np.arange(len(panel))
            identity = float(abs((series[0]-series[1]) @ discounts))
            summaries[f"{job}.{segment}"] = dict(discounted_conservation_error=identity,
                SD={k:float(np.std(v)) for k,v in zip(names,series)},
                correlation=np.corrcoef(series).tolist(),
                return_continues_across_D_policy_changes=sum(len({r["versions"][0] for r in panel[i:]})>1 for i in range(168)),
                return_continues_across_S_policy_changes=sum(len({r["versions"][1] for r in panel[i:]})>1 for i in range(168)),
                return_continues_across_T_policy_changes=sum(len({r["versions"][2] for r in panel[i:]})>1 for i in range(168)))
            fig, axes = plt.subplots(3, 1, sharex=True, figsize=(10, 8))
            for ax, keys in zip(axes, (("reward_raw","rho"),("target_8","target_32","target"),
                    ("target","baseline","B_V","B_Q","time_only_V"))):
                for key in keys:
                    ax.plot([r["period"] for r in panel], [r[key] for r in panel], label=key, lw=.8)
                ax.legend(loc="best", fontsize=7, ncol=3)
            axes[-1].set_xlabel("Decision period within archived segment")
            fig.suptitle(f"{job} / segment {segment}")
            fig.tight_layout()
            fig.savefig(outputs / f"{job}.{segment}.png", dpi=130)
            plt.close(fig)
    repeated = defaultdict(list)
    for row in rows:
        if row["period"] > 1 and not row["no_op"]:
            repeated[row["key"]].append(row)
    cross_policy_pairs = []
    for group in repeated.values():
        if len({r["action"] for r in group}) < 2:
            continue
        cross_policy_pairs.append([{
            k: row[k] for k in ("job","period","action","propensity","versions",
            "reward_raw","target_8","target_32","target","B_KEEP","B_REDEPLOY")
        } for row in group])
    write(ROOT / "historical_returns.json", dict(segments=summaries, coverage_by_job=cover, points=points,
        repeated_graph_different_action=cross_policy_pairs,
        pair_limit="Graph and candidate match; J0/J1 use different value architectures and changing continuation. No frozen-policy counterfactual."))
    with (ROOT / "summary.json").open(encoding="utf8") as stream:
        data = json.load(stream)
    fig, axes = plt.subplots(2, 1, figsize=(10,5))
    for method in ("A","B","C","historical"):
        norms = data["D_gradients"]["old_target"]["groups"]["held"][method]["batch_norm"]
        axes[0].plot(range(1,5), norms, "o-", label=method)
    axes[0].axhline(5, color="black", ls="--", label="Clip threshold")
    axes[0].set_yscale("log")
    axes[0].set_ylabel("Parameter gradient norm")
    axes[0].legend()
    axes[0].set_xticks([1,2,3,4])
    gains = [r["B_REDEPLOY"] - r["B_KEEP"] for r in rows]
    axes[1].scatter([r["remaining"] for r in rows], gains, s=2)
    axes[1].set_ylabel("Predicted Q difference")
    axes[1].set_xlabel("Remaining decision periods (no counterfactual labels)")
    fig.tight_layout()
    fig.savefig(outputs / "decision_diagnostics.png", dpi=130)
    plt.close(fig)


def protect():
    data = json.loads(Path("runs/results/EXP125R2/protected_before.json").read_text("utf8"))
    index = json.loads(Path("research/EXP125R2/evidence/local_artifact_index.json").read_text("utf8"))
    files = dict(data["files"])
    # The prior finalizer wrote status and appended its streams after indexing.
    # For the streams, require the archived bytes to remain an exact prefix.
    late = {"completion_status.json", "finish_stdout.log", "finish_stderr.log"}
    suffixes = {}
    for name, record in index["files"].items():
        path = Path(name)
        if path.parent == Path("runs/results/EXP125R2") and path.name in late:
            if path.name != "completion_status.json":
                with path.open("rb") as stream:
                    from hashlib import sha256
                    assert sha256(stream.read(record["bytes"])).hexdigest() == record["sha256"]
                suffixes[name] = path.stat().st_size - record["bytes"]
        else:
            files[name] = record
    def changed(item):
        name, record = item
        p = Path(name)
        return name if not p.is_file() or p.stat().st_size != record["bytes"] or sha(p) != record["sha256"] else None
    with ThreadPoolExecutor(max_workers=4) as pool:
        changes = [name for name in pool.map(changed, files.items()) if name]
    prior = set(subprocess.check_output(["git","ls-tree","-r","--name-only",BASE],text=True).splitlines())
    modified = subprocess.check_output(["git","diff",BASE,"--name-only"],text=True).splitlines()
    changed_tracked = sorted(prior.intersection(modified))
    write(ROOT / "protection.json", dict(files=len(files), checked_bytes=sum(r["bytes"] for r in files.values()),
        changed=changes, changed_baseline_tracked=changed_tracked, prior_finalizer_appended_bytes=suffixes,
        passed=not(changes or changed_tracked)))
    if changes or changed_tracked:
        raise RuntimeError("Historical protection check failed")


if __name__ == "__main__":
    comparisons()
    protect()
