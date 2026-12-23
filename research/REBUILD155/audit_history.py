"""Read archived observations only; no model import, weight load, or simulation.

Run from the project root: python research/REBUILD155/audit_history.py
"""
from __future__ import annotations

import hashlib
import json
import math
import os
from pathlib import Path
import re
import statistics
import subprocess
import zipfile


ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "runs/results/REBUILD155/history_audit.json"
BUDGET = 4_436_208_000.0
WINDOWS = [(1, 16), (1, 64), (65, 128), (129, 192), (193, 256), (241, 256)]


def digest(data):
    return hashlib.sha256(data).hexdigest()


def mean(values):
    values = list(values)
    return statistics.mean(values) if values else None


def close(a, b):
    assert math.isclose(a, b, rel_tol=1e-10, abs_tol=1e-6), (a, b)


class Archive:
    def __init__(self, path):
        self.path = path
        self.z = zipfile.ZipFile(path)
        assert self.z.testzip() is None, path
        self.inputs = {}

    def read(self, name):
        data = self.z.read(name)
        self.inputs[name] = {"bytes": len(data), "sha256": digest(data)}
        return json.loads(data)

    def suffix(self, suffix):
        names = [n for n in self.z.namelist() if n.endswith("/" + suffix)]
        assert len(names) == 1, (suffix, names)
        return self.read(names[0])


def evaluations(archive, seed, kind, update):
    doc = archive.suffix(f"{seed}-{kind}-{update:04}.json")
    rows = []
    for row in doc["rows"]:
        last = row["steps"][-1]
        close(row["area"], last["risk"]["area"])
        close(row["area"], last["report"]["delay"] + last["report"]["age"])
        assert row["pending"] == last["report"]["pending"]
        assert row["arrivals"] == last["report"]["arrived"]
        assert row["severe"] == bool(row["failed"] or row["area"] >= 10 * row["arrivals"])
        if row["status"] == "settled":
            assert row["pending"] == 0 and last["report"]["done"]
            close(row["delay"], row["area"] / row["arrivals"])
        rows.append({k: row[k] for k in ("seed", "status", "failed", "arrivals", "area",
                                       "delay", "pending", "reason", "seconds", "severe")})
    risk = sum(r["status"] == "risk" for r in rows)
    assert risk == doc["metrics"]["risk"]
    return {"episodes": len(rows), "risk": risk,
            "settled": sum(r["status"] == "settled" for r in rows),
            "severe": sum(r["severe"] for r in rows), "rows": rows,
            "archived_metrics": doc["metrics"]}


def train_audit(archive, seed, exp, gamma):
    names = sorted(n for n in archive.z.namelist()
                   if re.search(fr"/{seed}-train-\d+\.json$", n))
    transitions, episodes, pending = [], [], {}
    updates, steps_per_update, per_update = [], {}, []
    max_reward_error = 0.0
    for name in names:
        doc = archive.read(name)
        update = doc["metrics"]["update"]
        updates.append(update)
        steps_per_update[str(update)] = len(doc["transitions"])
        flat = [r for step in doc["transitions"] for r in step]
        per_update.append({"update": update, "decisions": len(flat),
                           "reward_sum": sum(r["reward"] for r in flat),
                           "residence_s": sum(r["delta"] for r in flat),
                           "arrivals": sum(r["arrivals"] for r in flat),
                           "copies_sum": sum(sum(r["copies"]) for r in flat),
                           "risk": sum(r["risk"] for r in flat)})
        close(per_update[-1]["residence_s"], doc["metrics"]["residence_s"])
        assert per_update[-1]["arrivals"] == doc["metrics"]["arrivals"]
        assert per_update[-1]["risk"] == doc["metrics"]["risk"]
        close(per_update[-1]["copies_sum"] / len(flat), doc["metrics"]["copies"])
        assert abs(per_update[-1]["reward_sum"] / len(flat) - doc["metrics"]["reward"]) < 1e-6
        for step in doc["transitions"]:
            for lane, original in enumerate(step):
                r = original | {"update": update}
                packed = bytes.fromhex(r["packed"])
                assert len(packed) == 88
                assert r["copies"] == [int.from_bytes(packed[i:i+4], "big").bit_count()
                                        for i in range(0, 88, 4)]
                assert r["terminal"] == bool(r["risk"] or r["settled"])
                if exp == 153:
                    expected = -r["delta"] / BUDGET - bool(r["risk"])
                    max_reward_error = max(max_reward_error, abs(r["reward"] - expected))
                    close(r["reward"], expected)
                history = pending.setdefault(lane, [])
                if history:
                    assert r["seed"] == history[-1]["seed"]
                    assert r["period"] == history[-1]["period"] + 1
                else:
                    assert r["period"] == 1
                history.append(r)
                if r["terminal"]:
                    ep = {"seed": r["seed"], "lane": lane, "end_update": update,
                          "periods": len(history), "risk": r["risk"], "reason": r["reason"],
                          "area": sum(v["delta"] for v in history),
                          "return": sum(gamma**j * v["reward"] for j, v in enumerate(history)),
                          "first_value": history[0].get("value"),
                          "first_advantage": history[0].get("advantage")}
                    if exp == 153:
                        close(ep["return"], -ep["area"] / BUDGET - ep["risk"])
                    episodes.append(ep)
                    pending[lane] = []
                transitions.append(r)
    assert updates == list(range(1, 257)), updates
    windows = []
    for first, last in WINDOWS:
        rows = [r for r in transitions if first <= r["update"] <= last]
        eps = [r for r in episodes if first <= r["end_update"] <= last]
        first_stop = [r for r in eps if r["periods"] == 1 and r["risk"]]
        later_stop = [r for r in eps if r["periods"] > 1 and r["risk"]]
        windows.append({"updates": [first, last], "decisions": len(rows),
                        "risk": sum(r["risk"] for r in rows),
                        "risk_per_decision": mean(r["risk"] for r in rows),
                        "mean_copies": mean(sum(r["copies"]) for r in rows),
                        "mean_single_stages": mean(r["copies"].count(1) for r in rows),
                        "mean_reward": mean(r["reward"] for r in rows),
                        "ended_episodes": len(eps), "mean_episode_periods": mean(r["periods"] for r in eps),
                        "mean_episode_return": mean(r["return"] for r in eps),
                        "first_period_stops": len(first_stop),
                        "first_period_mean_return": mean(r["return"] for r in first_stop),
                        "later_period_mean_return": mean(r["return"] for r in later_stop),
                        "first_period_positive_state_advantage": sum(
                            r["first_advantage"] is not None and r["first_advantage"] > 0
                            for r in first_stop)})
    return {"updates": len(updates), "decisions": len(transitions), "episode_return_gamma": gamma,
            "steps_per_update": steps_per_update, "per_update": per_update, "windows": windows,
            "ended_episodes": len(episodes), "risk_episodes": sum(r["risk"] for r in episodes),
            "terminal_reason_counts": {str(reason): sum(r["reason"] == reason for r in episodes)
                                       for reason in sorted({r["reason"] for r in episodes})},
            "open_episodes": sum(bool(v) for v in pending.values()),
            "open_decisions": sum(len(v) for v in pending.values()),
            "max_reward_formula_error": max_reward_error if exp == 153 else None}


def run(exp):
    paths = list((ROOT / f"runs/results/REBUILD{exp}").glob("*.zip"))
    assert len(paths) == 1, paths
    a = Archive(paths[0])
    status = a.suffix("status.json")
    assert status["state"] == "done"
    commit = status["version"]["commit"]
    source_checks = {}
    for path, claimed in status["version"]["source"].items():
        blob = subprocess.run(["git", "show", commit + ":" + path], cwd=ROOT,
                              check=True, capture_output=True).stdout
        source_checks[path] = {"archived_sha256": claimed, "git_blob_sha256": digest(blob)}
        assert digest(blob) == claimed, path
    seeds = {}
    for seed in status["config"]["seeds"]:
        seeds[str(seed)] = {"train": train_audit(a, seed, exp, status["config"]["gamma"]),
                            "dev_256": evaluations(a, seed, "dev", 256),
                            "holdout_0": evaluations(a, seed, "holdout", 0),
                            "holdout_256": evaluations(a, seed, "holdout", 256)}
    result = {"archive": paths[0].relative_to(ROOT).as_posix(),
              "archive_sha256": digest(paths[0].read_bytes()), "archive_crc_ok": True,
              "archive_members": len(a.z.namelist()), "run_commit": commit,
              "run_state": status["state"], "reported_calls": status["calls"],
              "reported_elapsed_s": status["elapsed"], "config": status["config"],
              "source_checks": source_checks, "seeds": seeds, "read_members": a.inputs}
    a.z.close()
    return result


def plot_trends(data):
    os.environ["MPLCONFIGDIR"] = str(OUT.parent / ".matplotlib")
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(4, 2, figsize=(11.5, 11), sharex=True)
    labels = ["Mean reward per decision", "Observed residence / arrivals (s)\nincludes unfinished; log scale",
              "Mean replicas per matrix", "Protective stops / decisions (%)"]
    for col, exp in enumerate(("REBUILD150", "REBUILD153")):
        for seed, sd in data["experiments"][exp]["seeds"].items():
            ys = [[], [], [], []]
            for end in range(32, 257, 32):
                rows = [r for r in sd["train"]["per_update"] if end - 31 <= r["update"] <= end]
                n = sum(r["decisions"] for r in rows)
                ys[0].append(sum(r["reward_sum"] for r in rows) / n)
                ys[1].append(sum(r["residence_s"] for r in rows) / sum(r["arrivals"] for r in rows))
                ys[2].append(sum(r["copies_sum"] for r in rows) / n)
                ys[3].append(100 * sum(r["risk"] for r in rows) / n)
            for ax, y in zip(axes[:, col], ys):
                ax.plot(range(32, 257, 32), y, marker="o", markersize=4, label=f"Seed {seed}")
        axes[0, col].set_title(exp + " archived training, 256 updates", fontsize=12, weight="bold")
        axes[0, col].legend(fontsize=9)
        axes[1, col].set_yscale("log")
        axes[2, col].set_ylim(0, 100)
        axes[3, col].set_ylim(0, 75)
        axes[-1, col].set_xlabel("Update (end of fixed 32-update block)")
        for row in range(4):
            axes[row, col].grid(alpha=.22)
            axes[row, col].set_ylabel(labels[row], fontsize=9)
            axes[row, col].set_xticks(range(32, 257, 32))
    fig.suptitle("Historical reproduction: improvement in REBUILD150 did not establish reliability",
                 fontsize=14, weight="bold", y=.985)
    fig.text(.5, .025, "All recorded decisions included. Fixed disjoint 32-update blocks; no smoothing or selected checkpoints.\n"
             "Residence / arrivals is accrued occupancy, NOT naturally settled end-to-end delay. Reward definitions differ by version.\n"
             "Final two-week acceptance: REBUILD150 13/16 stops; REBUILD153 16/16 stops. No REBUILD155 training is shown.",
             ha="center", va="bottom", fontsize=9)
    fig.tight_layout(rect=(0, .10, 1, .965), h_pad=1.4)
    fig.savefig(OUT.parent / "history_trends.png", dpi=160)
    plt.close(fig)


def main():
    data = {"audit_source_commit": subprocess.check_output(
        ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
        "audit_script_sha256": digest(Path(__file__).read_bytes()),
        "scope": "Archived observations only; no simulation, optimization, or weight loading.",
        "experiments": {f"REBUILD{exp}": run(exp) for exp in (148, 150, 153)}}
    path154 = ROOT / "runs/results/REBUILD154"
    files154 = [p for p in sorted(path154.rglob("*")) if p.is_file()]
    data["REBUILD154"] = {
        "files": [{"path": p.relative_to(ROOT).as_posix(), "bytes": p.stat().st_size,
                   "sha256": digest(p.read_bytes())} for p in files154],
        "raw_train_files": len(list(path154.rglob("*-train-*.json"))),
        "raw_dev_files": len(list(path154.rglob("*-dev-*.json"))),
        "raw_status_files": len(list(path154.rglob("status.json"))),
        "result_archives": len(list(path154.rglob("*.zip"))),
        "secondary_image_claims": {
            "source": "runs/results/REBUILD154/updates-001-155.png",
            "not_independently_recomputed": True,
            "combined_decisions_stated": 9616, "last_block_updates_stated": [145, 155],
            "mean_copies_displayed": 97.3, "forced_single_mean_displayed": 5.45,
            "unforced_single_mean_displayed": 0.19,
            "forced_fraction_from_rounded_display": 5.45 / (5.45 + 0.19),
            "stop_fraction_displayed": .089, "under_one_fraction_displayed": .378},
        "conclusion": "No raw training, development, final acceptance, or run-status records "
                      "found in the designated local REBUILD154 directory. The image filename "
                      "is not proof that training ended at update 155. User-reported update-128 "
                      "failure and 96.7% forced-single figures cannot be independently recomputed."}
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    plot_trends(data)
    print(OUT.relative_to(ROOT).as_posix())
    for exp, d in data["experiments"].items():
        rows = [r for s in d["seeds"].values() for r in s["holdout_256"]["rows"]]
        print(exp, "final holdout", len(rows), "risk", sum(r["status"] == "risk" for r in rows),
              "settled", sum(r["status"] == "settled" for r in rows))
    print("REBUILD154: raw records unavailable in designated directory")


if __name__ == "__main__":
    main()
