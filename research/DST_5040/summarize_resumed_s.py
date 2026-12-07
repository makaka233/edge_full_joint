"""Audit paired resumed learners against their common 1712-GS policy on matched arrivals."""
import argparse
import json
from pathlib import Path
from statistics import mean

from scripts import report_long_training as raw
from research.DST_5040.evaluate_resumed_s import ARMS, CASES, SEEDS
from research.DST_5040.summarize_policy_ablation import FAULTS, QUANTITIES, read_arm


START = 1712
ORIGINAL = "original_1712"
INITIAL = "improved_1712"
COLORS = {"learn": "#0072b2", "frozen": "#d55e00"}
LABELS = {"learn": "S learning", "frozen": "S frozen"}


def save(what, root, name):
    raw.save_csv(root / (name + ".csv"), what)


def plot_training(training, root):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.collections import LineCollection
    from matplotlib.lines import Line2D

    for field, title, unit in (("raw_reward", "Raw system reward", "Raw reward"),
                               ("penalized_e2e_ms", "Request-weighted latency", "E2E (ms)")):
        fig, axes = plt.subplots(len(SEEDS), 2, sharex=True, squeeze=False,
                                 layout="constrained", figsize=(12, 11))
        for row, seed in enumerate(SEEDS):
            for col, kind in enumerate(("native", "timing")):
                ax = axes[row, col]
                for arm in ARMS:
                    data = sorted((r for r in training if r["arm"] == arm and r["seed"] == seed
                                   and r["trajectory"] == kind), key=lambda r: r["gs"])
                    if not data:
                        continue
                    segments = list(raw.segments(data, field))
                    ax.add_collection(LineCollection(segments, colors=COLORS[arm], linewidths=.72, alpha=.8))
                    ax.scatter([r["gs"] for r in data], [r[field] for r in data],
                               c=COLORS[arm], s=1.2, alpha=.68)
                ax.autoscale_view()
                ax.set_title(f"{seed}   ·   " + ("8-window D/S episodes" if kind == "native"
                                                 else "168-window timing episode"), fontsize=10)
                ax.grid(axis="y", alpha=.2)
                ax.set_ylabel(unit)
                if row + 1 == len(SEEDS):
                    ax.set_xlabel("Factual training windows (GS)")
        handles = [Line2D([0], [0], color=COLORS[a], label=LABELS[a]) for a in ARMS]
        axes[0, 0].legend(handles=handles, fontsize=8, ncols=2)
        fig.suptitle(f"{title} during resumed joint training")
        fig.savefig(root / f"training_{field}.png", dpi=150)
        plt.close(fig)


def training_report(args):
    training, summaries, statuses = [], [], []
    for arm in ARMS:
        for seed in SEEDS:
            stage = args.run / arm
            rows = {}
            state = raw.read_stage(stage, seed, rows, {}, [])
            if state is None:
                continue
            outcome = state["finished"]
            if outcome is not None and not outcome["stopped"]:
                actual = sorted(rows)
                expected = list(range(START + 1, int(outcome["checkpoint_gs"]) + 1))
                if actual != expected:
                    raise ValueError(f"Training ledger gap at {arm}/{seed}")
            statuses.append(dict(arm=arm, seed=seed, **state))
            if not rows:
                continue
            data = sorted(rows.values(), key=lambda x: x["gs"])
            training.extend(dict(arm=arm, **r) for r in data)
            first, last = data[0]["gs"], data[-1]["gs"]
            worst = min(data, key=lambda r: r["raw_reward"])
            episodes = [json.loads(p.read_bytes()) for base in (stage, stage/"continuous")
                        for p in (base/"episodes/paired"/str(seed)/"training").glob("*.json")]
            complete = [e for e in episodes if e["meta"]["complete_episode"]]
            summaries.append(dict(arm=arm, seed=seed, first_gs=first, last_gs=last, factual_windows=len(data),
                complete_episodes=len(complete), incomplete_recorded_episodes=len(episodes)-len(complete),
                observed_terminal_backlog=sum(int(e["summary"]["terminal_backlog"]) for e in complete),
                mean_raw_reward=mean(r["raw_reward"] for r in data), worst_reward=worst["raw_reward"],
                worst_gs=worst["gs"], max_window_e2e_ms=max(r["penalized_e2e_ms"] for r in data),
                severe=sum(r["raw_reward"] <= -20 for r in data), censored=sum(r["censored"] for r in data),
                dropped=sum(r["dropped"] for r in data), stopped=outcome["stopped"] if outcome else None))
    save(training, args.output, "training_raw")
    save(summaries, args.output, "training_by_seed")
    (args.output / "training_coverage.json").write_text(json.dumps(statuses, indent=2))
    if training:
        plot_training(training, args.output)


def trajectory(root, previous, seed, case, arm):
    if arm in (ORIGINAL, INITIAL):
        stage = previous / ("generalization/evaluation" if case == "B" else "evaluation")
        applied = "DT" if arm == INITIAL else "baseline"
        dest = stage / str(seed) / case / applied
    else:
        applied = "baseline"
        dest = root / "evaluation" / arm / str(seed) / case
    row, model, flows, _ = read_arm(dest.parent, seed, case, applied, folder=dest)
    return dict(row, arm=arm, gs=model["training_gs"]), model, flows


def report(args):
    args.output.mkdir(parents=True, exist_ok=True)
    training_report(args)
    if args.training_only:
        return
    table, means, paired, delta_means = [], [], [], []
    flow_for_case, model_for_arm = {}, {}
    for case in CASES:
        for seed in SEEDS:
            records, metadata = {}, {}
            for arm in (ORIGINAL, INITIAL, *ARMS):
                row, model, flows = trajectory(args.run, args.previous, seed, case, arm)
                if flow_for_case.setdefault(case, flows) != flows:
                    raise ValueError(f"Request flow mismatch at {seed}/{case}/{arm}")
                if model_for_arm.setdefault((seed, arm), model["active_hashes"]) != model["active_hashes"]:
                    raise ValueError(f"Policy differs across demands for {arm}/{seed}")
                records[arm] = row
                metadata[arm] = model
                table.append(row)
            for arm in ARMS:
                worker = args.run / arm / "workers" / "paired" / str(seed)
                before = json.loads((worker / "started.json").read_bytes())
                if before["hashes"] != metadata[INITIAL]["active_hashes"]:
                    raise ValueError(f"Wrong resumed weights at {arm}/{seed}")
                if arm == "frozen":
                    for component in ("S_online", "S_target"):
                        if before["hashes"][component] != metadata[arm]["active_hashes"][component]:
                            raise ValueError(f"Frozen S changed for {arm}/{seed}")
            for first, second in ((INITIAL, "learn"), (INITIAL, "frozen"), ("frozen", "learn")):
                a, b = records[first], records[second]
                paired.append(dict(case=case, seed=seed, first=first, second=second, first_gs=a["gs"],
                        second_gs=b["gs"], **{k: b[k]-a[k] for k in (*QUANTITIES, *FAULTS)}))
        for arm in (ORIGINAL, INITIAL, *ARMS):
            rs = [r for r in table if r["arm"] == arm and r["case"] == case]
            means.append(dict(case=case, arm=arm, n=len(rs), min_gs=min(r["gs"] for r in rs),
                   max_gs=max(r["gs"] for r in rs), **{k: mean(r[k] for r in rs) for k in QUANTITIES},
                   within350=sum(r["e2e_ms"]<=350 for r in rs), within400=sum(r["e2e_ms"]<=400 for r in rs),
                   worst_reward=min(r["worst"] for r in rs), **{k: sum(r[k] for r in rs) for k in FAULTS}))
        for first, second in ((INITIAL, "learn"), (INITIAL, "frozen"), ("frozen", "learn")):
            rs = [r for r in paired if (r["case"],r["first"],r["second"]) == (case,first,second)]
            delta_means.append(dict(case=case, first=first, second=second, n=len(rs),
                     **{k: mean(r[k] for r in rs) for k in QUANTITIES},
                     reward_up_e2e_down=sum(r["reward"]>0 and r["e2e_ms"]<0 for r in rs),
                     p99_down=sum(r["p99_ms"]<0 for r in rs),
                     **{k: sum(r[k] for r in rs) for k in FAULTS}))
    save(table, args.output, "per_seed")
    save(means, args.output, "five_seed_means")
    save(paired, args.output, "paired")
    save(delta_means, args.output, "paired_means")
    (args.output / "matched_demand.json").write_text(json.dumps(flow_for_case, indent=2))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--run", type=Path, required=True)
    cli.add_argument("--previous", type=Path, required=True, help="1712 GS evaluation and generalization root")
    cli.add_argument("--output", type=Path, required=True)
    cli.add_argument("--training-only", action="store_true")
    report(cli.parse_args())
