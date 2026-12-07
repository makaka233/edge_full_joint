"""Report registered seed trajectories and matched demand-A evaluations from unfiltered logs."""
import argparse
from collections import defaultdict
import csv
import gzip
import hashlib
import json
import math
from pathlib import Path
from statistics import mean, stdev


SEEDS = (20261113, 20261114, 20261115, 20261116, 20261117)
A = "EXP115.20261113.test.0"
METRICS = ("raw_reward", "penalized_e2e_ms")
COLORS = ("#2166ac", "#d6604d", "#32845a", "#96559a", "#ae7700")


def read(path):
    return json.loads(path.read_bytes())


def lines(path):
    if not path.exists():
        return
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rb") as src:
        for line in src:
            if not line.endswith(b"\n"):
                # An active worker may not have finished its last append.
                return
            yield json.loads(line)


def save_csv(path, rows, required=()):
    fields = dict.fromkeys(required)
    fields.update((key, None) for row in rows for key in row)
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fields)
        writer.writeheader()
        writer.writerows(rows)


def timing_clock(cycle, period):
    """True factual GS of this T window; intervening native episodes each cost eight."""
    if cycle == 0:
        return 64 + period + 8 * max(0, (period - 1) // 8 - 4)
    return 32 + 336 * cycle + period + 8 * ((period - 1) // 8)


def native_clock(episode_index, period):
    if episode_index < 8:
        return episode_index * 8 + period
    return 104 + (episode_index - 8) * 16 + period


def compact_row(row):
    return {key: value for key, value in row.items() if key != "training_gs"}


def live_row(row):
    scored = row.get("e2e_completed")
    return dict(period=row["period"], raw_reward=row["reward_raw"],
                scored_completed_e2e_ms=(1000 * scored if scored is not None else None),
                penalized_e2e_ms=1000 * row["e2e_penalized"], action=row["action"],
                requests=row["requests"], censored=row["censored"], dropped=row["drops"],
                backlog_in=row["backlog_in"], backlog_out=row["backlog_out"],
                holding_cost=row["holding_cost"], switch_or_initial_cost=row["switch_cost"],
                arrival_hash=row.get("trace_sha256"))


def add_row(bucket, row):
    seed, gs = row["seed"], row["gs"]
    if not all(math.isfinite(row[key]) for key in METRICS):
        raise ValueError(f"Nonfinite raw metric in seed {seed} at {gs}")
    if gs in bucket:
        old = bucket[gs]
        if any(old.get(k) != row.get(k) for k in ("case_id", "period", "requests", "raw_reward", "censored", "dropped")):
            raise ValueError(f"Conflicting input paths for seed {seed} at {gs}")
        if not math.isclose(old["penalized_e2e_ms"], row["penalized_e2e_ms"], rel_tol=1e-14):
            raise ValueError(f"Different request delays in duplicated logs for seed {seed} at {gs}")
        if old.get("arrival_hash") and row.get("arrival_hash") and old["arrival_hash"] != row["arrival_hash"]:
            raise ValueError(f"Different demand in duplicate training records for seed {seed} at {gs}")
        # Compact episodes supply true completions. Streaming logs supply arrival hashes.
        bucket[gs] = {**old, **row}
    else:
        bucket[gs] = row


def registered_row(seed, gs, case, kind, row):
    return dict(seed=seed, gs=gs, case_id=case, trajectory=kind, **row)


def eval_row(seed, gs, reward, delay, source, **more):
    return dict(seed=seed, gs=gs, case_id=A, trajectory="evaluation", period=None,
                raw_reward=reward, penalized_e2e_ms=delay, evaluation_source=source, **more)


def read_stage(stage, seed, training, fixed, suffix):
    worker = stage / "workers/paired" / str(seed)
    if not worker.is_dir():
        return None
    eps = stage / "episodes/paired" / str(seed)
    for f in sorted((eps / "training").glob("*.json")):
        episode = read(f)
        meta = episode["meta"]
        if meta["seed"] != seed or meta["phase"] != "training" or meta["arm"] != "paired":
            raise ValueError(f"Unexpected native trajectory {f}")
        for r in episode["rows"]:
            add_row(training, registered_row(seed, r["training_gs"], meta["case_id"], "native", compact_row(r)))
    for f in sorted((stage / "continuous/episodes/paired" / str(seed) / "training").glob("t_*.json")):
        episode = read(f)
        cycle = int(f.stem.split("_")[-1])
        case = f"EXP115.20261113.T.{cycle}"
        if episode["meta"]["seed"] != seed or episode["meta"]["case_id"] != case:
            raise ValueError(f"Unexpected timing trajectory {f}")
        for r in episode["rows"]:
            add_row(training, registered_row(seed, timing_clock(cycle, r["period"]), case, "timing", compact_row(r)))
    # A native episode writes its compact ledger before its per-window hash log. The
    # initial four warmup episodes have only the registered case, period and request count.
    started = worker / "started.json"
    if started.exists():
        first_index = read(started)["counts"]["episodes"]
        for offset, r in enumerate(lines(worker / "native.jsonl")):
            episode = first_index + offset // 8
            p = offset % 8 + 1
            if r["period"] != p:
                raise ValueError(f"Unexpected native period for {seed} in episode {episode}")
            add_row(training, registered_row(seed, native_clock(episode, p),
                                              f"EXP115.20261113.DS.{episode}", "native", live_row(r)))
    # This append-only stream preserves already settled cohorts during active or interrupted T episodes.
    for f in sorted(worker.glob("timing.*.jsonl")):
        cycle = int(f.name.split(".")[1])
        for r in lines(f):
            add_row(training, registered_row(seed, timing_clock(cycle, r["period"]),
                                              f"EXP115.20261113.T.{cycle}", "timing", live_row(r)))
    for f in sorted((eps / "holdout").glob("*.json")):
        episode = read(f)
        meta, m = episode["meta"], episode["summary"]
        if meta["seed"] != seed or meta["case_id"] != A or meta["policy"] != "joint":
            raise ValueError(f"Expected a matched A evaluation at {f}")
        if len(episode["rows"]) != 168 or not meta["complete_episode"]:
            raise ValueError(f"Partial A evaluation must not enter the fixed checkpoint series: {f}")
        flow = episode.get("external_step_hashes")
        if not flow or len(flow) != 168:
            raise ValueError(f"Missing physical arrival identity for {f}")
        record = eval_row(seed, meta["checkpoint_gs"], m["reward_mean"], m["penalized_e2e_ms"],
                          "recorded fixed evaluation", requests=m["requests"], worst_reward=m["worst_reward"],
                          penalized_p99_ms=m["penalized_p99_ms"], total_cost=m["total_cost"],
                          severe=m["severe_reward_periods"], censored=m["censored"], dropped=m["dropped"],
                          terminal_backlog=m["terminal_backlog"], arrival_hash=flow_hash(flow))
        put_eval(fixed, record)
    for f in sorted(worker.glob("post_budget.*.jsonl")):
        cycle = int(f.name.split(".")[1])
        suffix.extend(dict(seed=seed, cycle=cycle, trajectory="post_budget_physics", **live_row(r))
                      for r in lines(f))
    return dict(stage=str(stage.name), run_started=(worker / "started.json").exists(),
                last_block=read(worker / "progress.json") if (worker / "progress.json").exists() else None,
                finished=read(worker / "finished.json") if (worker / "finished.json").exists() else None,
                budget_boundary=read(worker / "budget_boundary.json") if (worker / "budget_boundary.json").exists() else None,
                persistent_stop=read(worker / "stop.json")["reason"] if (worker / "stop.json").exists() else None)


def put_eval(target, row):
    if row["gs"] in target and target[row["gs"]] != row:
        raise ValueError(f"Conflicting evaluation at {row['gs']} for seed {row['seed']}")
    target[row["gs"]] = row


def flow_hash(sequence):
    return hashlib.sha256("\n".join(sequence).encode("ascii")).hexdigest()


def add_archived_A(source, seed, gs, worker, fixed):
    """Check the archived model identity against the current fresh run's own receipts."""
    folder = source / str(seed)
    registration = read(folder / "registration.json")
    if registration["case"]["id"] != A or registration["policy"] != "joint" or registration["periods"] != 168:
        raise ValueError(f"Historical evaluation is not matched A: {folder}")
    record = registration["models"][0]
    result = folder / "policy_01"
    model, m = read(result / "model.json"), read(result / "metrics.json")
    if (model["seed"], model["training_gs"]) != (seed, gs):
        raise ValueError(f"Archived model mismatch: {folder}")
    stages = list(lines(worker / "stages.jsonl"))
    if gs == 0:
        # D/S are the actual random initialization. T includes the system prior
        # calibrated with this seed's warmup; no T gradient or decision has occurred yet.
        if not stages or not (worker / "scales.json").exists() or not (worker / "initial.json").exists():
            return False
        calibration = (worker / "scales.json").read_bytes()
        # Historical seed 13/17 receipts used json.dumps with its ordinary spaces.
        # Check both recorded serializers without any change to a numeric value.
        formats = [calibration, json.dumps(json.loads(calibration)).encode("utf-8")]
        if not any(hashlib.sha256(data).hexdigest() == record["scale_sha256"] for data in formats):
            raise ValueError("Historical zero-update calibration differs from this run")
        init = read(worker / "initial.json")["hashes"]
        expected = {**init, **{k: stages[0]["hashes"][k] for k in ("T", "T_target")}}
        if stages[0]["counts"]["T"] or model["counts"]["T"]:
            raise ValueError("Expected a zero-T-update reference")
    else:
        reads = [x for x in stages if x["phase"] == "handover" and x["checkpoint_gs"] == gs]
        if not reads:
            return False
        expected = reads[0]["hashes"]
    if model["hashes"] != expected:
        raise ValueError(f"Independent archived A weight fingerprints differ for seed {seed} at {gs}")
    flow = read(result / "flow_hashes.json")
    if len(flow) != 168:
        raise ValueError("Incomplete historical arrival identity")
    put_eval(fixed, eval_row(seed, gs, m["reward"], 1000*m["task_penalized"],
                             f"archived {source.name}, verified model", requests=m["requests"],
                             penalized_p99_ms=1000*m["p99"], total_cost=m["total"],
                             worst_reward=m["worst_reward"], severe=m["severe"], censored=m["censored"],
                             dropped=m["dropped"], terminal_backlog=m["terminal"], arrival_hash=flow_hash(flow)))
    return True


def pointwise(by_seed, steps):
    """Aggregate only matched rows across every registered seed, retaining missing sample counts."""
    output = []
    for gs in steps:
        group = [d[gs] for d in by_seed.values() if gs in d]
        row = dict(gs=gs, n_seeds=len(group))
        if group:
            for k in ("trajectory", "case_id", "period"):
                keys = {x[k] for x in group}
                if len(keys) != 1:
                    raise ValueError(f"Incomparable {k} at GS {gs}: {keys}")
                row[k] = group[0][k]
            if len({x["requests"] for x in group}) != 1 or len({x["arrival_hash"] for x in group if x.get("arrival_hash")}) > 1:
                raise ValueError(f"Unequal external demand at GS {gs}")
            row["arrival_hashes_available"] = sum(bool(x.get("arrival_hash")) for x in group)
        if len(group) == len(by_seed):
            for k in METRICS:
                vals = [r[k] for r in group]
                row[k+"_mean"] = mean(vals)
                row[k+"_sd"] = stdev(vals) if len(vals) > 1 else 0.
                row[k+"_min"], row[k+"_max"] = min(vals), max(vals)
                for item in group:
                    row[f"{k}_delta_{item['seed']}"] = item[k] - row[k+"_mean"]
            if row["trajectory"] == "evaluation":
                row["penalized_p99_ms_mean"] = mean(x["penalized_p99_ms"] for x in group)
                row["total_cost_mean"] = mean(x["total_cost"] for x in group)
                row["seeds_at_or_below_350ms"] = sum(x["penalized_e2e_ms"] <= 350 for x in group)
                row["seeds_at_or_below_400ms"] = sum(x["penalized_e2e_ms"] <= 400 for x in group)
                row["seeds_without_faults"] = sum(all(x[k] == 0 for k in ("severe", "censored", "dropped", "terminal_backlog")) for x in group)
        output.append(row)
    return output


def segments(records, key):
    """Link successive observations only when they belong to the same physical episode."""
    points, identity = [], None
    for row in records:
        next_id = row.get("case_id")
        if row.get(key) is None or next_id != identity or (points and row["period"] != points[-1][2]+1):
            if points:
                yield [(x, y) for x, y, _ in points]
            points = []
        if row.get(key) is not None:
            points.append((row["gs"], row[key], row["period"]))
        identity = next_id
    if points:
        yield [(x, y) for x, y, _ in points]


def draw(folder, raw, point, evals, eval_point, seeds, target):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.collections import LineCollection
    from matplotlib.lines import Line2D
    for key, label in zip(METRICS, ("Raw system reward", "Mean penalized E2E latency (ms)")):
        fig, axes = plt.subplots(2, 1, figsize=(14, 7), sharex=True, layout="constrained")
        for ax, kind, heading in zip(axes, ("native", "timing"), ("Native D/S episodes", "Continuous timing episodes")):
            for seed, c in zip(seeds, COLORS):
                data = sorted((x for x in raw[seed].values() if x["trajectory"] == kind), key=lambda x:x["gs"])
                curves = list(segments(data, key))
                ax.add_collection(LineCollection(curves, colors=c, linewidths=0.55, alpha=0.68))
                ax.scatter([r["gs"] for r in data],[r[key] for r in data],s=.8,color=c,alpha=.6)
            matched = [r for r in point if r.get("trajectory") == kind]
            ax.add_collection(LineCollection(list(segments(matched, key+"_mean")), colors="#151515",linewidths=.95))
            means = [r for r in matched if key+"_mean" in r]
            ax.scatter([r["gs"] for r in means],[r[key+"_mean"] for r in means], s=.9,color="#151515")
            ax.autoscale_view()
            ax.set_ylabel(label)
            ax.set_title(heading,loc="left",fontsize=11)
            ax.grid(axis="y", alpha=.2)
        axes[-1].set_xlabel("Factual training windows (GS)")
        axes[-1].set_xlim(0, max(1,max((max(d, default=0) for d in raw.values()),default=target)))
        handles = [Line2D([0],[0],color=c,label=str(seed)) for seed,c in zip(seeds,COLORS)]
        handles.append(Line2D([0],[0],color="#151515",label=f"{len(seeds)}-seed mean"))
        axes[0].legend(handles=handles,ncols=len(handles),fontsize=8,loc="upper right")
        fig.savefig(folder/f"training_{key}.png",dpi=180)
        plt.close(fig)
    fig, axes = plt.subplots(2, 1, figsize=(10, 7), sharex=True, layout="constrained")
    for ax,key,label in zip(axes,METRICS,("Raw system reward","Mean penalized E2E latency (ms)")):
        for seed,c in zip(seeds,COLORS):
            data = [evals[seed][gs] for gs in sorted(evals[seed])]
            ax.plot([r["gs"] for r in data],[r[key] for r in data],".-",lw=.9,color=c,label=str(seed))
        matched = [r for r in eval_point if key+"_mean" in r]
        ax.plot([r["gs"] for r in matched],[r[key+"_mean"] for r in matched],"o-",lw=1.7,ms=4,color="#151515",label=f"{len(seeds)}-seed mean")
        ax.set_ylabel(label)
        ax.grid(axis="y", alpha=.2)
    axes[0].set_title("Frozen evaluation on demand A",loc="left")
    axes[0].legend(ncols=3,fontsize=8)
    axes[-1].set_xlabel("Model checkpoint (GS)")
    fig.savefig(folder/"frozen_A.png",dpi=160)
    plt.close(fig)


def report(args):
    seeds = getattr(args, "seeds", SEEDS)
    training = {s:{} for s in seeds}
    fixed = {s:{} for s in seeds}
    suffix, availability = [], []
    for seed in seeds:
        stages = list(args.stage_root)
        if args.root:
            stages.extend(args.root/str(seed)/f"gs{n}" for n in (368,704,5040))
        if args.long_root:
            stages.append(args.long_root)
        receipts = []
        for stage in dict.fromkeys(stages):
            info = read_stage(stage, seed, training[seed], fixed[seed], suffix)
            if info is not None:
                receipts.append(info)
        verified = []
        for gs,src in ((0,args.initial_a),(96,args.handover_a)):
            if src is not None:
                if args.root is None:
                    raise ValueError("Archived evaluations need the per-seed cold-run root for identity checks")
                worker = args.root/str(seed)/"gs368"/"workers/paired"/str(seed)
                if add_archived_A(src,seed,gs,worker,fixed[seed]):
                    verified.append(gs)
        available = set(training[seed])
        if min(available,default=1)<1 or max(available,default=0)>args.target:
            raise ValueError(f"Seed {seed} has out-of-budget training rows")
        availability.append(dict(seed=seed, available_training_windows=len(available), target=args.target,
                                 missing_training_windows=args.target-len(available),
                                 reached_target=len(available)==args.target, archived_a_verified=verified,
                                 frozen_A_checkpoints=sorted(fixed[seed]), observed_stages=receipts))
    # All A checkpoints should have exactly the same registered demand, including the archived references.
    eval_hashes = {r["arrival_hash"] for data in fixed.values() for r in data.values()}
    if len(eval_hashes)>1:
        raise ValueError("A evaluations use different external demands")
    pt = pointwise(training,range(1,args.target+1))
    checkpoints = {k for d in fixed.values() for k in d}
    checkpoints.update(range(368, args.target + 1, 336))
    checkpoints.add(args.target)
    if args.initial_a:
        checkpoints.add(0)
    if args.handover_a:
        checkpoints.add(96)
    ep = pointwise(fixed, sorted(checkpoints))
    out = args.output
    out.mkdir(parents=True,exist_ok=True)
    save_csv(out/'training_raw.csv',[r for seed in seeds for _,r in sorted(training[seed].items())],
             ("seed", "gs", "case_id", "trajectory", "period", *METRICS))
    save_csv(out/'training_pointwise.csv',pt)
    save_csv(out/'frozen_A.csv',[r for seed in seeds for _,r in sorted(fixed[seed].items())],
             ("seed", "gs", "case_id", "trajectory", "period", *METRICS))
    save_csv(out/'frozen_A_means.csv',ep)
    save_csv(out/'post_budget_physics.csv',suffix,("seed", "cycle", "trajectory", "period", *METRICS))
    (out/'coverage.json').write_text(json.dumps(availability,indent=2), encoding='utf-8')
    draw(out,training,pt,fixed,ep,seeds,args.target)
    for r in availability:
        print(r['seed'],r['available_training_windows'],'/',r['target'],'settled training windows; A checkpoints',r['frozen_A_checkpoints'])


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, help="Root containing <seed>/gs368, gs704 and optionally gs5040")
    p.add_argument("--long-root", type=Path, help="Shared 704-onward workers directory's parent stage root")
    p.add_argument("--stage-root", type=Path, action="append", default=[], help="Shared stage root with workers/paired/<seed>, repeatable")
    p.add_argument("--initial-a", type=Path, help="Optional archived zero-update A evaluations by seed")
    p.add_argument("--handover-a", type=Path, help="Optional archived 96-GS A evaluations by seed")
    p.add_argument("--target", type=int, default=5040)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--seeds", type=int, nargs="+", default=SEEDS)
    args = p.parse_args()
    if not args.root and not args.stage_root:
        p.error("Supply --root or at least one --stage-root")
    report(args)


if __name__ == "__main__":
    main()
