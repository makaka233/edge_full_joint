"""Zero-GS physical stress test of scheduling initialization at matched demand and D/T."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from contextlib import ExitStack, nullcontext
import gzip
from hashlib import file_digest
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
import torch

from edge_joint import matched_service as native
from research.D_LEARNED.policy import install
from research.DST_ARCHITECTURE_AUDIT.scheduler_control import fixed_decisions, period_rows, run_episode
from research.S_LATENCY.replay import PAIRED_FIELDS
from research.S_LEARNED.joint import enable_outcome
from research.S_LEARNED.paired_report import load_arm, read, write
from scripts import exp115_parallel, exp115_train
from scripts.joint_compare_frozen import save
from scripts.prepare_joint_inputs import prepare


SEEDS = tuple(range(20261113, 20261118))
CASES = ((20271214, 73), (20271215, 74), (20271221, 81))
PERIODS = 16


def case_key(demand, index):
    return f"{demand}.test.{index}"


def specimen(root, seed, demand, index, arm):
    return root/case_key(demand, index)/str(seed)/arm


def evaluate(job):
    root, seed, demand, index, arm = job
    folder = specimen(root, seed, demand, index, arm)
    case = exp115_train.make_case(demand, "test", index, h=168)
    torch.set_num_threads(1)
    native.ROOT = folder/"private"
    native.install("multi")
    learner = native.Learners(seed)
    install(learner)
    if arm == "legacy":
        enable_outcome(learner)
    else:
        enable_outcome(learner, cold_start=True, cold_sampling="resident-count")
    before, counts = learner.hashes(), learner.counts()
    if any(counts.values()) or learner.s.history:
        raise ValueError("Expected a new D/S/T learner with empty state")
    candidate = native.read("runs/results/EXP112/protocol.json")["candidate"]
    with ExitStack() as stack:
        stack.enter_context(patch.object(exp115_parallel, "plan_guard", lambda _: nullcontext()))
        if arm == "cold_same_dt":
            ref = specimen(root, seed, demand, index, "legacy")
            stack.enter_context(fixed_decisions(period_rows(ref), learner))
        run_episode(folder, learner, case, candidate, PERIODS)
    if before != learner.hashes() or counts != learner.counts():
        raise RuntimeError("Physical evaluation altered learner weights or counters")
    save(folder/"identity.json",dict(seed=seed, case=case, arm=arm, hashes=before, counts=counts,
         scheduler_specification=learner.s.specification()))
    m=read(folder/"metrics.json")
    print(seed, case_key(demand,index), arm, round(1000*m["task_penalized"], 2), m["censored"], flush=True)


def original_records(folder):
    hashes = {}
    for name in ("periods.jsonl","flows.json","metrics.json","requests.jsonl.gz"):
        path = folder/name
        opener = gzip.open if path.suffix == ".gz" else open
        with opener(path,"rb") as f:
            hashes[name] = file_digest(f, "sha256").hexdigest()
    return hashes


def reported_arm(folder):
    m, flow, rows, scores = load_arm(folder)
    finished = []
    last_deadline_misses = 0
    with gzip.open(folder/"requests.jsonl.gz","rt",encoding="utf-8") as stream:
        for line in stream:
            r = json.loads(line)
            if r["finish"] is None:
                last_deadline_misses += 1
            else:
                finished.append(r["finish"]-r["arrival"])
    if last_deadline_misses != m["terminal"] or len(finished) != m["completed"]:
        raise ValueError("Physical completion ledger differs from simulator statistics")
    if any(r["requests"] != r["completed"]+r["censored"] for r in rows):
        raise ValueError("Window deadlines and completed counts do not reconcile")
    p = read(folder/"identity.json")
    if p["arm"] != "legacy" and p["scheduler_specification"].get("cold_sampling") != "resident-count":
        raise ValueError("The registered final stress test requires the queue-weighted cold initialization")
    fields = dict(seed=p["seed"], case=p["case"]["id"], arm=p["arm"], periods=len(rows), requests=m["requests"],
        mean_ms=1000*m["task_penalized"], p99_ms=1000*m["p99"], max_ms=1000*float(max(scores)),
        completed_p99_ms=1000*float(np.quantile(finished, .99)) if finished else None,
        completed_max_ms=1000*max(finished) if finished else None, completed=len(finished),
        worst_window_mean_ms=1000*max(r["e2e_penalized"] for r in rows),
        worst_window_period=max(rows,key=lambda r:r["e2e_penalized"])["period"],
        reward=m["reward"], worst_window_reward=m["worst_reward"], severe_windows=m["severe"],
        peaks_backlog=max(r["backlog_out"] for r in rows), deadline_misses=m["censored"],
        dropped=m["dropped"], terminal=m["terminal"], fees=m["total"], request_sha256=flow["request_identity_sha256"])
    return fields, flow, rows, p["hashes"]


def plot_validation(path, totals):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, len(CASES), sharey=True, figsize=(5*len(CASES), 4), layout="constrained")
    for axis, case in zip(axes, CASES, strict=True):
        selected = [r for r in totals if r["case"] == f"EXP115.{case_key(*case)}"]
        for arm, label, color, marker in (("legacy", "Original initialization", "#a24a17", "o"),
                                          ("cold", "Cold-start initialization", "#0072b2", "s")):
            rows = sorted((r for r in selected if r["arm"] == arm), key=lambda r: r["seed"])
            axis.plot(range(len(rows)), [r["mean_ms"]/1000 for r in rows],
                      color=color, marker=marker, label=label)
        axis.set_title(f"Demand {case[0]}, index {case[1]}")
        axis.set_xticks(range(len(SEEDS)), [str(s)[-2:] for s in SEEDS])
        axis.set_xlabel("Network seed suffix (202611xx)")
        axis.grid(axis="y", alpha=.25)
        axis.set_yscale("log")
    axes[0].set_ylabel("Penalized mean latency (seconds, log scale)")
    axes[0].legend()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def summary(root):
    totals, windows, pairs = [], [], []
    matched_autonomous = {}
    for demand,index in CASES:
        reference_flows = None
        for seed in SEEDS:
            reference = None
            arms = ["legacy","cold"]
            if (demand,index) == CASES[0]:
                arms.append("cold_same_dt")
            for arm in arms:
                folder = specimen(root,seed,demand,index,arm)
                fields, flows, rows, hashes = reported_arm(folder)
                if reference_flows is not None and flows != reference_flows:
                    raise ValueError("Network initializations did not observe identical requests and demand")
                reference_flows = flows
                totals.append(fields)
                for r in rows:
                    windows.append(dict(seed=seed,case=case_key(demand,index),arm=arm,**r))
                if reference is None:
                    reference = fields, rows, hashes
                    continue
                m, prior, h = reference
                if any(v != hashes[k] for k,v in h.items() if k not in ("S_online","S_target")):
                    raise ValueError("Another initialized module changed with S")
                if h["S_online"] == hashes["S_online"]:
                    raise ValueError("The two scheduling initializations are identical")
                if arm == "cold_same_dt" and any(r[k] != s[k] for r,s in zip(rows,prior,strict=True) for k in PAIRED_FIELDS):
                    raise ValueError("Forced reference D/T, fees, or request counts changed")
                if arm == "cold_same_dt":
                    cold_path = specimen(root, seed, demand, index, "cold")
                    matched_autonomous[seed] = original_records(folder) == original_records(cold_path)
                pairs.append(dict(seed=seed,case=case_key(demand,index),arm=arm,reference="legacy",
                    same_t_commands=sum(r["action"]==s["action"] for r,s in zip(rows,prior,strict=True)),
                    same_active_layout=sum(r["active_matrix"]==s["active_matrix"] for r,s in zip(rows,prior,strict=True)),
                    same_candidate_layout=sum(r["candidate_matrix"]==s["candidate_matrix"] for r,s in zip(rows,prior,strict=True)),
                    mean_delta_ms=fields["mean_ms"]-m["mean_ms"],p99_delta_ms=fields["p99_ms"]-m["p99_ms"],
                    worst_window_delta_ms=fields["worst_window_mean_ms"]-m["worst_window_mean_ms"],
                    reward_delta=fields["reward"]-m["reward"],deadline_misses_delta=fields["deadline_misses"]-m["deadline_misses"]))
    seed = SEEDS[0]
    first = specimen(root, seed, *CASES[0], "cold")
    second = specimen(root, seed, *CASES[0], "cold_repeat")
    reproduced = original_records(first)
    if reproduced != original_records(second):
        raise ValueError("Independent cold rerun did not reproduce every physical outcome")
    groups = sorted({(r["case"], r["arm"]) for r in totals})
    aggregate = []
    for case,arm in groups:
        group = [r for r in totals if (r["case"],r["arm"]) == (case,arm)]
        aggregate.append(dict(case=case,arm=arm,seeds=len(group),requests_per_seed=group[0]["requests"],
            seed_mean_latency_ms=float(np.mean([r["mean_ms"] for r in group])),
            worst_seed_latency_ms=max(r["mean_ms"] for r in group),
            seed_mean_p99_ms=float(np.mean([r["p99_ms"] for r in group])),
            worst_24s_window_mean_ms=max(r["worst_window_mean_ms"] for r in group),
            worst_raw_reward=min(r["worst_window_reward"] for r in group),
            maximum_penalized_request_ms=max(r["max_ms"] for r in group),
            maximum_finished_request_ms=max(r["completed_max_ms"] for r in group if r["completed"]),
            severe_windows=sum(r["severe_windows"] for r in group),
            seeds_with_deadline_misses=sum(r["deadline_misses"] > 0 for r in group),
            deadline_misses_across_runs=sum(r["deadline_misses"] for r in group),
            terminal_across_runs=sum(r["terminal"] for r in group)))
    # Regenerating a report twice checks the source ledgers both times.
    with TemporaryDirectory(dir=root) as temporary:
        out = Path(temporary)
        write(out/"raw_windows.csv",windows)
        write(out/"summary.csv",totals)
        write(out/"five_seed_summary.csv",aggregate)
        write(out/"paired.csv",pairs)
        plot_validation(out/"cold_start_validation.png",totals)
        save(out/"verified.json",dict(seeds=SEEDS,cases=CASES,periods=PERIODS,arms=len(totals),
             total_windows=len(windows),cold_autonomous_equal_to_matched_dt=matched_autonomous,
             repeat=dict(seed=seed,case=case_key(*CASES[0]),hashes=reproduced)))
        for path in out.iterdir():
            path.replace(root/path.name)



def run(args):
    root = args.output.resolve()
    prepare()
    if args.stage == "report":
        return summary(root)
    root.mkdir(parents=True,exist_ok=True)
    protocol = dict(seeds=SEEDS, cases=CASES, periods=PERIODS, cold_initialization="job-count weighted lottery on deployed hosts", period_seconds=24, tail_seconds=8, training_gs=0,
        primary="autonomous legacy vs cold initial scheduling on all three streams",
        control="cold S with legacy D/T commands and layouts on first stream for all five network seeds",
        reproducibility="first seed, first stream, cold independent rerun",
        measures="penalized request mean, P99, maximum; worst window mean and raw reward; deadline misses and terminal backlog; observed completed P99 and maximum")
    reg = root/"protocol.json"
    if reg.exists():
        if read(reg) != json.loads(json.dumps(protocol)):
            raise ValueError("The directory contains a different registration")
    else:
        save(reg,protocol)
    if args.jobs < 1:
        raise ValueError("Workers must be positive")
    for key in ("OMP_NUM_THREADS","MKL_NUM_THREADS","OPENBLAS_NUM_THREADS"):
        os.environ[key] = "1"
    # The control replay requires complete reference physical records on the same stream.
    with ProcessPoolExecutor(max_workers=args.jobs) as workers:
        for stage in (("legacy",),("cold","cold_repeat","cold_same_dt")):
            if args.stage not in ("all",stage[0]):
                continue
            jobs = []
            for arm in stage:
                for demand,index in CASES:
                    for seed in SEEDS:
                        if arm in ("cold_repeat","cold_same_dt") and (demand,index) != CASES[0]:
                            continue
                        if arm == "cold_repeat" and seed != SEEDS[0]:
                            continue
                        folder = specimen(root,seed,demand,index,arm)
                        if (folder/"identity.json").is_file():
                            continue
                        jobs.append((root,seed,demand,index,arm))
            list(workers.map(evaluate,jobs))
    if args.stage == "all":
        summary(root)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--output",type=Path,required=True)
    cli.add_argument("--jobs",type=int,default=2)
    cli.add_argument("--stage",choices=("all","legacy","cold","report"),default="all")
    run(cli.parse_args())
