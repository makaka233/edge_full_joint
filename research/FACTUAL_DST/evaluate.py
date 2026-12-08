"""Evaluate frozen D/S/T policies on the same registered request streams."""
import argparse
import csv
import hashlib
import json
import math
import multiprocessing as mp
import os
from concurrent.futures import ProcessPoolExecutor
from contextlib import ExitStack, nullcontext
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import torch
from edge_joint import matched_service as native
from edge_joint.joint_report import physical_evaluation
from research.D_LEARNED.evaluate import restored
from scripts import exp115_parallel, exp115_train
from scripts.prepare_joint_inputs import prepare


CASES = {
    "A": (20261113, 0, 168),
    "923": (20390511, 923, 168),
    "924": (20390512, 924, 168),
    "101": (20270923, 101, 16),
    "102": (20270924, 102, 16),
}
PHASES = [0, 32, 64, 96, 176, 368, 704]
SEEDS = [20261113, 20261117]
WINDOW_COLUMNS = (
    "period", "requests", "reward_raw", "e2e_penalized", "censored", "drops",
    "backlog_in", "backlog_out", "holding_cost", "switch_cost", "action",
    "active_matrix", "candidate_matrix", "trace_sha256", "external_sha256",
)


@dataclass(frozen=True)
class Job:
    root: Path
    output: Path
    arm: str
    seed: int
    gs: int
    case: str

    @property
    def checkpoint(self):
        if self.arm in ("native", "cap10.5"):
            path = self.root / "native" / "snapshots" / str(self.seed)
        else:
            path = self.root / self.arm / str(self.seed) / "snapshots"
        return path / f"{self.gs}.pt"

    @property
    def folder(self):
        return self.output / f"{self.arm}_{self.seed}_{self.gs}_{self.case}"


def checksum(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def encode_hashes(values):
    return hashlib.sha256("\n".join(values).encode("ascii")).hexdigest()


def _worker_init():
    torch.set_num_threads(1)
    native.install("multi")


def evaluate(job, *, cases=None, restore_candidate=None, show_reward=True):
    cases = CASES if cases is None else cases
    checkpoint = job.checkpoint
    source = checksum(checkpoint)
    target = job.folder
    if (target / "summary.json").is_file():
        entry = json.loads((target / "summary.json").read_text())
        if (entry["weights"], entry["arm"], entry["seed"], entry["gs"], entry["case"]) != (
            source, job.arm, job.seed, job.gs, job.case
        ):
            raise ValueError(f"Existing evaluation is for a different checkpoint: {target}")
        if entry["windows_sha256"] != checksum(target / "windows.csv"):
            raise ValueError(f"Changed or incomplete per-window evidence: {target}")
        return target

    case_seed, index, periods = cases[job.case]
    # All mutable plan caches are private to this evaluation. The native lock
    # normally protects shared plan creation and is redundant in a private cache.
    with TemporaryDirectory(dir=job.output) as tmp:
        work = Path(tmp)
        native.ROOT = work / "plans"
        if job.arm in ("native", "cap10.5"):
            learner, identity = restored(checkpoint)
            if (identity["seed"], identity["training_gs"]) != (job.seed, job.gs):
                raise ValueError(f"Native checkpoint metadata mismatch: {checkpoint}")
        else:
            if restore_candidate is None:
                from research.FACTUAL_DST.train import restore_evaluation
                restore_candidate = restore_evaluation
            learner = restore_candidate(checkpoint)
        if learner.seed != job.seed:
            raise ValueError("Restored learner seed mismatch")
        case = exp115_train.make_case(case_seed, "test", index, h=168)
        candidate = native.read("runs/results/EXP112/protocol.json")["candidate"]
        with ExitStack() as stack:
            stack.enter_context(patch.object(exp115_parallel, "plan_guard", lambda _: nullcontext()))
            options = {}
            if job.arm == "cap10.5":
                from research.DST_ZERO_FRONTIER.attainable import make_layouts
                from research.S_LATENCY.dispatch import DispatchWeights, policy_context
                env = native.world(case, candidate)
                env.w.t = 0
                matrix = make_layouts(env, caps=(10.5,), scenarios=12, temperature=.015)["cap10.5"][0]
                stack.enter_context(patch.object(learner.s, "observe_dispatch", None))
                stack.enter_context(policy_context(learner, DispatchWeights()))
                options.update(policy="keep", placement_transform=lambda env, native_matrix, period: matrix)
            outcome = physical_evaluation(learner, case, candidate, periods=periods, **options)
        if job.arm == "cap10.5" and (len({r["active_matrix"] for r in outcome["rows"]}) != 1
                or any(r["action"] != "KEEP" for r in outcome["rows"][1:])):
            raise ValueError("Static cap10.5 reference changed placement")
        if (outcome["train"] or outcome["new_T_updates"] or not outcome["complete_episode"]
                or len(outcome["rows"]) != periods or len(outcome["external_step_hashes"]) != periods):
            raise ValueError("Frozen trajectory failed horizon or no-update checks")

        evidence = work / "evidence"
        evidence.mkdir()
        with (evidence / "windows.csv").open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, WINDOW_COLUMNS, extrasaction="ignore")
            writer.writeheader()
            for row, external in zip(outcome["rows"], outcome["external_step_hashes"], strict=True):
                if not row.get("trace_sha256"):
                    raise ValueError("Missing per-window physical request identity")
                writer.writerow({**row, "external_sha256": external})

        m = outcome["metrics"]
        entry = dict(case=job.case, case_seed=case_seed, index=index, periods=periods,
                     seed=job.seed, gs=job.gs, arm=job.arm, weights=source,
                     trace=outcome["trace_hash"], external=encode_hashes(outcome["external_step_hashes"]),
                     windows_sha256=checksum(evidence / "windows.csv"),
                     requests=m["requests"], reward=m["reward"], mean_ms=1000*m["task_penalized"],
                     p99_ms=1000*m["p99"], fee=m["total"], severe=m["severe"],
                     censored=m["censored"], dropped=m["dropped"], terminal=m["terminal"],
                     redeploy=m["redeploy"], worst_reward=min(r["reward_raw"] for r in outcome["rows"]))
        (evidence / "summary.json").write_text(json.dumps(entry, indent=2, allow_nan=False), encoding="utf-8")
        os.replace(evidence, target)
        if show_reward:
            print(job.arm, job.seed, job.gs, job.case, f'{entry["reward"]:.6f}', flush=True)
    return target


def verify(jobs, *, cases=None, validate_snapshot=None):
    cases = CASES if cases is None else cases
    signatures = {}
    checked = set()
    cells = {}
    demand = {}
    for job in jobs:
        if job.checkpoint not in checked:
            snapshot = torch.load(job.checkpoint, weights_only=False, map_location="cpu")
            if validate_snapshot is None:
                expected_kind = "continuous_factual_policy" if job.arm == "candidate" and job.gs > 64 else "frozen_snapshot"
                if (snapshot.get("kind"), snapshot.get("seed"), snapshot.get("checkpoint_gs")) != (expected_kind, job.seed, job.gs):
                    raise ValueError(f"Unmatched source checkpoint at {job.checkpoint}")
            else:
                validate_snapshot(job, snapshot)
            checked.add(job.checkpoint)
        summary = json.loads((job.folder / "summary.json").read_text())
        path = job.folder / "windows.csv"
        if summary["windows_sha256"] != checksum(path) or summary["weights"] != checksum(job.checkpoint):
            raise ValueError(f"Evaluation evidence or checkpoint changed at {job.folder}")
        case_seed, index, periods = cases[job.case]
        identity = (job.arm, job.seed, job.gs, job.case, case_seed, index, periods)
        if identity != tuple(summary[k] for k in ("arm", "seed", "gs", "case", "case_seed", "index", "periods")):
            raise ValueError(f"Evaluation identity mismatch at {job.folder}")
        with path.open(newline="") as stream:
            rows = list(csv.DictReader(stream))
        if [int(r["period"]) for r in rows] != list(range(1, periods + 1)):
            raise ValueError(f"Non-contiguous evaluation windows at {job.folder}")
        arrivals = tuple((r["trace_sha256"], r["external_sha256"], int(r["requests"])) for r in rows)
        signature = (arrivals, summary["trace"])
        if signature != signatures.setdefault(job.case, signature):
            raise ValueError(f"Paired evaluations have different physical requests at {job.folder}")
        if encode_hashes([r["external_sha256"] for r in rows]) != summary["external"]:
            raise ValueError(f"External request digest mismatch at {job.folder}")
        n = sum(int(r["requests"]) for r in rows)
        demand[job.case] = dict(seed=case_seed, index=index, periods=periods, requests=n,
                                trace=summary["trace"], external=summary["external"])
        changed = sum(prev["active_matrix"] != cur["active_matrix"] for prev, cur in zip(rows, rows[1:]))
        commands = sum(r["action"] == "REDEPLOY" for r in rows)
        if any(prev["active_matrix"] != cur["active_matrix"] and cur["action"] != "REDEPLOY"
               for prev, cur in zip(rows, rows[1:])):
            raise ValueError(f"Uncommanded physical placement change at {job.folder}")
        cells[job.folder.name] = dict(weights=summary["weights"], windows=summary["windows_sha256"],
                                      summary=checksum(job.folder / "summary.json"), periods=periods,
                                      redeploy_commands=commands, actual_placement_changes=changed,
                                      noop_redeploy_commands=commands-changed)
        if n != summary["requests"]:
            raise ValueError(f"Request totals disagree at {job.folder}")
        observed = {
            "reward": sum(float(r["reward_raw"]) for r in rows) / periods,
            "mean_ms": sum(int(r["requests"]) * float(r["e2e_penalized"]) for r in rows) * 1000 / n,
            "fee": sum(float(r["holding_cost"]) + float(r["switch_cost"]) for r in rows),
            "redeploy": sum(r["action"] == "REDEPLOY" for r in rows),
            "severe": sum(float(r["reward_raw"]) <= -20 for r in rows),
            "censored": sum(int(r["censored"]) for r in rows),
            "dropped": sum(int(r["drops"]) for r in rows),
        }
        for key, value in observed.items():
            if not math.isclose(summary[key], value, abs_tol=1e-8, rel_tol=1e-10):
                raise ValueError(f"{key} disagrees with its window records at {job.folder}")
    print(f"Verified {len(jobs)} frozen evaluation cells on {len(signatures)} request streams", flush=True)
    return dict(evaluations=len(jobs), distinct_checkpoints=len(checked),
                evaluated_windows=sum(v["periods"] for v in cells.values()), demand=demand, cells=cells)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, required=True, help="Parent of the native and candidate training directories")
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--arms", nargs="+", choices=("native", "candidate", "cap10.5"), default=["native", "candidate", "cap10.5"])
    p.add_argument("--seeds", nargs="+", type=int, default=SEEDS)
    p.add_argument("--checkpoints", nargs="+", type=int, default=PHASES)
    p.add_argument("--cases", nargs="+", choices=tuple(CASES), default=list(CASES))
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--verify-only", action="store_true", help="Recheck all stored hashes, physical pairings and aggregate metrics")
    p.add_argument("--verification-report", type=Path, help="Write verified request, weight, summary and window identities to JSON")
    a = p.parse_args()
    if a.workers < 1:
        p.error("--workers must be positive")
    prepare()
    root, output = a.root.resolve(), a.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    jobs = [Job(root, output, arm, seed, gs, case) for gs in a.checkpoints
            for arm in a.arms for seed in a.seeds for case in a.cases
            if arm != "cap10.5" or (gs == 0 and seed == SEEDS[0])]
    for j in jobs:
        if not j.checkpoint.is_file():
            raise FileNotFoundError(j.checkpoint)
    if not a.verify_only and a.workers == 1:
        _worker_init()
        for j in jobs:
            evaluate(j)
    elif not a.verify_only:
        method = "fork" if "fork" in mp.get_all_start_methods() else "spawn"
        with ProcessPoolExecutor(max_workers=a.workers, initializer=_worker_init,
                                 mp_context=mp.get_context(method)) as pool:
            list(pool.map(evaluate, jobs))
    report = verify(jobs)
    if a.verification_report:
        a.verification_report.parent.mkdir(parents=True, exist_ok=True)
        a.verification_report.write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")


if __name__ == "__main__":
    main()
