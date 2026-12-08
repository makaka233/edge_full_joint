"""Frozen comparison of paired dispatch, original D/S/T and the static physical rule."""
import argparse
import json
import multiprocessing as mp
import shutil
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, replace
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
from research.D_LEARNED.evaluate import restored
from research.FACTUAL_DST import evaluate as frozen
from scripts.prepare_joint_inputs import prepare

CASES = {
    "925": (20390513, 925, 168), "926": (20390514, 926, 168),
    "923": (20390511, 923, 168), "924": (20390512, 924, 168),
}
FRESH = ("925", "926")
SEEDS = (20261113, 20261117)
CHECKPOINTS = (0, 32, 64, 176, 368, 704)


@dataclass(frozen=True)
class Job(frozen.Job):
    native_root: Path
    diagnostic_archive: Path | None = None

    @property
    def checkpoint(self):
        if self.arm in ("native", "cap10.5"):
            return self.native_root / "snapshots" / str(self.seed) / f"{self.gs}.pt"
        return self.root / "candidate" / str(self.seed) / "snapshots" / f"{self.gs}.pt"


def validate_snapshot(job, state):
    if (state.get("seed"), state.get("checkpoint_gs")) != (job.seed, job.gs):
        raise ValueError(f"Checkpoint seed or training budget mismatch: {job.checkpoint}")
    kind = state.get("kind")
    if job.arm in ("native", "cap10.5") or kind == "frozen_snapshot":
        if kind != "frozen_snapshot" or (job.arm == "candidate" and job.gs > 64):
            raise ValueError(f"Unexpected original-policy checkpoint: {job.checkpoint}")
    elif kind != "paired_dispatch_policy" or "paired_dispatch" not in state["state"]["s"]:
        raise ValueError(f"Unexpected paired policy type: {job.checkpoint}")


def restore_candidate(job, path):
    state = torch.load(path, map_location="cpu", weights_only=False)
    validate_snapshot(job, state)
    if state["kind"] == "frozen_snapshot":
        return restored(path)[0]
    from .train import restore_evaluation
    from .scheduler import PairedScheduler
    learner = restore_evaluation(path)
    saved = state["state"]
    if (not isinstance(learner.s, PairedScheduler) or learner.hashes() != saved["hashes"]
            or frozen.native.digest(learner.s.state_dict(include_history=False)) != frozen.native.digest(saved["s"])):
        raise ValueError(f"Restored policy differs from its own saved D/S/T state: {path}")
    return learner


def reuse_diagnostic(job):
    if job.diagnostic_archive is None or job.case in FRESH or job.folder.exists():
        return False
    # Previously measured policies may supply a seen-case cell only when the whole
    # checkpoint file is byte-identical. An independently trained paired policy
    # always needs a physical rollout.
    if job.arm == "candidate":
        return False
    source = replace(job, output=job.diagnostic_archive, diagnostic_archive=None)
    if not (source.folder / "summary.json").is_file():
        return False
    manifest = json.loads((job.diagnostic_archive / "verification.json").read_bytes())
    published = json.loads((source.folder / "summary.json").read_bytes())
    original = manifest["cells"][source.folder.name]
    demand = manifest["demand"][job.case]
    if (original["summary"] != frozen.checksum(source.folder / "summary.json")
            or original["windows"] != published["windows_sha256"]
            or (published["external"], published["trace"]) != (demand["external"], demand["trace"])):
        raise ValueError(f"Seen-case trajectory differs from its original verified manifest: {source.folder}")
    if published["weights"] != frozen.checksum(job.checkpoint):
        return False
    frozen.verify([source], cases=CASES, validate_snapshot=validate_snapshot)
    with TemporaryDirectory(dir=job.output) as tmp:
        result = Path(tmp) / "evidence"
        result.mkdir()
        for name in ("summary.json", "windows.csv"):
            shutil.copyfile(source.folder / name, result / name)
        receipt = dict(source_cell=source.folder.name, source_summary_sha256=frozen.checksum(source.folder / "summary.json"),
                       weights_sha256=published["weights"], request_digest=published["external"],
                       source_windows_sha256=published["windows_sha256"])
        (result / "reused.json").write_text(json.dumps(receipt, indent=2), encoding="utf-8")
        result.rename(job.folder)
    return True


def evaluate(job):
    if not reuse_diagnostic(job):
        frozen.evaluate(job, cases=CASES, restore_candidate=lambda path: restore_candidate(job, path), show_reward=False)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, required=True, help="Contains candidate/<seed>/snapshots")
    p.add_argument("--native-root", type=Path, required=True, help="Original run directory containing snapshots")
    p.add_argument("--output", type=Path, help="Defaults to ROOT/frozen")
    p.add_argument("--diagnostic-archive", type=Path, help="Previously verified 923/924 cells")
    p.add_argument("--arms", nargs="+", choices=("native", "candidate", "cap10.5"), default=["native", "candidate", "cap10.5"])
    p.add_argument("--seeds", nargs="+", type=int, choices=SEEDS, default=SEEDS)
    p.add_argument("--checkpoints", nargs="+", type=int, choices=CHECKPOINTS, default=CHECKPOINTS)
    p.add_argument("--cases", nargs="+", choices=tuple(CASES), default=list(CASES))
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--verify-only", action="store_true")
    p.add_argument("--verification-report", type=Path)
    a = p.parse_args()
    if a.workers < 1:
        p.error("--workers must be positive")
    prepare()
    root = a.root.resolve()
    output = (a.output or root / "frozen").resolve()
    output.mkdir(parents=True, exist_ok=True)
    params = dict(root=root, output=output, native_root=a.native_root.resolve(),
                  diagnostic_archive=a.diagnostic_archive.resolve() if a.diagnostic_archive else None)
    jobs = [Job(arm=arm, seed=seed, gs=gs, case=case, **params) for arm in a.arms if arm != "cap10.5"
            for gs in a.checkpoints for seed in a.seeds for case in a.cases]
    if "cap10.5" in a.arms:
        jobs.extend(Job(arm="cap10.5", seed=SEEDS[0], gs=0, case=case, **params) for case in a.cases)
    for job in jobs:
        if not job.checkpoint.is_file():
            raise FileNotFoundError(job.checkpoint)
    if not a.verify_only:
        if a.workers == 1:
            frozen._worker_init()
            for job in jobs:
                evaluate(job)
        else:
            method = "fork" if "fork" in mp.get_all_start_methods() else "spawn"
            with ProcessPoolExecutor(max_workers=a.workers, initializer=frozen._worker_init,
                                     mp_context=mp.get_context(method)) as pool:
                list(pool.map(evaluate, jobs))
    report = frozen.verify(jobs, cases=CASES, validate_snapshot=validate_snapshot)
    report["registered_fresh"] = list(FRESH)
    paired = {j.checkpoint: j for j in jobs if j.arm == "candidate" and j.gs > 64}
    if paired:
        frozen._worker_init()
        report["restored_candidate_networks"] = {
            f"{j.seed}/{j.gs}": restore_candidate(j, path).hashes() for path, j in paired.items()
        }
    reused = []
    for job in jobs:
        receipt = job.folder / "reused.json"
        if not receipt.is_file():
            continue
        source = json.loads(receipt.read_bytes())
        cell = report["cells"][job.folder.name]
        if (job.case in FRESH or job.arm == "candidate" or source["source_cell"] != job.folder.name
                or (source["source_summary_sha256"], source["source_windows_sha256"], source["weights_sha256"],
                    source["request_digest"]) != (cell["summary"], cell["windows"], cell["weights"],
                                                  report["demand"][job.case]["external"])):
            raise ValueError(f"Inconsistent previously measured control: {job.folder}")
        if job.diagnostic_archive is not None:
            manifest = json.loads((job.diagnostic_archive / "verification.json").read_bytes())
            original = manifest["cells"][job.folder.name]
            if (cell["summary"], cell["windows"], cell["weights"]) != (
                    original["summary"], original["windows"], original["weights"]):
                raise ValueError(f"Seen control differs from the archived manifest: {job.folder}")
        reused.append(job.folder.name)
    report["reused_diagnostic_cells"] = reused
    common = []
    selection = {(j.arm, j.seed, j.gs, j.case): j for j in jobs}
    for j in jobs:
        other = selection.get(("native", j.seed, j.gs, j.case))
        if j.arm != "candidate" or j.gs > 64 or other is None:
            continue
        same = (j.folder / "windows.csv").read_bytes() == (other.folder / "windows.csv").read_bytes()
        common.append(dict(seed=j.seed, gs=j.gs, case=j.case, periods=168, identical_csv=same))
    report["common_prefix_comparison"] = common
    report["candidate_training_end"] = {}
    for j in paired.values():
        finished = j.checkpoint.parent.parent / "finished.json"
        if j.gs != 704 or not finished.exists():
            continue
        terminal = json.loads(finished.read_bytes())
        snapshot = torch.load(j.checkpoint, weights_only=False, map_location="cpu")
        if (terminal["seed"], terminal["gs"], terminal["stopped"], terminal["hashes"], terminal["counts"]) != (
                j.seed, j.gs, False, snapshot["state"]["hashes"], snapshot["original_counts"]):
            raise ValueError(f"Frozen policy does not match actual training termination: {j.checkpoint}")
        report["candidate_training_end"][str(j.seed)] = terminal
    lock = root / "algorithm_locked.json"
    if lock.is_file():
        report["pre_evaluation_lock"] = json.loads(lock.read_bytes())
    if any(report["cells"][j.folder.name]["periods"] != 168 for j in jobs):
        raise ValueError("Every paired-dispatch test must contain the full 168-window physical trajectory")
    if a.verification_report:
        a.verification_report.parent.mkdir(parents=True, exist_ok=True)
        a.verification_report.write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")


if __name__ == "__main__":
    main()
