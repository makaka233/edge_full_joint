"""Run original frozen D/T at 704 GS with the paired candidate's S on seen demands."""
import argparse
import json
import multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory

from research.D_LEARNED.evaluate import restored
from scripts.prepare_joint_inputs import prepare
from .evaluate import CASES, SEEDS, Job, frozen, restore_candidate, validate_snapshot

ARM = "native_dt_paired_s"


def sources(job):
    original = replace(job, arm="native").checkpoint
    return dict(native_dt_sha256=frozen.checksum(original), paired_s_sha256=frozen.checksum(job.checkpoint))


def mixed_policy(job):
    source = sources(job)
    original = replace(job, arm="native")
    original_model, identity = restored(original.checkpoint)
    if (identity["seed"], identity["training_gs"]) != (job.seed, 704):
        raise ValueError("Original D/T source does not match the registered seed and budget")
    original_rng = frozen.native.random_state()
    paired = restore_candidate(replace(job, arm="candidate"), job.checkpoint)
    frozen.native.restore_random(original_rng)
    original_hashes, paired_hashes = original_model.hashes(), paired.hashes()
    original_model.s = paired.s
    expected = {k: paired_hashes[k] if k in ("S_online", "S_target") else v for k, v in original_hashes.items()}
    if original_model.hashes() != expected:
        raise ValueError("Scheduler exchange changed a protected D/T network")
    source.update(combined_policy_hashes=expected,
                  complete_paired_scheduler=frozen.native.digest(paired.s.state_dict(include_history=False)))
    return original_model, source


def run(job):
    if job.folder.is_dir():
        return
    original_model, source = mixed_policy(job)
    with TemporaryDirectory(dir=job.output) as tmp:
        staged = replace(job, output=Path(tmp))
        frozen.evaluate(staged, cases=CASES, restore_candidate=lambda path: original_model, show_reward=False)
        (staged.folder / "sources.json").write_text(json.dumps(source, indent=2), encoding="utf-8")
        staged.folder.rename(job.folder)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", required=True, type=Path)
    p.add_argument("--native-root", required=True, type=Path)
    p.add_argument("--output", required=True, type=Path)
    p.add_argument("--workers", default=2, type=int)
    p.add_argument("--verify-only", action="store_true")
    a = p.parse_args()
    if a.workers < 1:
        p.error("--workers must be positive")
    prepare()
    root, out = a.root.resolve(), a.output.resolve()
    out.mkdir(parents=True, exist_ok=True)
    jobs = [Job(root, out, ARM, s, 704, c, a.native_root.resolve()) for s in SEEDS for c in ("923", "924")]
    if not a.verify_only:
        method = "fork" if "fork" in mp.get_all_start_methods() else "spawn"
        with ProcessPoolExecutor(max_workers=a.workers, initializer=frozen._worker_init,
                                 mp_context=mp.get_context(method)) as pool:
            list(pool.map(run, jobs))
    controls = [replace(j, arm="native", output=root / "frozen") for j in jobs]
    report = frozen.verify(jobs + controls, cases=CASES, validate_snapshot=validate_snapshot)
    report["sources"] = {}
    frozen._worker_init()
    expected = {}
    for j in jobs:
        if j.seed not in expected:
            _, expected[j.seed] = mixed_policy(j)
        recorded = json.loads((j.folder / "sources.json").read_bytes())
        if recorded != expected[j.seed]:
            raise ValueError(f"Crossover source mismatch: {j.folder}")
        report["sources"][j.folder.name] = recorded
    (out / "verification.json").write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")


if __name__ == "__main__":
    main()
