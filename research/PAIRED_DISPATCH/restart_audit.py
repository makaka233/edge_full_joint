"""Compare an interrupted run to its exact-prefix restart and replace stale evaluations."""
import argparse
import json
import os
from pathlib import Path

import torch
from .evaluate import CASES, Job, SEEDS, evaluate, frozen, validate_snapshot


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--original", type=Path, required=True, help="Interrupted candidate seed directory")
    p.add_argument("--native-root", type=Path, required=True)
    p.add_argument("--seed", choices=SEEDS, type=int, required=True)
    p.add_argument("--repair", action="store_true", help="Keep stale evidence and rerun it physically")
    a = p.parse_args()
    root, original = a.root.resolve(), a.original.resolve()
    output = root / "frozen"
    replaced = root / "interrupted_evaluations"
    replaced.mkdir(exist_ok=True)
    frozen._worker_init()
    points = sorted(int(path.stem) for path in (original / "snapshots").glob("*.pt"))
    if not points:
        raise ValueError("Missing interrupted source snapshots")
    results = []
    for gs in points:
        old = original / "snapshots" / f"{gs}.pt"
        new = root / "candidate" / str(a.seed) / "snapshots" / f"{gs}.pt"
        before = torch.load(old, weights_only=False, map_location="cpu")
        after = torch.load(new, weights_only=False, map_location="cpu")
        source = Job(root, output, "candidate", a.seed, gs, "923", a.native_root.resolve())
        validate_snapshot(source, before)
        validate_snapshot(source, after)
        old_sha, new_sha = frozen.checksum(old), frozen.checksum(new)
        result = dict(gs=gs, interrupted_sha256=old_sha, successful_sha256=new_sha,
                      same_file=old_sha == new_sha, same_full_saved_state=frozen.native.digest(before)==frozen.native.digest(after),
                      same_networks=before["state"]["hashes"]==after["state"]["hashes"],
                      same_counts=before["original_counts"]==after["original_counts"], repairs={})
        for case in CASES:
            job = Job(root, output, "candidate", a.seed, gs, case, a.native_root.resolve())
            summary = job.folder / "summary.json"
            if not summary.is_file():
                continue
            entry = json.loads(summary.read_bytes())
            if entry["weights"] == new_sha:
                continue
            if entry["weights"] != old_sha:
                raise ValueError(f"Unexpected third source checkpoint for {job.folder}")
            if not a.repair:
                result["repairs"][case] = "requires_new_source_replay"
                continue
            archived = replaced / f"{job.folder.name}_{old_sha}"
            if archived.exists():
                raise FileExistsError(archived)
            job.folder.rename(archived)
            evaluate(job)
            frozen.verify([job], cases=CASES, validate_snapshot=validate_snapshot)
            current = json.loads(summary.read_bytes())
            result["repairs"][case] = dict(old_weights=old_sha, new_weights=new_sha,
                                           old_windows=entry["windows_sha256"], new_windows=current["windows_sha256"],
                                           same_trajectory=(archived/"windows.csv").read_bytes()==(job.folder/"windows.csv").read_bytes())
        results.append(result)
    report = root / ("restart_verification.json" if a.repair else "restart_comparison.json")
    temp = report.with_suffix(".tmp")
    temp.write_text(json.dumps(dict(seed=a.seed, checkpoints=results), indent=2), encoding="utf-8")
    os.replace(temp, report)
    print("Verified", len(points), "overlapping saved states", flush=True)


if __name__ == "__main__":
    main()
