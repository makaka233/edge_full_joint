"""Schedule paired full frozen checks as new from-zero snapshots become available."""
import argparse
from concurrent.futures import ThreadPoolExecutor, wait, FIRST_COMPLETED
import json
import os
from pathlib import Path
import subprocess
import sys
import time

PROJECT = Path(__file__).resolve().parents[2]


def jobs(seeds, checkpoints, cases):
    for gs in checkpoints:
        for seed in seeds:
            for case in cases:
                yield ("location", gs, seed, case)
                if gs in (0, 368, checkpoints[-1]) or case == cases[0]:
                    yield ("native", gs, seed, case)
                if gs in (368, checkpoints[-1]):
                    yield ("location_head_off", gs, seed, case)


def inputs(args, job):
    arm, gs, seed, case = job
    source = "location" if arm == "location_head_off" else arm
    suffix = Path(source) / "snapshots" / str(seed) / f"{gs}.pt"
    path = args.train / suffix
    if not path.is_file() and args.continuation is not None:
        path = args.continuation / suffix
    head = path.with_suffix(".head.pt") if arm == "location" else None
    initial = None
    if gs == 0 and args.initial_cache and not (arm == "location" and seed == args.seeds[0] and case == args.cases[0]):
        initial = args.initial_cache / str(seed) / "0" / case
    return path, head, initial


def main(args):
    entries = list(jobs(args.seeds, args.checkpoints, args.cases))
    def priority(job):
        arm, gs, seed, case = job
        # Complete the trained checkpoints first when available. Within that
        # group alternate seeds and populations so both holdouts receive work.
        if gs==0 and arm=="location":
            tier = 0
        elif gs in (368,704) and arm=="location":
            tier = 1
        elif gs in (368,704) and arm=="location_head_off":
            tier = 2
        elif gs in (368,704) or gs==0:
            tier = 3
        else:
            tier = 4
        return tier, gs if tier<4 else seed, arm!="location", seed, case!=args.cases[0], gs
    entries.sort(key=priority)
    env = dict(os.environ, OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")
    args.output.mkdir(exist_ok=True, parents=True)
    log_dir = args.output / "logs"
    log_dir.mkdir(exist_ok=True)
    def ready(job):
        path, head, initial = inputs(args, job)
        return (path.is_file() and path.with_suffix(".json").is_file() and (not head or head.is_file())
                and (not initial or (initial / "complete.json").is_file()))
    def capacity():
        limit = args.workers
        if args.worker_limit_file and args.worker_limit_file.exists():
            limit = max(0, min(limit, int(args.worker_limit_file.read_text().strip())))
        return limit
    def memory_available():
        info = Path("/proc/meminfo")
        if not args.min_available_mib or not info.exists():
            return True
        available = next(int(line.split()[1]) for line in info.read_text().splitlines() if line.startswith("MemAvailable:"))
        return available >= 1024 * args.min_available_mib
    def run(job):
        arm, gs, seed, case = job
        path, head, initial = inputs(args, job)
        dest = args.output / arm / str(seed) / str(gs) / case
        cmd = [sys.executable, "-m", "research.DST_ZERO_FRONTIER.evaluate", "--checkpoint", str(path),
               "--expected-seed", str(seed), "--expected-gs", str(gs), "--case", case, "--output", str(dest)]
        if head:
            cmd.extend(["--head", str(head)])
        if initial:
            cmd.extend(["--initial-cache", str(initial)])
        receipt = dest / "complete.json"
        if receipt.is_file():
            import hashlib
            saved = json.loads(receipt.read_bytes())["registration"]
            def digest_file(file):
                with file.open("rb") as handle:
                    return hashlib.file_digest(handle, "sha256").hexdigest()
            if ((saved["seed"],saved["gs"],saved["case"],saved["checkpoint_sha256"],saved["head_sha256"])
                    == (seed,gs,case,digest_file(path),digest_file(head) if head else None)):
                return
            raise ValueError(f"Conflicting completed evaluation at {dest}")
        log = log_dir / f"{arm}_{gs}_{seed}_{case}.log"
        with log.open("w", encoding="utf-8") as stream:
            p = subprocess.run(cmd, cwd=PROJECT, env=env, stdout=stream, stderr=subprocess.STDOUT)
        if p.returncode:
            raise RuntimeError(f"Frozen evaluation failed: {log}")
        print(*job, flush=True)
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        active = {}
        while entries or active:
            for job in entries.copy():
                if len(active) >= capacity() or not memory_available():
                    break
                if ready(job):
                    active[pool.submit(run, job)] = job
                    entries.remove(job)
                    break  # Let the starting worker allocate memory before admitting another.
            if active:
                done, _ = wait(active, timeout=5, return_when=FIRST_COMPLETED)
                for future in done:
                    active.pop(future)
                    future.result()
            elif args.wait_for_training:
                time.sleep(5)
            else:
                raise RuntimeError(f"Missing {len(entries)} registered evaluation inputs, first: {entries[0]}")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--train", type=Path, required=True)
    cli.add_argument("--continuation", type=Path, help="Optional second root for continued training snapshots")
    cli.add_argument("--output", type=Path, required=True)
    cli.add_argument("--initial-cache", type=Path)
    cli.add_argument("--seeds", type=int, nargs="+", default=list(range(20261113,20261118)))
    cli.add_argument("--checkpoints", type=int, nargs="+", default=[0,96,192,368])
    cli.add_argument("--cases", choices=("A","B"), nargs="+", default=["A","B"])
    cli.add_argument("--workers", type=int, default=2)
    cli.add_argument("--worker-limit-file", type=Path, help="Optional live ceiling for concurrent evaluations")
    cli.add_argument("--min-available-mib", type=int, default=0, help="Linux memory headroom before starting a worker")
    cli.add_argument("--wait-for-training", action="store_true")
    args = cli.parse_args()
    for name in ("train","continuation","output","initial_cache"):
        value = getattr(args,name)
        if value is not None:
            setattr(args,name,value.resolve())
    main(args)
