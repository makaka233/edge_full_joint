"""Train the improved deployment, dispatch, and timing policies from independent random starts."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import subprocess
import sys
from time import monotonic

from scripts.prepare_joint_inputs import PROJECT, prepare


SEEDS = tuple(range(20261113, 20261118))


def train_seed(seed, root, windows):
    worker = root / "training" / "workers" / "paired" / str(seed)
    log = root / f"seed_{seed}.log"
    args = [sys.executable, "-u", "-m", "scripts.train_paired_joint", "--seed", str(seed),
            "--arm", "paired", "--root", str(root / "training"), "--staged-timing",
            "--timing-system-credit", "risk", "--timing-bounded-queue", "--online-improvements",
            "--until-gs", str(windows), "--checkpoint-dir", str(root / "snapshots")]
    env = dict(os.environ, OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1")
    started = monotonic()
    print(f"Starting {seed}. Training log: {log}", flush=True)
    with log.open("x", encoding="utf-8") as out:
        result = subprocess.run(args, cwd=PROJECT, env=env, stdout=out, stderr=subprocess.STDOUT)
    if result.returncode:
        return dict(seed=seed, status="error", exit_code=result.returncode, log=str(log))
    receipt = json.loads((worker / "finished.json").read_text())
    status = "stopped" if receipt["stopped"] else "complete"
    if not receipt["stopped"] and receipt["checkpoint_gs"] != windows:
        raise RuntimeError(f"{seed}: unexpected actual budget in {worker/'finished.json'}")
    if status == "complete":
        d_updates = (worker / "online_deployment.jsonl").read_text().splitlines()
        timing = [json.loads(line)["fit"] for line in (worker / "online_timing.jsonl").read_text().splitlines()]
        cycles, remainder = divmod(windows - 368, 336)
        expected_d = 2 * (1 + cycles) + sum(remainder // 2 >= period for period in (56, 136))
        expected_pairs = (1 + cycles) * 21 + remainder // 16
        if len(d_updates) != expected_d or timing[-1]["seen"] != expected_pairs:
            raise RuntimeError(f"{seed}: completed budget without the registered online D/T updates")
    data = dict(seed=seed, status=status, **receipt, elapsed_total_seconds=monotonic()-started, log=str(log))
    print(f"{seed}: {status}, {receipt['checkpoint_gs']} GS. {worker/'last.pt'}", flush=True)
    return data


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("runs/results/improved_from_zero"))
    parser.add_argument("--seeds", nargs="+", type=int, default=SEEDS)
    parser.add_argument("--jobs", type=int, default=2, help="Number of independent CPU training processes")
    parser.add_argument("--windows", type=int, default=5040, choices=(368, 704, 1712, 5040))
    args = parser.parse_args()
    if args.jobs < 1 or len(set(args.seeds)) != len(args.seeds):
        parser.error("Use a positive worker count and distinct seeds.")
    prepare()
    root = args.root.resolve()
    root.mkdir(parents=True, exist_ok=False)
    (root / "run.json").write_text(json.dumps(dict(seeds=args.seeds, factual_windows=args.windows,
        jobs=args.jobs, start="random", protocol="online_improvements"), indent=2) + "\n")
    with ThreadPoolExecutor(max_workers=min(args.jobs, len(args.seeds))) as pool:
        receipts = list(pool.map(lambda seed: train_seed(seed, root, args.windows), args.seeds))
    (root / "outcomes.json").write_text(json.dumps(receipts, indent=2) + "\n")
    report = [sys.executable, "-m", "scripts.report_long_training", "--stage-root", str(root / "training"),
              "--target", str(args.windows), "--output", str(root / "report"), "--seeds", *map(str, args.seeds)]
    subprocess.run(report, cwd=PROJECT, check=True)
    if args.windows == 5040 and all(row["status"] != "error" for row in receipts):
        subprocess.run([sys.executable, "-m", "research.DST_5040.watch_formal_evaluations",
                        "--run", str(root), "--parallel", str(min(args.jobs, 5))], cwd=PROJECT, check=True)
    if any(row["status"] != "complete" for row in receipts):
        raise SystemExit("A seed stopped or failed. See outcomes.json and the original per-seed logs.")


if __name__ == "__main__":
    main()
