"""Run preregistered frozen comparisons and audit the two-seed short training study."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import os
from pathlib import Path
import subprocess
import sys

from research.D_LEARNED.evaluate import HOLDOUTS, PRIMARY_GS
from research.D_LEARNED.report import SEEDS, SUPPORTED_ENDPOINTS, available_legacy, report, valid_seeds
from scripts.prepare_joint_inputs import PROJECT, prepare


def experiments(study, legacy, historical, endpoint, seeds=SEEDS):
    legacy_points = available_legacy(legacy,seeds,endpoint)
    for seed in seeds:
        direct = study / "snapshots" / str(seed)
        for gs in sorted({0, 96, PRIMARY_GS, endpoint}):
            origin = direct / f"{gs}.pt"
            yield seed, f"joint{gs}", origin, None, "joint"
            if gs >= PRIMARY_GS:
                yield seed, f"fixed{gs}", origin, None, "2h"
                yield seed, f"initialD_final{gs}", origin, direct/"0.pt", "2h"
                if historical is not None:
                    donor = historical / str(seed) / "192.pt"
                    yield seed, f"historical192_final{gs}", origin, donor, "2h"
        for gs in legacy_points[seed]:
            donor = legacy / "snapshots" / str(seed) / f"{gs}.pt"
            yield seed, f"matchedLegacyD{gs}", direct/f"{gs}.pt", donor, "2h"
            yield seed, f"legacy_joint{gs}", donor, None, "joint"


def evaluate_task(task):
    seed, name, checkpoint, donor, timing, demand, index, dest = task
    command = [sys.executable, "-m", "research.D_LEARNED.evaluate", "--checkpoint", str(checkpoint),
               "--seed", str(demand), "--index", str(index), "--timing", timing, "--output", str(dest)]
    if donor is not None:
        command.extend(["--d-checkpoint", str(donor)])
    dest.parent.mkdir(parents=True, exist_ok=True)
    environment = dict(os.environ, OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1")
    with dest.with_suffix(".log").open("x",encoding="utf-8") as log:
        outcome = subprocess.run(command, cwd=PROJECT, env=environment, stdout=log, stderr=subprocess.STDOUT)
    if outcome.returncode:
        raise RuntimeError(f"Evaluation failed for {dest}; inspect its log")
    print(f"{seed} {demand} {name}",flush=True)


def run(args):
    if args.jobs < 1:
        raise ValueError("Workers must be positive")
    study = args.study.resolve()
    legacy = args.legacy.resolve() if args.legacy else None
    historical = args.historical.resolve() if args.historical else None
    root = args.output.resolve()
    seeds = valid_seeds(args.seeds)
    tasks = []
    for seed,name,ckpt,donor,timing in experiments(study,legacy,historical,args.endpoint,seeds):
        for path in [ckpt] if donor is None else [ckpt,donor]:
            path.resolve(strict=True)
        for demand,index in HOLDOUTS:
            path = root / "holdout" / str(seed) / f"{demand}.test.{index}" / name
            tasks.append((seed,name,ckpt,donor,timing,demand,index,path))
    prepare()
    root.mkdir(parents=True, exist_ok=False)
    with ThreadPoolExecutor(max_workers=args.jobs) as pool:
        list(pool.map(evaluate_task,tasks))
    report(study,root/"holdout",root/"report",args.endpoint,legacy,historical is not None,seeds)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study", type=Path, required=True, help="Completed direct-D training root")
    parser.add_argument("--legacy", type=Path, help="Budget-matched old-D/outcome-S training root")
    parser.add_argument("--historical", type=Path, help="Optional previous experiment's location snapshot directory")
    parser.add_argument("--output", type=Path, required=True, help="New evaluation directory")
    parser.add_argument("--jobs", type=int, default=2)
    parser.add_argument("--endpoint", type=int, default=PRIMARY_GS, choices=SUPPORTED_ENDPOINTS)
    parser.add_argument("--seeds", type=int, nargs="+", default=SEEDS)
    run(parser.parse_args())
