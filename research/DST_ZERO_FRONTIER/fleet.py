"""Run independent from-zero seeds or resume all seeds at a complete joint-cycle boundary."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import math
import os
from pathlib import Path
import subprocess
import sys

from scripts.prepare_joint_inputs import PROJECT, prepare
from .train import MATRIX_ARMS, PRIOR_FREE_ARM, SCHEDULERS, valid_budget


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True, help="New output directory for this arm")
    parser.add_argument("--scheduler", choices=SCHEDULERS, default=None)
    parser.add_argument("--arm", choices=("native", "location", *MATRIX_ARMS), default="location")
    parser.add_argument("--return-probe-amplitude",type=float,help="Positive return-only physical perturbation (default 0.60)")
    parser.add_argument("--return-only-credit",action="store_true",help="Fit random raw-feature deployment directions using paired system returns")
    parser.add_argument("--center-initial-scores",action="store_true",help="Remove random stage and node offsets once at initialization")
    parser.add_argument("--initial-active-probability",type=float,help="Optional prior-free initial positive-score probability")
    parser.add_argument("--snapshots",type=int,nargs="+",help="Freeze policies at the requested factual GS endpoints")
    parser.add_argument("--windows", type=int, default=5040)
    parser.add_argument("--seeds", type=int, nargs="+", default=list(range(20261113,20261118)))
    parser.add_argument("--jobs", type=int, default=2)
    parser.add_argument("--continue-root", type=Path, help="Root of the earlier run for the same arm")
    args = parser.parse_args()
    if args.return_probe_amplitude is not None and (not math.isfinite(args.return_probe_amplitude)
            or args.return_probe_amplitude <= 0 or args.arm != PRIOR_FREE_ARM
            or not (args.return_only_credit or args.continue_root)):
        parser.error("An explicitly selected positive probe amplitude requires return-only credit")
    if args.return_only_credit and args.arm != PRIOR_FREE_ARM:
        parser.error("Return-only deployment credit requires the prior-free actor")
    if args.center_initial_scores and args.arm != PRIOR_FREE_ARM:
        parser.error("Score centering requires a prior-free deployment actor")
    if args.initial_active_probability is not None and (args.arm != PRIOR_FREE_ARM or not 0<args.initial_active_probability<1):
        parser.error('Initial active probability requires the prior-free arm and a value strictly in (0,1)')
    if args.jobs <= 0 or len(set(args.seeds)) != len(args.seeds):
        parser.error("Use at least one worker and distinct seeds")
    if not valid_budget(args.arm, args.windows, args.scheduler):
        parser.error("Use 368 GS plus complete blocks of 16, 64/176 GS for matrix actors, or 176 GS for location/outcome-ranker")
    prepare()
    root = args.root.resolve()
    root.mkdir(parents=True, exist_ok=False)
    env = dict(os.environ, OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1", OMP_NUM_THREADS="1")
    def one(seed):
        logfile = root / f"seed_{seed}.log"
        options = [sys.executable, "-u", "-m", "research.DST_ZERO_FRONTIER.train",
                   "--arm", args.arm, "--seed", str(seed), "--windows", str(args.windows), "--root", str(root)]
        if args.return_probe_amplitude is not None:
            options.extend(("--return-probe-amplitude", str(args.return_probe_amplitude)))
        if args.return_only_credit:
            options.append("--return-only-credit")
        if args.center_initial_scores:
            options.append("--center-initial-scores")
        if args.initial_active_probability is not None:
            options.extend(("--initial-active-probability", str(args.initial_active_probability)))
        if args.snapshots is not None:
            options.extend(("--snapshots", *map(str,args.snapshots)))
        if args.scheduler:
            options.extend(("--scheduler", args.scheduler))
        if args.continue_root:
            parent = args.continue_root.resolve() / "training" / "workers" / "paired" / str(seed) / "last.pt"
            options.extend(("--continue-from", str(parent.resolve(strict=True))))
        print(f"{seed} started; training output at {logfile}", flush=True)
        with logfile.open("x", encoding="utf-8") as stream:
            result = subprocess.run(options,cwd=PROJECT,env=env,stdout=stream,stderr=subprocess.STDOUT)
        if result.returncode:
            raise RuntimeError(f"Seed {seed} failed; see {logfile}")
        receipt = json.loads((root/"training"/"workers"/"paired"/str(seed)/"finished.json").read_bytes())
        if receipt["stopped"] or receipt["checkpoint_gs"] != args.windows:
            raise RuntimeError(f"Seed {seed} stopped at {receipt['checkpoint_gs']} GS")
        print(f"{seed} completed {args.windows} GS", flush=True)
        return dict(receipt, seed=seed)
    with ThreadPoolExecutor(max_workers=min(args.jobs,len(args.seeds))) as pool:
        records = list(pool.map(one,args.seeds))
    (root/"outcomes.json").write_text(json.dumps(records,indent=2)+"\n",encoding="utf-8")


if __name__ == "__main__":
    main()
