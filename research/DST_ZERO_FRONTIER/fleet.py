"""Run independent from-zero seeds or resume all seeds at a complete joint-cycle boundary."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import subprocess
import sys

from scripts.prepare_joint_inputs import PROJECT, prepare
from .train import DIRECT_ARM, default_scheduler, valid_budget


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True, help="New output directory for this arm")
    parser.add_argument("--scheduler", choices=("native", "causal-ddqn", "outcome-ranker"), default=None)
    parser.add_argument("--arm", choices=("native", "location", DIRECT_ARM), default="location")
    parser.add_argument("--windows", type=int, default=5040)
    parser.add_argument("--seeds", type=int, nargs="+", default=list(range(20261113,20261118)))
    parser.add_argument("--jobs", type=int, default=2)
    parser.add_argument("--continue-root", type=Path, help="Root of the earlier run for the same arm")
    args = parser.parse_args()
    if args.jobs <= 0 or len(set(args.seeds)) != len(args.seeds):
        parser.error("Use at least one worker and distinct seeds")
    if not valid_budget(args.arm, args.windows, args.scheduler):
        parser.error("Use 368 GS plus complete blocks of 16, or 176 GS for direct-matrix or the location/outcome-ranker comparison")
    args.scheduler = args.scheduler or default_scheduler(args.arm)
    prepare()
    root = args.root.resolve()
    root.mkdir(parents=True, exist_ok=False)
    env = dict(os.environ, OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1", OMP_NUM_THREADS="1")
    def one(seed):
        logfile = root / f"seed_{seed}.log"
        options = [sys.executable, "-u", "-m", "research.DST_ZERO_FRONTIER.train",
                   "--arm", args.arm, "--scheduler", args.scheduler, "--seed", str(seed), "--windows", str(args.windows), "--root", str(root)]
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
        return dict(seed=seed, **receipt)
    with ThreadPoolExecutor(max_workers=min(args.jobs,len(args.seeds))) as pool:
        records = list(pool.map(one,args.seeds))
    (root/"outcomes.json").write_text(json.dumps(records,indent=2)+"\n",encoding="utf-8")


if __name__ == "__main__":
    main()
