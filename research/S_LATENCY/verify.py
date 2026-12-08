"""Run a fresh short, paired scheduling study against existing joint snapshots."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import subprocess
import sys

from scripts.prepare_joint_inputs import PROJECT, prepare


def execute(seed, args, root):
    checkpoint = (args.snapshots / str(seed) / f"{args.gs}.pt").resolve(strict=True)
    folder = root / str(seed)
    folder.mkdir()
    env = dict(os.environ, OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1")

    def run(module, *cmd):
        subprocess.run([sys.executable, "-m", "research.S_LATENCY."+module, *map(str, cmd)],
                       env=env, cwd=PROJECT, check=True)

    run("short_train", "--checkpoint", checkpoint, "--expected-seed", seed, "--expected-gs", args.gs,
        "--output", folder / "fit")
    common = ("--seed", seed, "--periods", args.periods)
    source = ("--checkpoint", checkpoint)
    model = ("--s-checkpoint", folder / "fit" / "scheduler.pt")
    fitted = ("--weights", *args.fitted_weights)
    base = folder / "original"
    run("replay", *common, *source, "--policy", "native", "--output", base)
    modes = (
        ("p3_fixed", "p3", ("--reference", base)),
        ("physical_fixed", "candidate", ("--reference", base)),
        ("initial_fixed", "neural-initial", ("--reference", base)),
        ("fitted_fixed", "candidate", ("--reference", base, *fitted)),
        ("neural_fixed", "neural", ("--reference", base, *model)),
        ("p3_closed", "p3", source),
        ("fitted_closed", "candidate", (*source, *fitted)),
        ("neural_closed", "neural", (*source, *model)),
    )
    for label, policy, options in modes:
        run("replay", *common, "--policy", policy, *options, "--output", folder / label)
    from research.S_LATENCY.experiment import paired
    paired([base, *(folder / label for label, _, _ in modes if label.endswith("_fixed"))])
    reference_flow = json.loads((base / "flows.json").read_bytes())
    for label, _, _ in modes:
        if json.loads((folder / label / "flows.json").read_bytes()) != reference_flow:
            raise ValueError(f"{seed} {label} has different requests")
    return {k: json.loads((folder / k / "metrics.json").read_bytes()) for k in (
        "original", *(row[0] for row in modes))}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--snapshots", required=True, type=Path, help="Contains <seed>/<GS>.pt")
    p.add_argument("--output", required=True, type=Path, help="New result directory")
    p.add_argument("--fit-policy", type=Path, help="Earlier policy.json from the independent training fit")
    p.add_argument("--gs", type=int, default=4400)
    p.add_argument("--seeds", type=int, nargs="+", default=(20261113,20261117))
    p.add_argument("--jobs", type=int, default=2)
    p.add_argument("--periods", type=int, default=168)
    args = p.parse_args()
    if not 1 <= args.periods <= 168 or args.jobs <= 0 or len(set(args.seeds)) != len(args.seeds):
        p.error("Use a 1..168-period horizon, positive number of workers and distinct seeds")
    for seed in args.seeds:
        (args.snapshots / str(seed) / f"{args.gs}.pt").resolve(strict=True)
    prepare()
    root = args.output.resolve()
    root.mkdir(parents=True, exist_ok=False)
    policy = args.fit_policy
    if policy is None:
        policy = root / "system_fit" / "policy.json"
        subprocess.run([sys.executable, "-m", "research.S_LATENCY.experiment", "fit",
                        "--output", str(policy.parent), "--workers", str(min(args.jobs, 3))],
                       cwd=PROJECT, check=True)
    fitted = json.loads(policy.read_bytes())
    args.fitted_weights = [fitted["weights"][k] for k in ("chain","externality","inbound")]
    (root/"fitted_policy.json").write_text(json.dumps(fitted, indent=2)+"\n",encoding="utf-8")
    with ThreadPoolExecutor(max_workers=min(len(args.seeds), args.jobs)) as pool:
        futures = {seed: pool.submit(execute, seed, args, root) for seed in args.seeds}
        results = {str(seed): future.result() for seed, future in futures.items()}
    (root/"comparison.json").write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    for seed, arms in results.items():
        for policy, m in arms.items():
            print(f"{seed} {policy:14s} E2E {1000*m['task_penalized']:.3f} ms  "
                  f"P99 {1000*m['p99']:.3f} ms  reward {m['reward']:.5f}")


if __name__ == "__main__":
    main()
