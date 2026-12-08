"""Collect true action contrasts, fit S from scratch, and optionally verify on joint snapshots."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

from scripts.prepare_joint_inputs import PROJECT, prepare


def run(module, *options):
    environment = dict(os.environ, OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1")
    command = [sys.executable, "-u", "-m", f"research.S_LEARNED.{module}", *map(str, options)]
    subprocess.run(command, env=environment, cwd=PROJECT, check=True)


def write(path, value):
    with path.open("x",encoding="utf-8") as output:
        json.dump(value,output,ensure_ascii=False,allow_nan=False,indent=2)


def prepare_continuation(root, mode, smoke):
    if mode == "p3":
        return (), {"mode": "p3"}
    seed = 20261113
    windows = 8 if smoke else 32
    folder = root / "continuation"
    run("short_joint", "--seed", seed, "--windows", windows, "--output", folder)
    weights = (folder / "ranker.pt").resolve(strict=True)
    result = json.loads((folder / "result.json").read_bytes())
    if (result["seed"] != seed or result["windows"] != windows or not result["restored"]
            or result["counts"]["S"] <= 0 or result["groups_in_memory"] <= 0):
        raise ValueError("Online warm-up did not produce the requested learned continuation")
    with weights.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    evidence = dict(mode="learned", model_seed=seed, model_sha256=digest, windows=windows,
                    model_path=str(weights.relative_to(root)), result_path="continuation/result.json")
    return ("--continuation", weights, "--model-seed", seed), evidence


def check_continuation(path, expected):
    receipt = json.loads(path.with_name("receipt.json").read_bytes())
    actual = receipt.get("continuation", {"mode": "p3"})
    keys = ("mode", "model_seed", "model_sha256") if expected["mode"] == "learned" else ("mode",)
    if any(actual.get(key) != expected[key] for key in keys):
        raise ValueError(f"Shard used a different continuation policy: {path}")


def seed_study(seed, root, args, fit_files, validation_files):
    folder = root / str(seed)
    folder.mkdir()
    weights = folder / "training" / "ranker.pt"
    fit = ("--train", *fit_files, "--validation", *validation_files,
           "--seed", seed, "--steps", args.steps)
    run("fit", *fit, "--output", weights.parent)
    fit_info = json.loads((weights.parent / "fit.json").read_bytes())
    permutation = folder / "permuted_fit" / "ranker.pt"
    if seed == args.seeds[0]:
        run("fit", *fit, "--shuffle-outcomes", "--endpoint-step", fit_info["chosen_step"],
            "--output", permutation.parent)
    if args.snapshots is None:
        return []

    snapshot = (args.snapshots / str(seed) / f"{args.gs}.pt").resolve(strict=True)
    source = ("--checkpoint", snapshot)
    base = folder / "Original"
    reference = ("--reference", base)
    def evaluate(name, policy, context, model=None, periods=None):
        common = ("--seed", seed, "--periods", args.periods if periods is None else periods)
        options = ("--model",model) if model else ()
        run("evaluate", *common, "--policy", policy, *context, *options, "--output", folder / name)

    evaluate("Original","native",source)
    original = json.loads((base / "registration.json").read_bytes())["identity"]
    if original["seed"] != seed or original["training_gs"] != args.gs:
        raise ValueError(f"Snapshot contents differ from requested seed/GS: {snapshot}")
    evaluate("P3","p3",reference)
    evaluate("Calibrated","candidate",reference)
    evaluate("Learned","learned",reference,weights)
    fixed = {name:str(folder/name) for name in ("Original","P3","Calibrated","Learned")}
    shorter = min(args.initial_periods,args.periods)
    if shorter < args.periods:
        evaluate("Original_short","native",source,periods=shorter)
        short_reference = ("--reference",folder/"Original_short")
        evaluate("P3_short","p3",short_reference,periods=shorter)
        evaluate("Learned_short","learned",short_reference,weights,periods=shorter)
        controls = {name:str(folder/(name+"_short")) for name in ("Original","P3","Learned")}
    else:
        short_reference = reference
        controls = dict(fixed)
    evaluate("Initial","learned",short_reference,periods=shorter)
    controls["Initial"] = str(folder/"Initial")
    if seed == args.seeds[0]:
        evaluate("Permuted","learned",short_reference,permutation,periods=shorter)
        controls["Permuted"] = str(folder/"Permuted")
    autonomous = {"Original": str(base)}
    for name, policy, model in (("P3","p3",None), ("Calibrated","candidate",None), ("Learned","learned",weights)):
        target = name + "_closed"
        evaluate(target, policy, source, model)
        autonomous[name] = str(folder / target)
    cases = [dict(case=f"{seed} fixed D/T", policies=fixed if shorter < args.periods else controls)]
    if shorter < args.periods:
        cases.append(dict(case=f"{seed} learning controls, {shorter} periods", policies=controls))
    cases.append(dict(case=f"{seed} autonomous D/T", policies=autonomous, autonomous=list(autonomous)))
    return cases


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, required=True, help="Fresh output folder")
    p.add_argument("--snapshots", type=Path, help="Optional folder containing <seed>/<gs>.pt and matching D head")
    p.add_argument("--gs", type=int, default=4400)
    p.add_argument("--seeds", type=int, nargs="+", default=(20261113,20261117))
    p.add_argument("--jobs", type=int, default=2)
    p.add_argument("--continuation", choices=("p3", "self"), default="p3",
                   help="Policy used after each probed action: P3 or a from-zero online S warm-up")
    p.add_argument("--periods", type=int, default=168)
    p.add_argument("--initial-periods", type=int, default=16, help="Paired learning control horizon (random nets can overload nodes)")
    p.add_argument("--smoke", action="store_true", help="One-window engineering check with reduced sample and fit counts")
    args = p.parse_args()
    if (args.jobs < 1 or not 1 <= args.periods <= 168 or not 1 <= args.initial_periods <= 168
            or len(set(args.seeds)) != len(args.seeds)):
        p.error("Use distinct seeds, a positive worker count and 1..168 periods")
    if args.snapshots:
        args.snapshots = args.snapshots.resolve(strict=True)
        for seed in args.seeds:
            (args.snapshots / str(seed) / f"{args.gs}.pt").resolve(strict=True)
    prepare()
    root = args.output.resolve()
    root.mkdir(parents=True,exist_ok=False)
    args.steps = 100 if args.smoke else 1600
    if args.smoke:
        args.periods = 1
    jobs = {"train":1 if args.smoke else 12, "validation":1 if args.smoke else 2}
    schedule = dict(slots=1 if args.smoke else 2, states=2 if args.smoke else 6,
                    alternatives=4 if args.smoke else 7)
    collect_options, provenance = prepare_continuation(root, args.continuation, args.smoke)
    write(root/"registration.json",dict(seeds=args.seeds, jobs=args.jobs, steps=args.steps, labels=jobs,
         **schedule, horizon=args.periods, initial_horizon=min(args.initial_periods,args.periods), snapshots=str(args.snapshots) if args.snapshots else None, gs=args.gs,
         continuation=args.continuation, continuation_provenance=provenance,
         first_seed_label_permutation="same selected checkpoint step as true labels", smoke=args.smoke))
    files = {}
    for split,count in jobs.items():
        run("collect","--output",root/"labels","--split",split,"--shards",count,
            "--workers",min(args.jobs,count),"--slots",schedule["slots"],"--states-per-segment",schedule["states"],
            "--alternatives",schedule["alternatives"],*collect_options)
        files[split] = [(root/"labels"/f"{split}-{i:03d}"/"labels.npz").resolve(strict=True) for i in range(count)]
        for path in files[split]:
            check_continuation(path, provenance)
    with ThreadPoolExecutor(max_workers=min(args.jobs,len(args.seeds))) as pool:
        tasks = [pool.submit(seed_study,s,root,args,files["train"],files["validation"]) for s in args.seeds]
        cases = [case for task in tasks for case in task.result()]
    if cases:
        manifest = root/"cases.json"
        write(manifest,cases)
        run("paired_report","--manifest",manifest,"--output",root/"report")
        print(root/"report"/"summary.csv",flush=True)
    else:
        print(f"Trained and validated S for {args.seeds}: {root}",flush=True)


if __name__ == "__main__":
    main()
