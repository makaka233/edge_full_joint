"""Evaluate frozen REBUILD182 checkpoints as they become available.

From the project root:
    python -B research/REBUILD182/evaluate.py --watch --sources G1 G2 L1 L2
The runner only calls the project's evaluate182 command. It never runs training.
"""
from argparse import ArgumentParser
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import time


PROJECT = Path(__file__).resolve().parents[2]
ROOT = PROJECT / "runs" / "results" / "REBUILD182"
DEV = (182811, 182812, 182813)
MAIN = (182921, 182922, 182923)
SOURCES = ("G1", "G2", "L1", "L2", "A1")
PANELS = {
    # checkpoints, seeds, periods, temperature override, readout
    "dev": ((0, 32, 128, 256, 512, 768, 1000, 1152, 1280), DEV, 12, .20, "none"),
    "mid": ((32, 512, 1000), MAIN, 168, .18, "none"),
    "main": ((1280,), MAIN, 168, None, "none"),
    "base": ((1280,), DEV, 12, .20, "base"),
    "history": ((1280,), DEV, 12, .20, "history"),
}


def plan(args):
    steps = sorted({k for p in args.panels for k in PANELS[p][0]})
    for step in steps:
        if args.steps is not None and step not in args.steps:
            continue
        for panel in args.panels:
            allowed, seeds, periods, temp, ablate = PANELS[panel]
            if step not in allowed:
                continue
            for source in args.sources:
                if ablate != "none" and source not in ("G1", "G2"):
                    continue
                yield dict(run=f"{panel}_{source}_{step:04d}", source=source, step=step,
                           seeds=list(seeds), periods=periods, temp=temp, ablate=ablate,
                           modes=[7], fixed=False)


def checkpoint(task):
    return ROOT / task["source"] / f"step_{task['step']:04d}.pt"


def command(task, workers):
    cmd = [sys.executable, "-B", "-m", "training.deployment", "evaluate182"]
    for key in ("run", "source", "step", "periods", "ablate", "temp"):
        if task[key] is not None:
            cmd.extend(["--"+key, str(task[key])])
    cmd.extend(["--workers", str(workers), "--modes", "7", "--seeds", *map(str, task["seeds"])])
    return cmd


def verify(task, paired):
    folder = ROOT / task["run"]
    data = json.loads((folder / "summary.json").read_text("utf8"))
    if not data["complete"] or any(data["config"][key] != v for key, v in task.items()):
        raise ValueError(f"unexpected evaluation settings in {folder}")
    if data["weight"] != hashlib.sha256(checkpoint(task).read_bytes()).hexdigest():
        raise ValueError(f"different checkpoint in {folder}")
    if sorted(row["seed"] for row in data["flows"]) != task["seeds"]:
        raise ValueError(f"incomplete panel in {folder}")
    for row in data["flows"]:
        if (row["mode"] != 7 or row["periods"] != task["periods"] or row["n"] != row["completed"]
                or row["replay"] > 1.e-7 or row["decisions"] != task["periods"]
                or row["sha256"] != hashlib.sha256((folder/row["path"]).read_bytes()).hexdigest()):
            raise ValueError(f"invalid flow {row['seed']} in {folder}")
        key = row["seed"], row["mode"], row["periods"]
        signature = row["n"], row["inputs"]
        if paired.setdefault(key, signature) != signature:
            raise ValueError(f"unpaired external input {key} in {folder}")


def main():
    p = ArgumentParser(description=__doc__)
    p.add_argument("--sources", nargs="+", choices=SOURCES, default=SOURCES[:4])
    p.add_argument("--panels", nargs="+", choices=tuple(PANELS), default=tuple(PANELS))
    p.add_argument("--steps", nargs="+", type=int)
    p.add_argument("--watch", action="store_true", help="wait until every selected checkpoint is available")
    p.add_argument("--poll", type=int, default=30, help="seconds between idle checks")
    p.add_argument("--workers", type=int, default=3, help="concurrent external flows in one panel")
    args = p.parse_args()
    if Path.cwd().resolve() != PROJECT:
        p.error("run from the project root")
    if (min(args.poll, args.workers) <= 0 or len(set(args.sources)) != len(args.sources)
            or len(set(args.panels)) != len(args.panels)):
        p.error("invalid or duplicate settings")
    tasks = list(plan(args))
    if not tasks or (args.steps and set(args.steps) != {t["step"] for t in tasks}):
        p.error("no registered evaluation for selected filters")
    paired = {}
    while tasks:
        waiting = []
        for task in tasks:
            folder = ROOT / task["run"]
            if (folder / "summary.json").is_file():
                verify(task, paired)
                continue
            if folder.exists():
                raise FileExistsError(f"unfinished or active evaluation preserved at {folder}")
            if not checkpoint(task).is_file():
                if args.watch and (ROOT / task["source"] / "complete.json").is_file():
                    raise FileNotFoundError(checkpoint(task))
                waiting.append(task)
                continue
            print("evaluating", task["run"], flush=True)
            subprocess.run(command(task, args.workers), cwd=PROJECT, check=True)
            verify(task, paired)
        if not waiting:
            print("completed all selected panels", flush=True)
            return
        print("pending", len(waiting), "first", waiting[0]["run"], flush=True)
        if not args.watch:
            return
        if len(waiting) == len(tasks):
            time.sleep(args.poll)
        tasks = waiting


if __name__ == "__main__":
    main()
