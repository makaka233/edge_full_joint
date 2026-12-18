"""One approved REBUILD39 training line and its paired two-week evaluation."""
import argparse
from datetime import datetime
import os
from pathlib import Path
import subprocess
import time
from types import SimpleNamespace

import numpy as np
import torch

from training.environment import load_library, read_catalog
from training.prefix_run import run_prefix, validate_seeds
from training.rollout import SYNC_ROOT as ROOT, atomic, digest
from training.paired import checkpoint, read, require, verify_training
from verify_rebuild35 import DLL_SHA, R0, R0_SHA, evaluate

CFG = Path("configs/rebuild39.json")
TRAIN = ROOT/"train-r1"
VERSIONS = [0, 84, 126, 168]


def status(stage, **extra):
    data = dict(stage=stage, pid=os.getpid(), local_time=datetime.now().isoformat(), **extra)
    atomic(ROOT/"status.json", data)
    print(data, flush=True)


def execute(name, cfg, dll, cat, *, weights=None, fixed=None, boundary=float("inf")):
    train = name == TRAIN.name
    args = SimpleNamespace(name=name, root=ROOT, groups=cfg["train_groups"] if train else 1,
                           weights=weights, command="train" if train else "evaluate",
                           until_boundary=boundary, until_update=float("inf"),
                           resume=(ROOT/name/"checkpoint.pt").exists(), verify=False)
    run_prefix(args, cfg, dll, cat, fixed=fixed)


def pilot(cfg, dll, cat, plan):
    status("pilot")
    start = time.monotonic()
    execute(TRAIN.name, cfg, dll, cat, boundary=4)
    first = checkpoint(TRAIN, 4)
    require(len(first["lanes"]) == 8, "missing lane")
    first_s = time.monotonic()-start
    status("restoring-first-update")
    execute(TRAIN.name, cfg, dll, cat, boundary=8)
    elapsed = time.monotonic()-start
    second = checkpoint(TRAIN, 8)
    one, two = [read(TRAIN/f"update-{i:03}.json") for i in (1, 2)]
    require(one["upstream_grad"] == 0 and two["upstream_grad"] > 0, "hidden gradient check")
    for i, row in enumerate([one, two]):
        require(row["n"] == 32 and row["history_size"] == i and not row["terminal"]
                and row["replay_error"] <= 2e-5 and row["stage_grad"] > 0
                and row["continue_grad"] > 0 and row["actor_change"] > 0
                and row["critic_change"] > 0, "pilot update check")
    for lane in second["lanes"]:
        require([s["policy_version"] for s in lane.history] == [0]*4+[1]*4,
                "repeated or skipped version")
    # Cross-check the raw clock and count increments without calling the learner.
    area = np.array([l.report.area for l in first["lanes"]])
    count = np.array([l.report.arrived for l in first["lanes"]])
    np.testing.assert_allclose(one["reference_s"], (area.sum()-area)/(count.sum()-count))
    np.testing.assert_allclose(two["reference_s"], area.sum()/count.sum())
    atomic(ROOT/"pilot.json", dict(seconds=elapsed, first_s=first_s,
                                   updates=[one, two], source_commit=plan["source_commit"]))
    status("pilot-verified", seconds=elapsed)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=["pilot", "launch", "resume"])
    args = parser.parse_args()
    torch.set_num_threads(1)
    cfg = read(CFG)
    require(digest(ROOT/"engine.dll") == DLL_SHA and digest(R0) == R0_SHA, "artifact mismatch")
    require(cfg["train_groups"] == 4 and cfg["eval_groups"] == 1 and cfg["prefix_a2c"],
            "protocol mismatch")
    dll = load_library(ROOT/"engine.dll")
    cat = read_catalog(dll)
    lock = ROOT/"run.json"
    if args.phase == "pilot":
        require(not lock.exists(), "pilot already registered")
        sha = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
        plan = dict(source_commit=sha, config=cfg, engine=DLL_SHA, r0=R0_SHA,
                    versions=VERSIONS, groups=4, checked_streams=validate_seeds(cfg, 4),
                    started=datetime.now().isoformat(), periods=12096, tails=72)
        atomic(lock, plan)
        pilot(cfg, dll, cat, plan)
        return
    plan = read(lock)
    require(plan["config"] == cfg and plan["versions"] == VERSIONS
            and read(ROOT/"pilot.json")["source_commit"] == plan["source_commit"],
            "unverified launch")
    if args.phase == "launch":
        checkpoint(TRAIN, 8)
        with (ROOT/"launch.txt").open("x", encoding="utf-8") as out:
            out.write(f"{os.getpid()} {datetime.now().isoformat()}\n")
    status("training")
    execute(TRAIN.name, cfg, dll, cat)
    verify_training(TRAIN, 4)
    evaluate(cfg, dll, cat, plan, root=ROOT, execute=execute, report=status)
    status("complete")


if __name__ == "__main__":
    try:
        main()
    except Exception as error:
        status("failed", reason=str(error))
        raise
