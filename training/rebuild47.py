"""Fixed-budget REBUILD47 pilot, continuation and six paired evaluations."""
import argparse
from datetime import datetime
import json
import os
from pathlib import Path
import subprocess
from time import perf_counter
from types import SimpleNamespace
from zipfile import ZipFile, ZIP_DEFLATED

import numpy as np
import torch

from .branch_report import compare_panel, control_row, direction
from .environment import load_library, read_catalog, read_routes
from .paired import checkpoint, fixed47, read, require, verify_training
from .prefix_run import run_prefix, validate_seeds
from .remote import exclusive, FIXTURES, R0_SHA
from .remote_report import summarize_group
from .rollout import atomic, digest

ROOT = Path("runs/results/REBUILD47")
CFG = Path("configs/rebuild47.json")
TRAIN = ROOT/"train-r1"
VERSIONS = (0, 84, 168)


def status(stage, **fields):
    atomic(ROOT/"status.json", dict(stage=stage, pid=os.getpid(),
                                    local_time=datetime.now().isoformat(), **fields))


def execute(name, cfg, dll, cat, *, weights=None, fixed=None, boundary=float("inf")):
    train = name == TRAIN.name
    args = SimpleNamespace(name=name, root=ROOT, groups=4 if train else 1,
                           command="train" if train else "evaluate", weights=weights,
                           until_boundary=boundary, until_update=float("inf"),
                           resume=(ROOT/name/"checkpoint.pt").exists(), verify=False)

    def commit(tick, group, updates):
        status(name, tick=tick, group=group, updates=updates)

    run_prefix(args, cfg, dll, cat, fixed=fixed, on_commit=commit)


def pilot(cfg, dll, cat, plan):
    start = perf_counter()
    execute(TRAIN.name, cfg, dll, cat, boundary=4)
    first = checkpoint(TRAIN, 4)
    elapsed = perf_counter()-start
    execute(TRAIN.name, cfg, dll, cat, boundary=8)
    second = checkpoint(TRAIN, 8)
    updates = [read(TRAIN/f"update-{i:03}.json") for i in (1,2)]
    for i, row in enumerate(updates):
        require(row["history_size"] == i and not row["terminal"] and row["n"] == 32
                and row["replay_error"] <= 2e-5 and row["actor_change"] > 0
                and row["predictor_change"] > 0 and row["prediction_rows"] > 0,
                "pilot update validation failed")
    require(updates[0]["graph_grad"] == 0 and updates[1]["graph_grad"] > 0
            and updates[0]["correction_term"] == 0, "initialization / graph gradient error")
    for lane in second["lanes"]:
        require([s["policy_version"] for s in lane.history] == [0]*4+[1]*4, "pilot version sequence")
    d = np.array([l.report.area for l in first["lanes"]])
    n = np.array([l.report.arrived for l in first["lanes"]])
    np.testing.assert_allclose(updates[0]["reference_s"], (d.sum()-d)/(n.sum()-n))
    np.testing.assert_allclose(updates[1]["reference_s"], d.sum()/n.sum())
    require(any(not torch.equal(v, second["predictor"][k])
                for k,v in first["predictor"].items()), "predictor not updated")
    duration = perf_counter()-start
    atomic(ROOT/"pilot.json", dict(seconds=duration, first_s=elapsed,
                                   updates=updates, source_commit=plan["source_commit"]))
    status("pilot-verified", seconds=duration, tick=8, updates=2)


def evaluate(cfg, dll, cat):
    panel = {}
    for v in VERSIONS:
        name = f"eval-{v:03}"
        execute(name, cfg, dll, cat, weights=TRAIN/f"policy-{v:03}.pt")
        panel[str(v)] = control_row(ROOT/name, cat, False)
        atomic(ROOT/f"frozen-{v}.json", panel[str(v)])

    base = np.fromfile(FIXTURES/"R0.bin", np.uint8).reshape(22,32)
    first = torch.load(ROOT/"eval-168/actions-00001.pt", map_location="cpu", weights_only=False)
    for label in ("R0", "expanded", "hold"):
        name = "fixed-"+label
        controls = {}

        def layout(seed, frame):
            if seed not in controls:
                controls[seed] = (first[seed]["decision"]["layout"] if label == "hold" else
                                  fixed47(base, cat, frame, extend=label == "expanded"))
            return controls[seed]

        execute(name, cfg, dll, cat, fixed=layout)
        panel[label] = control_row(ROOT/name, cat, True)
        atomic(ROOT/f"frozen-{label}.json", panel[label])
    held = torch.load(ROOT/"fixed-hold/actions-00001.pt", map_location="cpu", weights_only=False)
    for seed, step in first.items():
        np.testing.assert_array_equal(step["decision"]["layout"], held[seed]["decision"]["layout"])
        require(step["report"] == held[seed]["report"], "first-period control mismatch")
    result = compare_panel(panel)
    atomic(ROOT/"acceptance.json", result)
    status("direction-audit")
    seeds = [l["seed"] for l in panel["0"]["trajectories"]]
    for v, w in zip(VERSIONS, VERSIONS[1:]):
        atomic(ROOT/f"direction-{v}-{w}.json", direction(ROOT, cat, read_routes(dll), v, w, seeds))


def bundle():
    """Only compact JSON records. Original action paths and weights stay local."""
    files = [ROOT/f for f in ("run.json", "pilot.json", "acceptance.json", "status.json")]
    for pattern in ("frozen-*.json", "direction-*.json", "train-r1/update-*.json"):
        files.extend(sorted(ROOT.glob(pattern)))
    tmp = ROOT/"report.tmp"
    with ZipFile(tmp, "w", ZIP_DEFLATED) as archive:
        for path in files:
            if path.exists():
                archive.write(path, path.relative_to(ROOT))
        for i in range(1,5):
            path = TRAIN/f"group-{i:03}.json"
            if path.exists():
                archive.writestr(path.name, json.dumps(summarize_group(path), allow_nan=False))
    tmp.replace(ROOT/"REBUILD47-analysis.zip")


def run(phase):
    cfg = read(CFG)
    lock = ROOT/"run.json"
    training = ROOT/"engine.dll"
    dll = load_library(training)
    cat = read_catalog(dll)
    require(dll.rebuild47_capacity_version() == 47 and digest(FIXTURES/"R0.bin") == R0_SHA,
            "unverified build or control")
    require(cfg["branch47"] and cfg["train_groups"] == 4 and cfg["eval_groups"] == 1,
            "incorrect run scope")
    if phase == "pilot":
        require(not lock.exists(), "pilot already registered")
        sha = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
        plan = dict(source_commit=sha, config=cfg, engine=digest(training), r0=R0_SHA,
                    versions=VERSIONS, groups=4, checked_streams=validate_seeds(cfg, 4),
                    started=datetime.now().isoformat(), periods=13440, tails=80)
        atomic(lock, plan)
        pilot(cfg, dll, cat, plan)
        return
    plan = read(lock)
    require(plan["config"] == cfg and plan["engine"] == digest(training)
            and plan["versions"] == list(VERSIONS) and plan["r0"] == R0_SHA
            and read(ROOT/"pilot.json")["source_commit"] == plan["source_commit"],
            "unverified run or changed inputs")
    subprocess.run(["git","diff","--quiet",plan["source_commit"],"--","training",
                    "agents/deployment","simulation/native","configs"], check=True)
    if phase == "launch":
        checkpoint(TRAIN, 8)
        with (ROOT/"launch.txt").open("x", encoding="utf8") as out:
            out.write(f"{os.getpid()} {datetime.now().isoformat()}\n")
    execute(TRAIN.name, cfg, dll, cat)
    verify_training(TRAIN, 4, branch=True)
    evaluate(cfg, dll, cat)
    status("complete")
    bundle()


def main(argv):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=["pilot", "launch", "resume"])
    args = parser.parse_args(argv)
    torch.set_num_threads(1)
    with exclusive(ROOT/"worker.lock"):
        try:
            run(args.phase)
        except Exception as exc:
            status("failed", reason=str(exc))
            raise
