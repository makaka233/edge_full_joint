"""REBUILD48. Check without stepping, then explicitly pilot and continue one run."""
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

from agents.deployment.matching import MatchingActor, StateCritic
from .branch_report import control_row
from .deployment import peak_memory_mib
from .environment import load_library, read_catalog, read_routes
from .paired import checkpoint, compare, read, require, verify_training
from .prefix_run import run_prefix, validate_seeds
from .remote import exclusive
from .remote_report import summarize_group
from .rollout import atomic, digest, manifest

ROOT = Path("runs/results/REBUILD48")
CFG = Path("configs/rebuild48.json")
ENGINE_SHA = "8440ed94b512232f7d07cec16b61420d69bc917cd3a14bf9cbf15ac768bf20b1"
VERSIONS = (0, 84, 168)
TRAIN = "train-r1"


def check():
    cfg = read(CFG)
    info = manifest(cfg, None, ROOT/TRAIN)
    require(info["dll_sha256"] == ENGINE_SHA, "unexpected REBUILD47 engine")
    require(cfg.get("matching48") and not cfg.get("branch47") and cfg["joint"]
            and cfg["lanes"] == 8 and cfg["train_groups"] == 4 and cfg["eval_groups"] == 1
            and cfg["steps_per_env"] == cfg["block_size"] == 4 and cfg["window_periods"] == 168
            and cfg["trace_decay"] == .75 and cfg["reference_segments"] == 3
            and cfg["gamma"] == 1 and cfg["cost_scale"] == 147873600, "protocol mismatch")
    dll = load_library(ROOT/"engine.dll")
    require(dll.rebuild47_capacity_version() == 47, "capacity mismatch")
    cat, routes = read_catalog(dll), read_routes(dll)
    actor, critic = MatchingActor(cat, routes), StateCritic(cat, routes)
    require(set(actor.parameters()).isdisjoint(critic.parameters()), "shared critic weights")
    info.update(checked_streams=validate_seeds(cfg, 4), versions=list(VERSIONS),
                periods=9408, tails=56, config_sha256=digest(CFG),
                actor_parameters=sum(p.numel() for p in actor.parameters()),
                critic_parameters=sum(p.numel() for p in critic.parameters()))
    return info, dll, cat


def status(stage, **fields):
    atomic(ROOT/"status.json", dict(stage=stage, pid=os.getpid(),
                                    local_time=datetime.now().isoformat(),
                                    peak_mib=peak_memory_mib(), **fields))


def execute(name, cfg, dll, cat, *, weights=None, boundary=float("inf")):
    train = name == TRAIN
    args = SimpleNamespace(name=name, root=ROOT, groups=4 if train else 1,
                           command="train" if train else "evaluate", weights=weights,
                           until_boundary=boundary, until_update=float("inf"),
                           resume=(ROOT/name/"checkpoint.pt").exists(), verify=False)
    start = perf_counter()

    def commit(tick, group, updates):
        status(name, tick=tick, group=group, updates=updates, invocation_s=perf_counter()-start)

    run_prefix(args, cfg, dll, cat, on_commit=commit)


def pilot(plan, dll, cat):
    folder = ROOT/TRAIN
    start = perf_counter()
    resumed = (folder/"checkpoint.pt").exists()
    # A restart can already be past tick four. run_prefix never rewinds a checkpoint.
    for tick in (4, 8):
        execute(TRAIN, plan["config"], dll, cat, boundary=tick)
    saved = checkpoint(folder, 8, reference_segments=3)
    first, second = [read(folder/f"update-{i:03}.json") for i in (1, 2)]
    for i, u in enumerate((first, second)):
        require(u["history_size"] == i and not u["terminal"] and u["n"] == 32
                and u["replay_error"] <= 2e-5 and u["actor_change"] > 0
                and u["critic_change"] > 0 and u["trace_e"] > 0, "pilot update failed")
    require(first["graph_grad"] == first["history_grad"] == 0 and second["graph_grad"] > 0
            and second["history_grad"] > 0, "graph or history gradient failed")
    lanes = saved["lanes"]
    for lane in lanes:
        require([s["policy_version"] for s in lane.history] == [0]*4+[1]*4, "pilot versions")
    d = np.array([sum(s["cost"] for s in l.history[:4])*147873600 for l in lanes])
    n = np.array([sum(s["arrivals"] for s in l.history[:4]) for l in lanes])
    np.testing.assert_allclose(first["reference_s"], (d.sum()-d)/(n.sum()-n))
    np.testing.assert_allclose(second["reference_s"], d.sum()/n.sum())
    np.testing.assert_allclose(saved["traces"].norm(dim=(0, 2)).numpy(),
                               [second["trace_e"], second["trace_f"]])
    elapsed = perf_counter()-start
    atomic(ROOT/"pilot.json", dict(invocation_s=elapsed, resumed=resumed, updates=[first, second],
                                   source_commit=plan["source_commit"]))
    status("pilot-verified", tick=8, updates=2, invocation_s=elapsed)


def compare_versions(rows):
    expected = None
    for row in rows.values():
        signature = [(l["seed"], l["policy_seed"], l["external_sha256"]) for l in row["trajectories"]]
        require(len(set(signature)) == len(signature) == 8, "missing or duplicate lanes")
        if expected is None:
            expected = signature
        require(signature == expected, "unpaired exogenous streams")
    pairs = [("84", "0"), ("168", "84"), ("168", "0")]
    if "REBUILD47" in rows:
        pairs.append(("168", "REBUILD47"))
    return dict(mean_ms={k: v["mean_ms"] for k, v in rows.items()},
                comparisons={f"{a}_vs_{b}": compare(rows, a, b) for a, b in pairs})


def evaluate(cfg, dll, cat):
    rows = {}
    for v in VERSIONS:
        name = f"eval-{v:03}"
        execute(name, cfg, dll, cat, weights=ROOT/TRAIN/f"policy-{v:03}.pt")
        row = control_row(ROOT/name, cat, False)
        row["performance_reward_s"] = read(ROOT/name/"group-001.json")["performance_reward_s"]
        np.testing.assert_allclose(row["performance_reward_s"], -row["mean_ms"]/1000)
        rows[str(v)] = row
        atomic(ROOT/f"frozen-{v}.json", row)
    old = ROOT.parent/"REBUILD47"/"frozen-168.json"
    if old.exists():
        rows["REBUILD47"] = read(old)
    atomic(ROOT/"acceptance.json", compare_versions(rows))


def bundle():
    tmp = ROOT/"report.tmp"
    with ZipFile(tmp, "w", ZIP_DEFLATED) as archive:
        for pattern in ("run.json", "pilot.json", "acceptance.json", "status.json",
                        "frozen-*.json", f"{TRAIN}/update-*.json"):
            for path in sorted(ROOT.glob(pattern)):
                archive.write(path, path.relative_to(ROOT))
        for path in sorted((ROOT/TRAIN).glob("group-*.json")):
            row = summarize_group(path)
            row["performance_reward_s"] = -row["mean_ms"]/1000
            archive.writestr(path.name, json.dumps(row, allow_nan=False))
    tmp.replace(ROOT/"REBUILD48-analysis.zip")


def run(phase):
    plan, dll, cat = check()
    registration = ROOT/"run.json"
    pilot_file = ROOT/"pilot.json"
    launch_file = ROOT/"launch.json"
    if registration.exists():
        original = read(registration)
        subprocess.run(["git", "diff", "--quiet", original["source_commit"], "--",
                        "training", "agents/deployment", "simulation/native", "configs"], check=True)
        plan["source_commit"] = original["source_commit"]
        require(plan == original, "run configuration or runtime changed")
    else:
        require(phase == "pilot" and not (ROOT/TRAIN).exists(), "fresh pilot required")
        atomic(registration, plan)
    if phase == "pilot":
        require(not pilot_file.exists() and not launch_file.exists(), "pilot already complete")
        pilot(plan, dll, cat)
        return
    require(read(pilot_file)["source_commit"] == plan["source_commit"], "pilot not verified")
    if phase == "launch":
        require(not launch_file.exists(), "use resume after launch")
        checkpoint(ROOT/TRAIN, 8, reference_segments=3)
        atomic(launch_file, dict(started=datetime.now().isoformat()))
    require(launch_file.exists(), "launch required before resume")
    execute(TRAIN, plan["config"], dll, cat)
    verify_training(ROOT/TRAIN, 4, matching=True)
    evaluate(plan["config"], dll, cat)
    status("complete", updates=168)
    bundle()


def main(argv):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=["check", "status", "pilot", "launch", "resume"])
    phase = parser.parse_args(argv).phase
    torch.set_num_threads(1)
    if phase in ("check", "status"):
        path = ROOT/"status.json"
        info = check()[0] if phase == "check" else (read(path) if path.exists() else {"stage": "idle"})
        print(json.dumps(info, indent=2))
        return
    with exclusive(ROOT/"worker.lock"):
        try:
            run(phase)
        except Exception as exc:
            status("failed", reason=str(exc))
            raise
