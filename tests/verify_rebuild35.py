"""One pilot, one fixed continuation, four frozen versions and the paired R0."""
import argparse
from datetime import datetime, timedelta
import json
import os
from pathlib import Path
import subprocess
import time
from types import SimpleNamespace

import numpy as np
import torch

from training.environment import load_library, read_catalog
from training.prefix_run import run_prefix, validate_seeds
from training.rollout import PREFIX_ROOT as ROOT, atomic, digest
from verify_rebuild30 import map_layout

CONFIG = Path("configs/rebuild35.json")
R0 = ROOT.parent/"REBUILD29"/"paired-r1"/"R0.bin"
TRAIN = ROOT/"train-r1"
DLL_SHA = "5fa2ab1a040dea584fa0d4fd62f720f70aadc5bab8925ce842242aec8503898b"
R0_SHA = "7747a80889a48c5441e53e7cc7627d03139b015ba0dec7d4fa4d53d4bcb96bae"


def read(path):
    return json.loads(path.read_text("utf-8"))


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def status(stage, **extra):
    data = dict(stage=stage, pid=os.getpid(), local_time=datetime.now().isoformat(), **extra)
    atomic(ROOT/"status.json", data)
    print(data, flush=True)


def run(name, cfg, dll, cat, *, groups=1, weights=None, fixed=None, boundary=None):
    args = SimpleNamespace(name=name, root=ROOT, groups=groups, weights=weights,
                           command="train" if name == TRAIN.name else "evaluate",
                           until_boundary=boundary or float("inf"), until_update=float("inf"),
                           resume=(ROOT/name/"checkpoint.pt").exists(), verify=False)
    run_prefix(args, cfg, dll, cat, fixed=fixed)


def check_group(path):
    result = read(path)
    require(len(result["trajectories"]) == 8, "missing lanes")
    for lane in result["trajectories"]:
        r, steps = lane["report"], lane["steps"]
        require(len(steps) == 168 and r["done"] and r["arrived"] == r["completed"] > 0
                and r["delay"] > 0 and not r["pending"], "unsettled")
        audit = steps[-1]["audit"]
        require(sum(audit["counts"]) == r["arrived"] == sum(s["arrivals"] for s in steps),
                "arrivals differ")
        np.testing.assert_allclose([sum(audit["parts"]), sum(audit["delay"])],
                                   r["delay"], rtol=1e-7)
    return result


def pilot(cfg, dll, cat):
    require(not (ROOT/"run.json").exists(), "pilot already registered")
    sha = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    atomic(ROOT/"run.json", dict(source_commit=sha, config=cfg, engine=DLL_SHA, r0=R0_SHA,
                                 started=datetime.now().isoformat()))
    status("pilot")
    start = time.monotonic()
    run(TRAIN.name, cfg, dll, cat, boundary=1)
    status("restoring-first-boundary")
    run(TRAIN.name, cfg, dll, cat)
    seconds = time.monotonic()-start
    first = check_group(TRAIN/"group-001.json")
    stats = first["training"]
    steps = stats["updates"]
    require(len(steps) == 4 and all(s["n"] == 336 for s in steps) and
            max(map(abs, steps[0]["log_ratio"])) <= 2e-5 and
            steps[0]["upstream_grad"] == 0 and steps[0]["head_grad"] > 0 and
            max(s["upstream_grad"] for s in steps[1:]) > 0 and
            all(s["actor_change"] > 0 and s["critic_change"] > 0 for s in steps),
            "pilot gradients or replay failed")
    saved = torch.load(TRAIN/"checkpoint.pt", weights_only=False)
    require(saved["group"] == 1 and saved["tick"] == 168 and not saved["lanes"],
            "incomplete group checkpoint")
    weights = torch.load(TRAIN/"policy-004.pt", weights_only=True)
    require(all(torch.equal(v, saved["model"][k]) for k, v in weights.items()),
            "checkpoint / weights differ")
    atomic(ROOT/"pilot.json", dict(seconds=seconds, update_s=first["update_s"], stats=stats))
    status("pilot-verified", seconds=seconds)


def sizing(seconds, update_s, now, target):
    # Five evaluation cohorts. Reserve 6% of remaining time for speed variation.
    remaining = (target-now).total_seconds()
    eval_s = 5 * (seconds-update_s)
    additional = int((remaining*.94-eval_s)//seconds)
    groups = additional+1
    require(groups >= 4, "insufficient time for four distinct versions")
    versions = [0, 4*((groups+1)//2), 4*((3*groups+2)//4), 4*groups]
    return dict(groups=groups, versions=versions, remaining_s=remaining, pilot_s=seconds,
                evaluation_s=eval_s, target=target.isoformat(), locked=now.isoformat(),
                estimated_finish=(now+timedelta(seconds=additional*seconds+eval_s)).isoformat())


def compare(rows, a, b):
    changes = [1-x["mean_ms"]/y["mean_ms"] for x, y in
               zip(rows[a]["trajectories"], rows[b]["trajectories"], strict=True)]
    gain = 1-rows[a]["mean_ms"]/rows[b]["mean_ms"]
    faster = sum(v > 0 for v in changes)
    worse = sum(v < -.1 for v in changes)
    return dict(gain=gain, faster=faster, worse_over_10=worse, paired=changes,
                median=float(np.median(changes)), worst=min(changes),
                passed=gain >= .05 and faster >= 6 and worse <= 1)


def evaluate(cfg, dll, cat, plan, *, root=ROOT, execute=run, report=status):
    base = np.fromfile(R0, np.uint8).reshape(22, 32)
    mapped = {}

    def control(seed, frame):
        if seed not in mapped:
            mapped[seed] = map_layout(base, cat, frame[32:64], frame[64:96])
        return mapped[seed]

    rows, table, expected = {}, {}, None
    for v in [*plan["versions"], "R0"]:
        name = "fixed-r0" if v == "R0" else f"eval-{v:03}"
        report(name)
        if v == "R0":
            execute(name, cfg, dll, cat, fixed=control)
        else:
            execute(name, cfg, dll, cat, weights=root/"train-r1"/f"policy-{v:03}.pt")
        rows[v] = result = check_group(root/name/"group-001.json")
        signatures, details = [], []
        for l in result["trajectories"]:
            signatures.append((l["seed"], l["policy_seed"], [
                (s["frame_sha"], s["audit"]["marks"], s["audit"]["fingerprint"])
                for s in l["steps"]]))
            audit, r = l["steps"][-1]["audit"], l["report"]
            details.append(dict(seed=l["seed"], mean_ms=l["mean_ms"],
                                throughput=r["arrived"]/(168*7200), skipped=audit["marks"]-r["arrived"],
                                tail_s=r["time"]-168*7200, peak=audit["peak"],
                                parts_ms=[1000*p/r["arrived"] for p in audit["parts"]],
                                service_ms=[1000*d/n if n else None for d, n in
                                            zip(audit["delay"], audit["counts"])]))
        if expected is None:
            expected = signatures
        require(expected == signatures, "unpaired exogenous process")
        table[str(v)] = dict(mean_ms=result["mean_ms"], lanes=details)
    _, mid, late, end = plan["versions"]
    times = [rows[v]["mean_ms"] for v in (mid, late, end)]
    atomic(root/"acceptance.json", dict(versions=table, learning=compare(rows, end, 0),
                                         fixed=compare(rows, end, "R0"),
                                         late_span=(max(times)-min(times))/times[0],
                                         repetitions=1))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=["pilot", "launch", "resume"])
    parser.add_argument("--target", type=datetime.fromisoformat)
    args = parser.parse_args()
    torch.set_num_threads(1)
    cfg = read(CONFIG)
    require(digest(ROOT/"engine.dll") == DLL_SHA and digest(R0) == R0_SHA, "artifact mismatch")
    dll = load_library(ROOT/"engine.dll")
    cat = read_catalog(dll)
    if args.phase == "pilot":
        pilot(cfg, dll, cat)
        return
    path = ROOT/"plan.json"
    if args.phase == "launch":
        require(not path.exists() and args.target is not None, "missing target or existing plan")
        measured = read(ROOT/"pilot.json")
        plan = sizing(measured["seconds"], measured["update_s"], datetime.now(), args.target)
        plan["checked_streams"] = validate_seeds(cfg, plan["groups"])
        atomic(path, plan)
    plan = read(path)
    status("training", **plan)
    run(TRAIN.name, cfg, dll, cat, groups=plan["groups"])
    for g in range(1, plan["groups"]+1):
        check_group(TRAIN/f"group-{g:03}.json")
    evaluate(cfg, dll, cat, plan)
    status("complete")


if __name__ == "__main__":
    try:
        main()
    except Exception as error:
        status("failed", reason=str(error))
        raise
