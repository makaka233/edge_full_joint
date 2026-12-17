"""Run the approved engineering gate, then train and evaluate with one shared deadline."""
import argparse
import json
from pathlib import Path
import subprocess
import time
from types import SimpleNamespace

import numpy as np
import torch

from agents.deployment.inference import Deployer
from training.environment import load_library, read_catalog, read_routes
from training.rollout import JOINT_ROOT as ROOT, atomic, digest, run

CONFIG = Path("configs/rebuild32.json")
BUDGET = 7200


def read(path):
    return json.loads(path.read_text("utf-8"))


def verify_settled(report, count, horizon):
    assert report["complete"] and report["regular_steps"] == count * horizon
    assert len(report["trajectories"]) == count
    for lane in report["trajectories"]:
        assert len(lane["steps"]) == horizon
        last = lane["steps"][-1]
        r = lane["report"]
        assert r["done"] and not r["pending"] and r["arrived"] == r["completed"] > 0
        assert not any(s["tail"] for s in lane["steps"])
        assert sum(s["arrivals"] for s in lane["steps"]) == r["arrived"]
        np.testing.assert_allclose(sum(last["audit"]["parts"]), r["delay"], rtol=1e-7)
        assert last["remaining"] > 0 and r["time"] <= (horizon+1)*7200


def check_engineering(dll, cat, folder, report):
    verify_settled(report, 4, 4)
    updates = report["updates"]
    assert [u["steps"] for u in updates] == [8, 4, 4]
    assert updates[0]["bootstrap"] == updates[2]["bootstrap"] == [0., 0.]
    assert updates[1]["reference"] == updates[2]["reference"] == updates[0]["next_reference"]
    assert updates[0]["reference"] is None
    assert any(updates[1]["bootstrap"])
    for tick, index in ((4, 0), (6, 1)):
        actions = torch.load(folder/f"actions-{tick:04}.pt", weights_only=False)
        for seed, steps in actions.items():
            policy = Deployer(cat, folder/f"policy-{index:03}.pt", seed + 100000, routes=read_routes(dll))
            for step in steps:
                layout = policy.act(step["observation"], step["frame"])
                np.testing.assert_array_equal(layout, step["decision"]["layout"])
            if tick == 6:
                next_model = Deployer(cat, folder/"policy-002.pt", seed + 100000, routes=read_routes(dll))
                next_model.rng.bit_generator.state = policy.rng.bit_generator.state
                after = torch.load(folder/"actions-0008.pt", weights_only=False)[seed]
                for step in after:
                    actual = next_model.act(step["observation"], step["frame"])
                    np.testing.assert_array_equal(actual, step["decision"]["layout"])
    first = report["trajectories"][0]
    assert first["policy_seed"] == first["seed"] + 100000


def main():
    if not __debug__:
        raise RuntimeError("verification requires assertions")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--engineering-only", action="store_true")
    args = parser.parse_args()
    cfg = read(CONFIG)
    assert (cfg["lanes"], cfg["window_periods"], cfg["steps_per_env"],
            cfg["train_groups"], cfg["eval_groups"]) == (8, 168, 12, 3, 1)
    torch.set_num_threads(1)
    dll = load_library(ROOT/"engine.dll")
    catalog = read_catalog(dll)
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    lock = ROOT/"run.json"
    with lock.open("x", encoding="utf-8") as out:
        json.dump(dict(commit=commit, seconds=BUDGET, config=cfg,
                       dll=digest(ROOT/"engine.dll"), engineering_only=args.engineering_only,
                       started=time.time()), out, indent=2)
    start = time.monotonic()
    completed = []

    def execute(name, config, weights=None, resume=False, until=float("inf")):
        seconds = BUDGET - (time.monotonic()-start)
        if seconds <= 0:
            raise TimeoutError("budget exhausted before " + name)
        ns = SimpleNamespace(name=name, root=ROOT, seconds=seconds, until_boundary=until,
                             until_update=float("inf"), command="evaluate" if weights else "train",
                             weights=weights, resume=resume, verify=False)
        run(ns, config, dll, catalog)
        result = read(ROOT/name/"results.json")
        if not result["complete"] and result["boundaries"] != until:
            raise TimeoutError("stopped at saved boundary: " + name)
        return result

    def status(stage):
        elapsed = time.monotonic()-start
        atomic(ROOT/"status.json", dict(elapsed=elapsed, completed=completed, stage=stage))
        print(f"elapsed={elapsed:.1f}s stage={stage}", flush=True)

    smoke = dict(cfg, window_periods=4, steps_per_env=2, lanes=2, train_groups=2,
                 train_demand_start=32090000, train_policy_start=32190000,
                 model_seed=20261217, cost_scale=122.25*7200*4)
    try:
        status("engineering")
        # Restore after a live first-group boundary, a full group, then a segmented update.
        for stop in (1, 4, 6, 8):
            result = execute("engineering", smoke, resume=stop != 1, until=stop)
        check_engineering(dll, catalog, ROOT/"engineering", result)
        completed.append("engineering")
        if not args.engineering_only:
            status("train-r1")
            trained = execute("train-r1", cfg)
            verify_settled(trained, 24, 168)
            assert len(trained["updates"]) == 29
            assert [u["steps"] for u in trained["updates"]] == [1344]+[96]*28
            completed.append("train-r1")
            for version in (0, 29):
                name = f"eval-{version:03}"
                status(name)
                evaluated = execute(name, cfg, ROOT/"train-r1"/f"policy-{version:03}.pt")
                verify_settled(evaluated, 8, 168)
                completed.append(name)
    except BaseException:
        status("stopped")
        raise
    status("complete")


if __name__ == "__main__":
    main()
