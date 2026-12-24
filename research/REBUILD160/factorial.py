"""Fixed-scenario, evaluation-only intervention on the two trained policies."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import json

import numpy as np
import torch

from training.rollout import direct_rollout, pairing, unpack


def compare(a, b, fixed_plan):
    if len(a) != len(b):
        raise ArithmeticError("incomplete comparison")
    differences = []
    for x, y in zip(a, b, strict=True):
        if x["seed"] != y["seed"]:
            raise ArithmeticError("misaligned scenario")
        left, right = x["steps"][0], y["steps"][0]
        pairing([(x["seed"], [left]), (y["seed"], [right])])
        if fixed_plan and (left["policy"]["plan"] != right["policy"]["plan"]
                           or left["copies"] != right["copies"]):
            raise ArithmeticError("quantity plan changed in location test")
        count = sum(abs(i-j) for i, j in zip(left["copies"], right["copies"], strict=True))
        flips = int((unpack(left["packed"]) != unpack(right["packed"])).sum())
        differences.append(dict(seed=x["seed"], changed=bool(flips),
                                count_l1=count, moved=(flips-count)//2,
                                both_window=x["status"] == y["status"] == "window",
                                risk_delta=int(y["status"] == "risk")-int(x["status"] == "risk"),
                                severe_delta=int(y["severe"])-int(x["severe"]),
                                observed_s_delta=y["sum_s"]-x["sum_s"]))
    complete = [r["observed_s_delta"] for r in differences if r["both_window"]]
    return dict(pairs=differences, changed=sum(r["changed"] for r in differences),
                total=len(a), complete=len(complete),
                fewer_seconds=sum(d < 0 for d in complete), same_seconds=complete.count(0),
                complete_median_delta=float(np.median(complete)) if complete else None,
                complete_mean_delta=float(np.mean(complete)) if complete else None,
                risk_delta=sum(r["risk_delta"] for r in differences),
                severe_delta=sum(r["severe_delta"] for r in differences))


def run(folder, tools):
    """Evaluate all cells once on identical exogenous scenes and sample keys."""
    setup, make, restore, fingerprint, identity, metrics, write = tools
    status = json.loads((folder/"status.json").read_bytes())
    cfg = status["config"]
    if status["state"] != "completed" or cfg["experiment"] != "REBUILD160":
        raise ValueError("requires a completed REBUILD160 run")
    scenes = list(range(160700001, 160700017))
    held = cfg["development"]+cfg["test"]+cfg["acceptance"]+[cfg["repeat"]]
    train = range(cfg["train_start"], cfg["train_start"]+cfg["scenes"]*cfg["updates"])
    if any(s in held or s in train for s in scenes):
        raise ValueError("scenario overlap")
    devices = setup(cfg)
    output = folder/"factorial"
    output.mkdir(exist_ok=False)
    report = dict(version=identity(), state="running", calls=0, scenes=scenes, results={})

    def reserve(n):
        report["calls"] += n
        write(output/"status.json", report)

    try:
        with ThreadPoolExecutor(max_workers=cfg["workers"]) as pool:
            for seed in cfg["seeds"]:
                reference = make(devices, cfg, seed).eval()
                if fingerprint(reference) != status["initial"][str(seed)]:
                    raise ValueError("cannot reconstruct initialization")
                trained = make(devices, cfg, seed)
                restore(folder, status, seed, trained)
                results = {}
                rows = {}
                for arm in ("Q0P0", "Q1P0", "Q0P1", "Q1P1", "Q1P1_permuted"):
                    model = make(devices, cfg, seed).eval()
                    q = trained if arm[1] == "1" else reference
                    p = trained if arm[3] == "1" else reference
                    model.quantity.load_state_dict(q.quantity.state_dict())
                    model.placement.load_state_dict(p.placement.state_dict())
                    if arm.endswith("permuted"):
                        # Only mislabel the graph supplied to the position encoder.
                        # CPU, RAM/SSD, quantities, simulator routes and RNG stay fixed.
                        order = torch.tensor(np.random.default_rng(160701).permutation(32))
                        for name in ("paths", "path_seconds"):
                            x = getattr(model.placement, name)
                            x.copy_(x[order][:, order])
                    report["current"] = [seed, arm]
                    rows[arm], _ = direct_rollout(devices[0], pool, model, scenes, 1, 16007, reserve,
                        progress=lambda batch: write(output/"latest.json", dict(rows=batch, arm=arm, seed=seed)))
                    results[arm] = metrics(rows[arm])
                    write(output/f"{seed}-{arm}.json", dict(metrics=results[arm], rows=rows[arm]))
                comparisons = {a+"_to_"+b:compare(rows[a], rows[b], same) for a, b, same in (
                    ("Q0P0", "Q0P1", True), ("Q1P0", "Q1P1", True),
                    ("Q0P0", "Q1P0", False), ("Q0P1", "Q1P1", False),
                    ("Q1P1_permuted", "Q1P1", True))}
                report["results"][str(seed)] = dict(arms=results, comparisons=comparisons)
                write(output/"status.json", report)
        report.update(state="completed", current=None)
    except BaseException as exc:
        report.update(state="interrupted", error=repr(exc))
        raise
    finally:
        write(output/"status.json", report)
    return output
