"""Read-only audit of the completed batch. No env.step or optimizer.step."""
import json
import math
import sys
from dataclasses import fields

import numpy as np
import torch

from agents.deployment.feasibility import Feasibility
from agents.deployment.model import AgentD
from agents.deployment.observation import encode
from agents.deployment.policy import Decision, decode, path_log_prob
from training.deployment import DLL, ROOT
from training.environment import load_library, read_catalog


def capacity_bound(catalog, layout, next_obs):
    """Post-hoc lower bound for pending S6/S7 arrivals in this period only.

    Each such request needs stage 16 or 19. Even if the whole union of
    hosting CPUs were dedicated to these stages, some work cannot fit.
    """
    periods = next_obs[:8*32*8].reshape(8, 32, 8)
    arrivals = np.rint(periods * 900).sum(axis=(0, 1)).astype(int)
    selected = [15, 18]  # zero-based indices, different services
    services = catalog.stages[selected, 0].astype(int)
    work = catalog.stages[selected, 3]
    needed = arrivals[services] @ work
    capacity = catalog.nodes[layout[selected].any(axis=0), 0].sum()
    lower = max(0, math.floor((needed - capacity * 7200) / max(work)))
    return needed / 7200, capacity, lower


@torch.no_grad()
def audit():
    torch.set_num_threads(1)
    folder = ROOT / "seed41-42-r1"
    run = torch.load(folder / "checkpoint.pt", map_location="cpu", weights_only=False)
    summary = json.loads((folder / "results.json").read_text(encoding="utf-8"))
    cfg = run["manifest"]["config"]
    assert run["update"] == summary["update"] and run["manifest"] == summary["manifest"]
    assert run["update"]["steps"] == 24 and summary["mean_delay_ms"] is None
    assert all(s["step"].item() == 1 for s in run["optimizer"]["state"].values())
    cat = read_catalog(load_library(DLL))
    model = AgentD(cat)
    model.load_state_dict(torch.load(folder / "initial.pt", map_location="cpu", weights_only=True))
    check = Feasibility(cat.nodes[:, 1:], cat.stages[:, 6:])
    assert len(run["steps"]) == 2
    all_steps = []
    for i, steps in enumerate(run["steps"]):
        assert len(steps) == 12
        rng = np.random.default_rng(cfg["policy_seeds"][i])
        prev = 0.
        for t, step in enumerate(steps):
            obs, n = step["observation"]
            assert n == min(24, 8*t)
            z, value = model(encode(obs, n))
            choice = decode(z.numpy(), check, rng)
            for field in fields(Decision):
                np.testing.assert_array_equal(getattr(choice, field.name), step["decision"][field.name])
            assert value.item() == step["value"]
            assert path_log_prob(z, choice).item() == step["log_prob"]
            next_obs = steps[t+1]["observation"] if t < 11 else run["boundary"][i]
            np.testing.assert_array_equal(choice.layout.flatten(), next_obs[0][6144:6848])
            report = step["report"]
            demand, capacity, lower = capacity_bound(cat, choice.layout, next_obs[0])
            assert report["pending"] >= lower
            if lower:
                print("seed", cfg["demand_seeds"][i], "period", t + 1,
                      "stage 16+19 demand/capacity Gcycles/s", demand, capacity,
                      "pending lower bound", lower)
            assert report["time"] == (t+1)*7200 and not report["done"]
            assert report["arrived"] == report["completed"] + report["pending"]
            area = report["delay"] + report["age"]
            np.testing.assert_allclose(area-prev, step["cost"] * cfg["cost_scale"], rtol=1e-12)
            prev = area
        assert rng.bit_generator.state == run["rngs"][i]
        assert model(encode(*run["boundary"][i]))[1].item() == run["update"]["bootstrap"][i]
        assert run["reports"][i] == steps[-1]["report"]
        all_steps += steps
        print("seed", cfg["demand_seeds"][i], "pending by boundary",
              [s["report"]["pending"] for s in steps], "last report", run["reports"][i])
    for name in ("network_s", "policy_s", "simulation_s"):
        times = [s[name] for s in all_steps]
        print(name, "sum/mean/min/median/max", sum(times), np.mean(times), min(times),
              np.median(times), max(times))
    diff = {}
    for key, p in model.named_parameters():
        group = key.split(".")[0]
        diff[group] = max(diff.get(group, 0.), (p-run["model"][key]).abs().max().item())
    assert diff == run["update"]["max_abs_changes"] and min(diff.values()) > 0
    assert all(torch.isfinite(p).all() for p in run["model"].values())
    assert all(torch.isfinite(t).all() for state in run["optimizer"]["state"].values()
               for t in state.values())
    print("PASS 24 exact action replays, 2 bootstraps, one optimizer step, all groups changed")
    print("source", run["manifest"]["source_commit"])


if __name__ == "__main__":
    if not __debug__:
        sys.exit("assertions required")
    audit()
