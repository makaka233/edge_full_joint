"""Read-only audit of complete REBUILD10 runs. No sampling or environment steps."""
import json
from pathlib import Path
import sys

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from agents.deployment.feasibility import Feasibility
from agents.deployment.inference import load_weights
from agents.deployment.model import AgentD
from agents.deployment.observation import encode
from agents.deployment.policy import Decision, feedback_probabilities, path_log_prob
from training.environment import load_library, read_catalog
from training.rollout import RATIO_ROOT as ROOT, digest

TRAIN = ROOT / "train-r1"


def read(file):
    return json.loads(file.read_text(encoding="utf-8"))


def target_check(batch, metrics, scale):
    """Compute suffix totals by subtraction, independently of training.a2c."""
    total = [steps[-1]["report"] for steps in batch.values()]
    targets = []
    for i, steps in enumerate(batch.values()):
        others = total[:i]+total[i+1:]
        d = np.mean([r["delay"] for r in others])
        n = np.mean([r["arrived"] for r in others])
        prior_area, prior_n = 0., 0
        for step in steps:
            targets.append((n*(total[i]["delay"]-prior_area)
                            - d*(total[i]["arrived"]-prior_n))/scale**2)
            r = step["report"]
            prior_area, prior_n = r["delay"]+r["age"], r["arrived"]
    assert metrics["seeds"] == list(batch)
    assert not any(metrics["bootstrap"])
    np.testing.assert_allclose(metrics["targets"], targets, rtol=2e-6, atol=1e-10)


def critic_errors(updates):
    # Separate the cold start, the second decision and all settlement decisions.
    errors = [[], [], []]
    for update in updates:
        offset = 0
        for length in update["lengths"]:
            for t in range(length):
                estimate = update["estimates"][offset]
                target = update["targets"][offset]
                errors[min(t, 2)].append(((estimate-target)**2, target**2))
                offset += 1
    for phase, samples in zip(("first", "second", "tail"), errors):
        if samples:
            print(phase, "RMSE critic / zero", np.sqrt(np.mean(samples, axis=0)).tolist())


@torch.no_grad()
def audit(folder, cfg, catalog, version=None):
    train = version is None
    groups = cfg["train_groups" if train else "eval_groups"]
    manifest = read(folder / "manifest.json")
    assert manifest["config"] == cfg and manifest["dll_sha256"] == digest(ROOT / "engine.dll")
    results = read(folder / "results.json")
    assert results["complete"] and len(results["updates"]) == (groups if train else 0)
    assert results["regular_steps"] == groups*cfg["lanes"]*cfg["window_periods"]
    files = sorted(folder.glob("actions-*.pt"))
    assert len(files) == groups
    model = AgentD(catalog, feedback=True, center=True, occupancy=True)
    check = Feasibility(catalog.nodes[:, 1:], catalog.stages[:, 6:])
    counts = np.zeros(8, dtype=np.int64)
    delay = np.zeros(8)
    singles = np.zeros(22, dtype=np.int64)
    by_pair, external = {}, {}
    regular, replicas, free, selected, saturated, actions = (0,)*6
    for group, file in enumerate(files):
        weights = TRAIN/f"policy-{group if train else version:03d}.pt"
        if not train:
            assert manifest["weights_sha256"] == digest(weights)
        load_weights(model, weights)
        batch = torch.load(file, map_location="cpu", weights_only=False)
        assert len(batch) == cfg["lanes"]
        if train:
            target_check(batch, results["updates"][group], cfg["cost_scale"])
        for lane, (seed, steps) in enumerate(batch.items()):
            index = group*cfg["lanes"]+lane
            record = results["trajectories"][index]
            prefix = "train" if train else "eval"
            assert seed == record["seed"] == cfg[prefix+"_demand_start"]+index
            assert record["policy_seed"] == cfg[prefix+"_policy_start"]+index
            r = steps[-1]["report"]
            assert r == record["report"] and r["done"] and not r["pending"]
            assert r["arrived"] == r["completed"] == sum(s["arrivals"] for s in steps)
            np.testing.assert_allclose(sum(s["cost"] for s in steps)*cfg["cost_scale"], r["delay"])
            service = steps[-1]["audit"]
            assert sum(service["counts"]) == r["arrived"]
            np.testing.assert_allclose(sum(service["delay"]), r["delay"], rtol=1e-9)
            counts += service["counts"]
            delay += service["delay"]
            by_pair[seed] = 1000*r["delay"]/r["arrived"]
            external[seed] = (service["marks"], service["fingerprint"])
            for t, step in enumerate(steps):
                actions += 1
                assert step["remaining"] == max(0., 1.-t/cfg["window_periods"])
                assert step["tail"] == (t >= cfg["window_periods"])
                assert not step["tail"] or step["arrivals"] == 0
                raw, valid = step["observation"]
                assert valid == min(24, 8*t)
                if t:
                    np.testing.assert_equal(raw[6144:6848].reshape(22, 32),
                                            steps[t-1]["decision"]["layout"])
                if 0 < t <= cfg["window_periods"]:
                    np.testing.assert_allclose(raw[7016:9064].sum()*900,
                                               steps[t-1]["cost"]*cfg["cost_scale"], rtol=1e-9)
                z, v = model(encode(raw, valid), step["remaining"])
                decision = Decision(**step["decision"])
                check.validate(decision.layout)
                assert v.item() == step["value"]
                assert path_log_prob(z, decision, model.feedback_cpu).item() == step["log_prob"]
                if not step["tail"]:
                    q, taken = feedback_probabilities(z, decision, model.feedback_cpu)
                    regular += 1
                    singles += decision.layout.sum(axis=1) == 1
                    replicas += int(decision.layout.sum())
                    free += len(q)
                    selected += int(taken.sum())
                    saturated += int(((q == 0) | (q == 1)).sum())
    assert regular == results["regular_steps"]
    if train:
        critic_errors(results["updates"])
    ms = 1000*delay.sum()/counts.sum()
    if not train:
        np.testing.assert_allclose(ms, results["mean_ms"], rtol=1e-9)
    print(folder.name, "actions", actions, "requests", counts.sum(), "ms", round(ms, 3),
          "replicas", round(replicas/regular, 2), "free", free, "selected", selected,
          "saturated", saturated)
    print("counts", counts.tolist(), "service ms", np.round(delay*1000/counts, 3).tolist())
    print("one replica per stage, regular decisions only", singles.tolist())
    print("median trajectory ms", round(np.median(list(by_pair.values())), 3),
          "requests/s", round(counts.sum()/(regular*7200), 3))
    return by_pair, external


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("verification needs assertions")
    torch.set_num_threads(1)
    config = read(Path("configs/rebuild10.json"))
    cat = read_catalog(load_library(ROOT/"engine.dll"))
    audit(TRAIN, config, cat)
    reference, marks = audit(ROOT/"eval-000", config, cat, 0)
    for version in (16, 32):
        current, streams = audit(ROOT/f"eval-{version:03d}", config, cat, version)
        assert streams == marks
        delta = np.array([current[k]-reference[k] for k in reference])
        print("paired wins", int((delta < 0).sum()), "of", len(delta),
              "median change ms", round(np.median(delta), 3))
