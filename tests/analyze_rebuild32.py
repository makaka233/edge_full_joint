"""Read-only acceptance audit. No environment instances, learning, or seed selection."""
import json
import math
from statistics import mean, median

import numpy as np
import torch

from agents.deployment.inference import live_check, load_weights, sample
from agents.deployment.joint import JointAgentD
from agents.deployment.observation import encode, resources
from agents.deployment.policy import Decision, feedback_probabilities
from training.environment import load_library, read_catalog, read_routes
from training.rollout import JOINT_ROOT as ROOT, atomic, digest


def read(file):
    return json.loads(file.read_text("utf-8"))


def summary(rows, horizon):
    steps = [s for r in rows for s in r["steps"]]
    last = [r["steps"][-1]["audit"] for r in rows]
    reports = [r["report"] for r in rows]
    assert all(r["done"] and r["arrived"] == r["completed"] and not r["pending"] for r in reports)
    assert all(len(r["steps"]) == horizon for r in rows)
    assert all(not s["tail"] for s in steps)
    n = sum(r["arrived"] for r in reports)
    total = math.fsum(r["delay"] for r in reports)
    counts = np.sum([a["counts"] for a in last], axis=0)
    delays = np.sum([a["delay"] for a in last], axis=0)
    components = np.sum([a["parts"] for a in last], axis=0)
    np.testing.assert_allclose([components.sum(), delays.sum()], total, rtol=1e-7)
    assert counts.sum() == sum(s["arrivals"] for s in steps) == n
    return dict(requests=n, mean_ms=1000*total/n, rate=n/(len(rows)*horizon*7200),
                marks=sum(a["marks"] for a in last), service_n=counts.tolist(),
                service_ms=(1000*delays/counts).tolist(), parts_ms=(1000*components/n).tolist(),
                mean_replicas=mean(s["replicas"] for s in steps),
                mean_pending=mean(s["boundary_pending"] for s in steps),
                max_boundary=max(s["boundary_pending"] for s in steps),
                max_inflight=max(a["peak"] for a in last),
                tail_s=max(s.get("tail_seconds", 0) for s in steps),
                network_ms=1000*mean(s["network_s"] for s in steps),
                decoder_ms=1000*mean(s["policy_s"] for s in steps),
                seconds_per_step=mean(s["simulation_s"] for s in steps))


def verify_training(report, cfg):
    """Reconstruct return targets independently by cumulative endpoint differences."""
    rows = {r["seed"]: r for r in report["trajectories"]}
    positions = {seed: 0 for seed in rows}
    scale = cfg["cost_scale"]
    reference = None
    diagnostics = []
    for update in report["updates"]:
        assert update["reference"] == reference
        targets, weights, replicas = [], [], []
        end_rows = [rows[k]["report"] for k in update["seeds"]]
        for j, seed in enumerate(update["seeds"]):
            steps = rows[seed]["steps"]
            start = positions[seed]
            end = start + update["lengths"][j]
            positions[seed] = end
            boundary = steps[end-1]["report"]
            bootstrap = update["bootstrap"][j]
            if boundary["done"]:
                assert bootstrap == 0 and end == cfg["window_periods"]
            if reference is None:
                others = end_rows[:j] + end_rows[j+1:]
                count = sum(x["arrived"] for x in others)
                lam = math.fsum(x["delay"] for x in others)/count
                weight = count/len(others)/scale
            else:
                lam, weight = reference, 1.
            np.testing.assert_allclose(update["coefficients"][j], [lam, weight], rtol=1e-12)
            for t in range(start, end):
                replicas.append(steps[t]["replicas"])
                r = steps[t-1]["report"] if t else dict(age=0, delay=0, arrived=0)
                area = boundary["delay"] + boundary["age"] - r["delay"] - r["age"]
                targets.append(bootstrap + (area-lam*(boundary["arrived"]-r["arrived"]))/scale)
                weights.append(weight)
        np.testing.assert_allclose(update["targets"], targets, atol=1e-12, rtol=1e-11)
        delta = np.asarray(update["estimates"]) - targets
        np.testing.assert_allclose(update["critic_loss"], .5*np.mean(delta**2), atol=1e-12)
        np.testing.assert_allclose(update["advantage_rms"], np.mean((delta*weights)**2)**.5, atol=1e-12)
        # Nonterminal targets include the same boundary value for every step in a lane.
        continuation = np.repeat(update["bootstrap"], update["lengths"])
        diagnostics.append(dict(estimate=mean(update["estimates"]), target=mean(targets),
                                continuation=float(continuation.mean()),
                                observed=float(np.mean(targets-continuation)),
                                replicas=mean(replicas),
                                saturation=update["saturated"]/update["free"],
                                rmse=float(np.mean(delta**2)**.5)))
        if "next_reference" in update:
            reference = math.fsum(r["delay"] for r in end_rows)/sum(r["arrived"] for r in end_rows)
            assert update["next_reference"] == reference
    assert set(positions.values()) == {cfg["window_periods"]}
    updates = report["updates"]
    return dict(diagnostics=diagnostics,
                reference_s=[u["next_reference"] for u in updates if "next_reference" in u],
                update_seconds=[u["seconds"] for u in updates],
                norm=[u["gradient_norm"] for u in updates],
                clipped=sum(u["gradient_norm"] > cfg["max_grad_norm"] for u in updates),
                advantage_rms=[u["advantage_rms"] for u in updates],
                saturation=sum(u["saturated"] for u in updates)/sum(u["free"] for u in updates))


def critic_errors(values, targets):
    errors = np.array(values)-np.array(targets)
    return dict(rmse=float(np.mean(errors**2)**.5),
                zero_rmse=float(np.mean(np.square(targets))**.5),
                mean_error=float(errors.mean()))


@torch.no_grad()
def evaluate(folder, cfg, reference, model, catalog):
    report = read(folder/"results.json")
    assert report["complete"] and not report["updates"]
    load_weights(model, folder/"policy-000.pt")
    rows = {r["seed"]: r for r in report["trajectories"]}
    streams = {k: np.random.default_rng(r["policy_seed"]) for k, r in rows.items()}
    counters = {k: 0 for k in rows}
    frames, pairs = {}, {}
    values, targets, times, replicas = [], [], [], []
    saturated = free = 0
    for path in sorted(folder.glob("actions-*.pt")):
        block = torch.load(path, weights_only=False)
        assert set(block) == set(rows)
        for seed, steps in block.items():
            lane = rows[seed]
            for s in steps:
                t = counters[seed]
                counters[seed] += 1
                actual = lane["steps"][t]
                assert s["report"] == actual["report"] and s["audit"] == actual["audit"]
                assert s["remaining"] == 1.-t/cfg["window_periods"]
                a = sample(s["observation"], model, streams[seed], live_check(catalog, s["frame"]),
                           s["remaining"], frame=s["frame"], reference=reference)
                assert a["log_prob"] == s["log_prob"]
                for key, x in a["decision"].items():
                    np.testing.assert_array_equal(x, s["decision"][key])
                decision = Decision(**a["decision"])
                replicas.append(decision.layout.sum(1))
                # Recompute feedback saturation at the frozen policy.
                live = resources(s["frame"])
                logits, _ = model(encode(*s["observation"]), live)
                q, _ = feedback_probabilities(logits, decision, live.feedback_cpu)
                free += q.numel()
                saturated += ((q == 0) | (q == 1)).sum().item()
                frames[seed, t] = s["frame"]
                pairs[seed, t] = (s["audit"]["marks"], s["audit"]["fingerprint"])
                prev = lane["steps"][t-1]["report"] if t else dict(arrived=0, age=0, delay=0)
                r = lane["report"]
                target = (r["delay"]-prev["delay"]-prev["age"]
                          -reference*(r["arrived"]-prev["arrived"]))/cfg["cost_scale"]
                values.append(a["value"])
                targets.append(target)
                times.append(t)
    assert set(counters.values()) == {cfg["window_periods"]}
    stats = summary(list(rows.values()), cfg["window_periods"])
    np.testing.assert_allclose(stats["mean_ms"], report["mean_ms"])
    stats.update(replayed=len(values), saturation=saturated/free,
                 stage_replicas=np.mean(replicas, axis=0).tolist(),
                 critic=critic_errors(values, targets))
    stats["critic_by_quarter"] = []
    for i in range(4):
        mask = (4*np.array(times)//cfg["window_periods"]) == i
        stats["critic_by_quarter"].append(critic_errors(np.array(values)[mask], np.array(targets)[mask]))
    return rows, frames, pairs, stats

def main():
    if not __debug__:
        raise RuntimeError("verification requires assertions")
    torch.set_num_threads(1)
    info, status = read(ROOT/"run.json"), read(ROOT/"status.json")
    assert status["completed"] == ["engineering", "train-r1", "eval-000", "eval-029"]
    cfg = info["config"]
    for name in status["completed"]:
        manifest = read(ROOT/name/"manifest.json")
        assert manifest["source_commit"] == info["commit"]
        assert manifest["dll_sha256"] == info["dll"] == digest(ROOT/"engine.dll")
        if name != "engineering":
            assert manifest["config"] == cfg
        if name.startswith("eval-"):
            version = name.split("-")[1]
            assert manifest["weights_sha256"] == digest(ROOT/"train-r1"/f"policy-{version}.pt")
    engineering = read(ROOT/"engineering"/"results.json")
    verify_training(engineering, read(ROOT/"engineering"/"manifest.json")["config"])
    train = read(ROOT/"train-r1"/"results.json")
    assert train["complete"] and train["regular_steps"] == 4032 and len(train["updates"]) == 29
    metrics = verify_training(train, cfg)
    metrics["groups"] = [summary(train["trajectories"][i:i+8], 168) for i in range(0,24,8)]
    metrics["norm_median"] = median(metrics["norm"])
    reference = metrics["reference_s"][0]
    dll = load_library(ROOT/"engine.dll")
    catalog = read_catalog(dll)
    model = JointAgentD(catalog, read_routes(dll))
    before, frames, keys, initial = evaluate(ROOT/"eval-000", cfg, reference, model, catalog)
    after, other, paired, final = evaluate(ROOT/"eval-029", cfg, reference, model, catalog)
    assert keys == paired and set(before) == set(after) and len(before) == 8
    assert not set(before).intersection(r["seed"] for r in train["trajectories"])
    for key, frame in frames.items():
        np.testing.assert_array_equal(frame, other[key])
    pairs = []
    for seed, a in before.items():
        b = after[seed]
        assert a["policy_seed"] == b["policy_seed"]
        pairs.append(dict(seed=seed, initial=a["mean_ms"], final=b["mean_ms"],
                          improvement_pct=100*(1-b["mean_ms"]/a["mean_ms"])))
    result = dict(commit=info["commit"], elapsed=status["elapsed"], training=metrics,
                  initial=initial, final=final, paired=pairs,
                  improvement_pct=100*(1-final["mean_ms"]/initial["mean_ms"]),
                  pairs_better=sum(p["improvement_pct"] > 0 for p in pairs))
    atomic(ROOT/"analysis.json", result)
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
