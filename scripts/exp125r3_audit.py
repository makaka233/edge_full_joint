"""Frozen historical comparison. This entry point never starts a simulator."""
import gzip
import hashlib
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

from edge_joint.core_deployment import PairPlacementPolicy
from edge_joint.decision_credit import (
    BANDS, GAMMA, CostPredictor, band_weights, discounted_prefix,
    policy_gradient_samples, score_weighted_offset,
)
from scripts.exp125_guard import sha, write
from scripts.exp125r1_value_replay import rows_from, tensor_state

ROOT = Path("runs/results/EXP125R3")
R2 = Path("runs/results/EXP125R2/value_replay_v2")
ROUNDS = {"development": ("EXP124", "20320111", "ABC"),
          "held": ("EXP124", "20320112", "ABC"),
          "external": ("EXP123", ("20310111", "20310112"), ("J0", "J1"))}


def layout_features(state, matrix):
    """Decision-time shares, placement density and RAM/SSD use."""
    spec = np.asarray(state["stage_spec"])
    used = (matrix.T @ spec) / np.asarray(state["capacity"])
    stage = np.asarray(state["stage"])
    work = stage[:, 0] * stage[:, 16] * 16
    equal = (matrix * (work / np.maximum(1, matrix.sum(1)))[:, None]).sum(0)
    load = equal / (20 * np.asarray(state["node"])[:, 0])
    return np.r_[matrix.mean(), used.mean(0), used.max(0), load.max(), load.std()]


def behavior_scores(job, raw, source):
    if source != "EXP124" or job.split(".")[1] not in "BC":
        return {}
    root = Path("runs/results/EXP124")
    _, arm, seed = job.split(".")
    with (root / "updates" / f"{job}.jsonl").open(encoding="utf8") as stream:
        updates = [json.loads(line) for line in stream]
    result = {}
    for start in (0, 168):
        path = root / "models" / f"{arm}.{seed}.gs{start}.pt"
        identity = json.loads(path.with_suffix(".json").read_text("utf8"))
        assert sha(path) == identity["sha256"]
        checkpoint = torch.load(path, map_location="cpu", weights_only=False)["state"]
        actor = PairPlacementPolicy(0)
        actor.load_state_dict(checkpoint["d"])
        update = next(u for u in updates if u["gs"] == start + 8)
        for row, credit in zip(raw[start:start + 8], update["credits"], strict=True):
            assert row["global_gs"] == credit["gs"]
            assert checkpoint["d_updates"] == row["D_version"]
            logp = actor.log_prob(tensor_state(row["before"]), torch.tensor(row["D_latent"]))
            error = abs(float(logp.detach()) - row["D_logp"])
            assert error < 1e-4, (job, row["global_gs"], error)
            gradients = torch.autograd.grad(logp, tuple(actor.parameters()))
            score = torch.cat([g.detach().flatten() for g in gradients]).numpy()
            result[row["global_gs"]] = dict(score=score, old_target=credit["return_target"],
                old_baseline=credit["baseline"], logp_error=error, checkpoint=str(path), sha256=identity["sha256"])
        vectors = [result[i]["score"] for i in range(start + 1, start + 9)]
        recovered = np.linalg.norm(policy_gradient_samples(np.asarray(vectors),
            np.array([c["return_target"] for c in update["credits"]]),
            np.array([c["baseline"] for c in update["credits"]]),
            np.array([c["discount"] for c in update["credits"]])).mean(0))
        assert np.isclose(recovered, update["D_grad_norm"], rtol=5e-5, atol=1e-5)
    return result


def historical_panel():
    external = {(r["job"], r["gs"]): r for r in rows_from(R2 / "external.A/predictions.jsonl.gz")}
    protocol = json.loads((R2 / "protocol.json").read_text("utf8"))
    panel, gradients, identities = [], {}, {}
    for split, (source, seeds, arms) in ROUNDS.items():
        for seed in (seeds,) if isinstance(seeds, str) else seeds:
            for arm in arms:
                job = f"train.{arm}.{seed}"
                path = Path("runs/results") / source / "macro_experience" / (job + ".jsonl.gz")
                digest = sha(path)
                sealed_sources = {Path(p): h for p, h in protocol["sources_sha256"].items()}
                assert digest == sealed_sources[path]
                identities[str(path)] = digest
                raw = list(rows_from(path))
                if split == "external":
                    raw = raw[:168]
                    reference = external
                else:
                    reference = {(job, r["gs"]): r for r in rows_from(R2 / f"A.{job}/predictions.jsonl.gz")}
                scores = behavior_scores(job, raw, source)
                history = []
                for world_start in range(0, len(raw), 168):
                    world = raw[world_start:world_start + 168]
                    assert len(world) == 168 and world[-1]["terminal"]
                    credits = [row["rho"] for row in world]
                    for i, row in enumerate(world):
                        assert row["period"] == i + 1 and row["world"] == world[0]["world"]
                        state = row["before"]
                        global_features = np.asarray(state["global_features"])
                        relation = np.asarray(state["relation"])
                        old = relation[..., 0]
                        candidate = np.asarray(row["candidate"])
                        old_layout = layout_features(state, old)
                        layout_delta = layout_features(state, candidate) - old_layout
                        ref = reference[job, row["global_gs"]]
                        pressure = ref["ideal_cpu_rho"]
                        cpu = np.expm1(relation[..., [1, 3]]).sum((0, 2))
                        wire = np.expm1(np.asarray(state["link"])[:, 1])
                        mean = float(np.mean(history)) if history else 0.
                        remaining = 168 - i
                        weights = band_weights(remaining)
                        past = dict(context=[remaining / 168, mean, np.log1p(len(history))],
                            cpu=[pressure, ref["committed_cpu_rho"], cpu.mean(), cpu.max()],
                            link=[wire.mean(), wire.max()], deployment=old_layout.tolist(),
                            plan=global_features[:20].tolist(), settlement=global_features[23:].tolist())
                        bands = [discounted_prefix(credits[i+lo:i+hi], hi-lo) * GAMMA ** lo for lo, hi in BANDS]
                        state_key = hashlib.sha256(json.dumps([state, row["candidate"]], sort_keys=True).encode()).hexdigest()
                        p = dict(split=split, source=source, job=job, world=row["world"], gs=row["global_gs"],
                            period=i+1, remaining=remaining, features=past, candidate_delta=layout_delta.tolist(),
                            action=row["T_action"], propensity=row["T_probability"], no_op=bool(np.array_equal(old, candidate)),
                            key=state_key, rho=row["rho"], target_8=discounted_prefix(credits[i:], 8),
                            target_32=discounted_prefix(credits[i:], 32), target_bands=bands,
                            target=float(sum(bands)), baseline=float(mean * weights.sum()), history=mean,
                            R2_reference_V=ref["value"], R2_reference_Q=ref["selected_q"],
                            pressure=pressure, backlog=ref["severe_backlog"],
                            versions=[row[k] for k in ("D_version", "S_version", "T_version")])
                        assert np.isclose(p["target"], ref["factual_return"])
                        assert np.isclose(p["baseline"], ref["past_reward_mean_baseline"])
                        panel.append(p)
                        history.append(row["rho"])
                        if p["gs"] in scores:
                            gradients[(job, p["gs"])] = scores[p["gs"]]
    return panel, gradients, identities


def score_error(rows, prediction):
    if not rows:
        return {"n": 0}
    errors = np.array([row[prediction] - row["target"] for row in rows])
    return dict(n=len(rows), MAE=float(abs(errors).mean()),
                RMSE=float(np.sqrt((errors ** 2).mean())), bias=float(errors.mean()))


def fit_costs(rows):
    subsets = {"B": (), "time_only": ("cpu", "link", "deployment", "plan", "settlement")}
    subsets.update({f"without_{key}": (key,) for key in ("cpu", "link", "deployment", "plan")})
    dev = [row for row in rows if row["split"] == "development"]
    targets = np.array([r["target_bands"] for r in dev])
    weights = np.array([band_weights(r["remaining"]) for r in dev])
    histories = [r["history"] for r in dev]
    models = {}
    for name, excluded in subsets.items():
        for head in ("V", "Q"):
            def design(r, action):
                f = [item for key, values in r["features"].items() if key not in excluded for item in values]
                if head == "Q" and "deployment" not in excluded:
                    f.extend(action * np.asarray(r["candidate_delta"]))
                return f
            learner = CostPredictor().fit([design(r, r["action"]) for r in dev], targets, histories, weights)
            models[f"{name}_{head}"] = {k: v.tolist() for k, v in vars(learner).items()}
            for row in rows:
                def predict(a):
                    return learner.predict(design(row, a), row["history"], row["remaining"])
                row[f"{name}_{head}"] = predict(row["action"])
                if head == "Q" and name == "B":
                    row["B_KEEP"], row["B_REDEPLOY"] = predict(0), predict(1)
                    if row["no_op"]:
                        assert row["B_KEEP"] == row["B_REDEPLOY"]
    return models


def gradient_audit(rows, scores):
    result, raw = {}, []
    rows = [dict(row, **scores[(row["job"], row["gs"])])
            for row in rows if (row["job"], row["gs"]) in scores]
    dev = [r for r in rows if r["split"] == "development"]
    for label in ("old_target", "target_8", "target_32", "target"):
        offset = score_weighted_offset(np.array([r["score"] for r in dev]),
            np.array([r[label] - r["baseline"] for r in dev]),
            np.array([GAMMA ** (r["period"] - 1) for r in dev]))
        summary = {}
        for group in ("held", "held_B", "held_C", "development"):
            selected = [r for r in rows if r["split"] == group.split("_")[0]
                        and ("_" not in group or r["job"].split(".")[1] == group[-1])]
            gradients = np.asarray([r["score"] for r in selected])
            rewards = np.asarray([r[label] for r in selected])
            discounts = np.asarray([GAMMA ** (r["period"] - 1) for r in selected])
            compare = {}
            for name, key, adjustment in (("A", "baseline", 0), ("B", "B_V", 0),
                ("C", "baseline", offset), ("historical", "old_baseline", 0)):
                baseline = np.asarray([r[key] + adjustment for r in selected])
                sample = policy_gradient_samples(gradients, rewards, baseline, discounts)
                batch = np.linalg.norm(sample.reshape(-1, 8, sample.shape[1]).mean(1), axis=1)
                compare[name] = dict(advantage_variance=float(np.var(rewards-baseline)),
                    gradient_second_moment=float(np.square(sample).sum(1).mean()),
                    gradient_dispersion=float(sample.var(axis=0).sum()),
                    batch_norm=batch.tolist(), clip_fraction=float((batch > 5).mean()))
                if group in ("held", "development"):
                    for row, base, norm in zip(selected, baseline, np.linalg.norm(sample, axis=1), strict=True):
                        raw.append({k: row[k] for k in ("job","gs","split","action","checkpoint","sha256","logp_error")}
                            | dict(method=name, label=label, target=row[label], baseline=float(base),
                                   advantage=float(row[label]-base), grad_norm=float(norm)))
            summary[group] = compare
        result[label] = {"offset": offset, "groups": summary}
    return result, raw


def coverage(rows):
    groups = defaultdict(set)
    for row in rows:
        if row["period"] > 1 and not row["no_op"]:
            groups[row["key"]].add(row["action"])
    return dict(nontrivial_state_candidates=len(groups), both_actions=sum(len(x) == 2 for x in groups.values()),
        first_period_forced=sum(r["period"] == 1 for r in rows),
        known_propensity=sum(0 < r["propensity"] < 1 for r in rows),
        KEEP=sum(r["action"] == 0 for r in rows), REDEPLOY=sum(r["action"] == 1 for r in rows),
        identical_layout=sum(r["no_op"] for r in rows),
        B_delta_quantiles=np.quantile([r["B_REDEPLOY"]-r["B_KEEP"] for r in rows if not r["no_op"]],[0,.25,.5,.75,1]).tolist())


def main():
    torch.set_num_threads(1)
    ROOT.mkdir(parents=True, exist_ok=True)
    if (ROOT / "summary.json").exists():
        raise FileExistsError("Preserve existing reported run")
    write(ROOT / "seal.json", {str(p):sha(p) for p in (Path(__file__),
        Path("edge_joint/decision_credit.py"), Path("research/EXP125R3/PROTOCOL.md"))})
    rows, scores, identities = historical_panel()
    models = fit_costs(rows)
    metrics = {}
    keys = ["baseline", "R2_reference_V", "R2_reference_Q", *models]
    for split in ROUNDS:
        part = [r for r in rows if r["split"] == split]
        subsets = dict(all=part, last8=[r for r in part if r["remaining"] <= 8],
            last32=[r for r in part if r["remaining"] <= 32],
            overloaded=[r for r in part if r["pressure"] > 1], backlog=[r for r in part if r["backlog"]])
        subsets.update({f"remaining_{start}_{end}":[r for r in part if start <= r["remaining"] <= end]
                        for start, end in ((1,8),(9,32),(33,80),(81,168))})
        metrics[split] = {key:{name:score_error(subset,key) for name,subset in subsets.items()} for key in keys}
    gradients, gradient_rows = gradient_audit(rows, scores)
    genuine = gradients["old_target"]["groups"]
    gate = dict(prediction=all(metrics[s]["B_"+h]["all"][m] < min(metrics[s][b]["all"][m] for b in
        ("baseline","time_only_"+h)) for s in ("held","external") for h in ("V","Q") for m in ("MAE","RMSE")),
        offline_D=all(genuine[s]["C"]["gradient_second_moment"] < genuine[s]["A"]["gradient_second_moment"]
                     for s in ("held_B","held_C")) and genuine["held"]["C"]["clip_fraction"] <= genuine["held"]["A"]["clip_fraction"],
        T_ranking_verified=False, physical_decisions_verified=False)
    write(ROOT / "models.json", models)
    write(ROOT / "gradient_samples.json", gradient_rows)
    with gzip.open(ROOT / "predictions.jsonl.gz", "wt", encoding="utf8") as stream:
        for row in rows:
            stream.write(json.dumps(row, allow_nan=False) + "\n")
    write(ROOT / "summary.json", dict(new_physical_GS=0, inputs=identities, metrics=metrics,
        D_gradients=gradients, D_matched_count=len(scores), gates=gate, T_coverage=coverage(rows)))
    print(json.dumps(gate))


if __name__ == "__main__":
    main()
