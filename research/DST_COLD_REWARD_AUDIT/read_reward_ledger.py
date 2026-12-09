"""Recompute the stopped cold-start run's reward and inspect its saved weights."""

import hashlib
import json
from collections import defaultdict
from pathlib import Path
from statistics import mean, median

import torch

from edge_joint.paired_layout_timing import FEATURES
from research.D_LEARNED.report import training_windows
from research.S_LEARNED.ranker import FEATURE_NAMES


ROOT = Path("runs/results/DST_cold_v2_4400")
CONTROL = Path("runs/results/DST_cold_v2_validation_4400")
OUTPUT = Path("runs/results/DST_COLD_REWARD_AUDIT/reward_audit.json")
COMPONENTS = ("delay", "holding", "switching")


def read(path):
    return json.loads(path.read_bytes())


def components(row):
    return dict(delay=.01 * row["mean_ms"], holding=row["holding"], switching=row["switching"])


def realized(rows):
    terms = [components(row) for row in rows]
    sums = {key: sum(t[key] for t in terms) for key in COMPONENTS}
    total = sum(sums.values())
    error = max(abs(row["reward"] + sum(t.values())) for row, t in zip(rows, terms, strict=True))
    assert error < 1e-9
    return dict(windows=len(rows), requests=sum(row["requests"] for row in rows),
                average_requests=mean(row["requests"] for row in rows),
                mean_reward=mean(row["reward"] for row in rows),
                mean_cost={k: v / len(rows) for k, v in sums.items()},
                cost_share={k: v / total for k, v in sums.items()},
                mean_initial_install=sum(t["switching"] for row, t in zip(rows, terms, strict=True)
                                         if row["action"] == "BOOTSTRAP") / len(rows),
                mean_later_switching=sum(t["switching"] for row, t in zip(rows, terms, strict=True)
                                         if row["action"] != "BOOTSTRAP") / len(rows),
                severe=sum(r["reward"] <= -20 for r in rows), censored=sum(r["censored"] for r in rows),
                max_reward_residual=error)


def counterfactuals(worker):
    pairs = []
    for cycle in range(7):
        for line in (worker / f"pairs.{cycle}.jsonl").read_bytes().splitlines():
            pair = json.loads(line)
            keep, adopt = (arm["rows"] for arm in pair["arms"])
            assert len(keep) == len(adopt) == 2
            assert [r["trace_sha256"] for r in keep] == [r["trace_sha256"] for r in adopt]
            delta = {key: mean((old[field] - new[field]) * scale for old, new in zip(keep, adopt, strict=True))
                     for key, field, scale in (("delay", "e2e_penalized", 10.),
                                               ("holding", "holding_cost", 1.),
                                               ("switching", "switch_cost", 1.))}
            difference = mean(new["reward_raw"] - old["reward_raw"] for old, new in zip(keep, adopt, strict=True))
            assert abs(sum(delta.values()) - difference) < 1e-9
            penalty_delta = mean(max(0., -20. - old["reward_raw"]) - max(0., -20. - new["reward_raw"])
                                 for old, new in zip(keep, adopt, strict=True))
            pairs.append(dict(cycle=cycle, **delta, fee=delta["holding"] + delta["switching"],
                              raw_gain=difference, risk_gain=difference+penalty_delta,
                              adoption_weighted_risk_gain=pair["probability"]*(difference+penalty_delta),
                              severe_windows=sum(r["reward_raw"] <= -20 for r in keep+adopt)))
    assert len(pairs) == 147
    direct = []
    for line in (worker / "direct_deployment_pairs.jsonl").read_bytes().splitlines():
        r = json.loads(line)
        if r["cycle"] > 6:
            continue
        for key in ("trace", "requests"):
            assert r["plus"][key] == r["minus"][key]
        a, b = r["minus"], r["plus"]
        terms = dict(delay=.01 * (mean(a["penalized_ms"]) - mean(b["penalized_ms"])),
                     holding=mean(a["holding"]) - mean(b["holding"]),
                     switching=mean(a["switching"]) - mean(b["switching"]))
        assert abs(sum(terms.values()) - r["reward_delta"]) < 1e-9
        direct.append(dict(cycle=r["cycle"], **terms, fee=terms["holding"]+terms["switching"],
                           raw_gain=r["reward_delta"], severe_windows=sum(v <= -20 for arm in (a, b)
                                                                         for v in arm["rewards_by_period"])))
    assert len(direct) == 238
    return pairs, direct


def deltas(pairs):
    fields = [key for key in (*COMPONENTS, "fee", "raw_gain", "risk_gain", "adoption_weighted_risk_gain")
              if key in pairs[0]]
    return dict(pairs=len(pairs), mean={k: mean(p[k] for p in pairs) for k in fields},
                mean_abs={k: mean(abs(p[k]) for p in pairs) for k in fields},
                median_abs={k: median(abs(p[k]) for p in pairs) for k in fields},
                fee_larger_than_latency=sum(abs(p["fee"]) > abs(p["delay"]) for p in pairs),
                raw_sign_flips_from_fees=sum((p["raw_gain"] > 1e-10) != (p["delay"] > 1e-10) for p in pairs),
                latency_positive_but_raw_nonpositive=sum(p["delay"] > 1e-10 and p["raw_gain"] <= 1e-10 for p in pairs),
                raw_positive_without_latency_gain=sum(p["delay"] <= 1e-10 and p["raw_gain"] > 1e-10 for p in pairs),
                raw_positive=sum(p["raw_gain"] > 1e-10 for p in pairs),
                severe_branch_windows=sum(p.get("severe_windows", 0) for p in pairs))


def weights(item):
    path = Path(item["last_pt"])
    with path.open("rb") as stream:
        assert hashlib.file_digest(stream, "sha256").hexdigest() == item["sha256"]
    state = torch.load(path, map_location="cpu", weights_only=False)
    assert state["seed"] == item["seed"] and state["checkpoint_gs"] == item["resume_gs"] == 2384
    state = state["state"]
    timing = state["t"]
    net = timing["online"]
    coefficients = net["correction"].tolist()
    scales = net["paired_layout_scales"].tolist()
    return dict(seed=item["seed"], sha256=item["sha256"], T_system_credit=timing["system_credit"],
                T_native_prefix_scales=timing["meta"]["scales"],
                T_coefficient=dict(zip(FEATURES, coefficients, strict=True)),
                T_feature_scale=dict(zip(FEATURES, scales, strict=True)),
                T_unscaled_feature_coefficient={f: c / s for f, c, s in zip(FEATURES, coefficients, scales, strict=True)},
                S_linear=dict(zip(FEATURE_NAMES, state["s"]["online"]["linear.weight"][0].tolist(), strict=True)),
                model_shapes={k: {name: list(tensor.shape) for name, tensor in model.items()}
                              for k, model in (("D", state["d"]), ("S", state["s"]["online"]), ("T", net))})


def main():
    torch.set_num_threads(1)
    reg = read(CONTROL / "registration.json")
    config = read(Path("configs/experiment.json"))["cost_model"]
    assert config["delay_weight"] == 10.0
    stop = read(CONTROL / "checkpoints_at_user_stop.json")
    rows, timing_pairs, direct_pairs, checkpoints = [], [], [], []
    by_seed, by_phase = {}, defaultdict(list)
    for item in stop["seeds"]:
        seed = item["seed"]
        run = training_windows(ROOT, seed, item["resume_gs"])
        by_seed[seed] = realized(run)
        rows.extend(run)
        for r in run:
            by_phase[r["phase"]].append(r)
        pair, direct = counterfactuals(ROOT / "training/workers/paired" / str(seed))
        timing_pairs.extend(pair)
        direct_pairs.extend(direct)
        checkpoints.append(weights(item))
    ranges = ((1, 32), (33, 64), (65, 96), (97, 368), (369, 704), (1713, 2384))
    output = dict(source=reg["source"], registered_target_gs=reg["windows_per_seed"], common_endpoint_gs=2384,
                  cost_model=config, total_realized=realized(rows), by_seed=by_seed,
                  by_phase={k: realized(v) for k, v in by_phase.items()},
                  by_gs_range={f"{a}-{b}": realized([r for r in rows if a <= r["training_gs"] <= b]) for a, b in ranges},
                  timing_counterfactuals=deltas(timing_pairs),
                  timing_cycles_5_6=deltas([p for p in timing_pairs if p["cycle"] >= 5]),
                  D_directional_counterfactuals=deltas(direct_pairs),
                  D_directional_cycles_5_6=deltas([p for p in direct_pairs if p["cycle"] >= 5]),
                  checkpoints=checkpoints, physical_gs_added=0, optimizer_steps_added=0)
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT.write_text(json.dumps(output, indent=2) + "\n", encoding="utf-8")
    for key in ("total_realized", "by_phase", "by_gs_range", "timing_counterfactuals", "timing_cycles_5_6",
                "D_directional_counterfactuals", "D_directional_cycles_5_6"):
        print(key, json.dumps(output[key]))
    for row in checkpoints:
        print(row["seed"], row["T_system_credit"], row["T_coefficient"])


if __name__ == "__main__":
    main()
