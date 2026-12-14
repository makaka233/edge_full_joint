"""Read-only paired comparisons. Never load a checkpoint or start a simulator."""
import argparse
import csv
from hashlib import sha256
from io import StringIO
from itertools import product
import json
import math
from pathlib import Path
import re

from simulation.native.paths import RESULTS
from simulation.native.inputs import ENVIRONMENT

PACKAGE = Path(__file__).parent / "exp116_frozen"
SCHEMES = {
    "P1": "分阶段部署 D、学习调度 S、自主时机 T",
    "P2": "整服务聚合，独立训练的部署与调度，每 2 小时部署",
    "P3": "P1 的 D 和 T，确定性阶段调度",
    "P4": "SAA/GASS 静态布局，P1 的 S",
    "P5": "P1 的 D 和 S，每 2 小时部署",
}
LEVELS = json.loads((PACKAGE / "levels.json").read_bytes())
SEEDS = json.loads((PACKAGE / "budget.json").read_bytes())["physical_seeds"]
# S3 fixes the user count even at 3500. Other default levels share S1.1.0.
WORLDS = {f"{axis}.{value}" for axis, cfg in LEVELS.items() for value in cfg["levels"]
          if axis in ("S1", "S3") or value != cfg["baseline"]}


def catalog():
    print("EXP116 五方案及八类场景，S5 分 RAM 和 SSD 两项")
    for label, name in SCHEMES.items():
        print(label, name)
    for axis, cfg in LEVELS.items():
        print(axis, cfg["name"], cfg["levels"])
    print("支持历史 168 GS 五方案 CSV 和原生 7200 秒单窗 D/S 评价 JSON 分别核对。")
    print("本入口只读汇总，不运行训练或物理仿真。原生单窗不含 T 的评价。")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def paired(key, arms, reference):
    base = arms[reference]
    return dict(**key, reference=reference, arms=arms,
                delta_vs_reference={name: {k: values[k] - base[k] for k in base}
                                    for name, values in arms.items() if name != reference})


def native(rows):
    """Pair a complete early/late D x S cross for each independent UserPlan."""
    require(isinstance(rows, list) and rows, "Expected a nonempty evaluation array")
    groups, plans, layouts = {}, {}, {}
    rate = rows[0]["traffic_scale"]
    fields = ("completed", "timed_out", "e2e_penalized_ms", "raw_reward", "holding_cost", "replicas")
    for row in rows:
        seed, plan, n = row["eval_plan_seed"], row["original_plan_identity"], row["arrived"]
        d, s, check = row["d"], row["s"], row["physical_verify"]
        require(type(seed) is int and seed >= 0 and re.fullmatch("[0-9a-f]{64}", plan)
                and plans.setdefault(seed, (plan, n)) == (plan, n), "Demand plan or count mismatch")
        require(row["model"] == "frozen_native_P7_resource_Q" and row["physical_seconds"] == 7200
                and type(row["traffic_scale"]) in (int, float) and 0 < row["traffic_scale"] == rate <= 1
                and type(check["code"]) is int and check["code"] == 0 and 0 <= check["conservation_error"] <= 1e-6
                and 0 <= check["capacity_error"] <= 1e-8, "Different or unverified native protocol")
        require(all(type(row[k]) is int and row[k] >= 0 for k in ("arrived", "completed", "timed_out", "replicas"))
                and 0 < n == row["completed"] + row["timed_out"] and 28 <= row["replicas"] <= 896,
                "Invalid native counts")
        ms, cost, reward = row["e2e_penalized_ms"], row["holding_cost"], row["raw_reward"]
        limit = 1000 * ENVIRONMENT["deadline_seconds"]
        require(not row["timed_out"] or row.get("delay_metric") == "elapsed_to_completion_or_cancellation",
                "Unknown or historical cancellation scoring")
        require(all(type(x) in (int, float) and math.isfinite(x) for x in (ms, cost, reward))
                and limit * row["timed_out"] / n - 1e-5 <= ms <= limit + 1e-5
                and ms >= 0 and cost >= 0 and math.isclose(reward, -.01*ms - cost, abs_tol=1e-9),
                "Invalid native delay, fee or reward")
        layout = row["replicas"], cost
        require(layouts.setdefault(d, layout) == layout, "Frozen D deployment changed across comparisons")
        group = groups.setdefault(seed, {})
        require(d in ("early", "late") and s in ("early", "late") and (d, s) not in group, "Duplicate or invalid D/S")
        group[d, s] = {k: row[k] for k in fields}

    arms = set(next(iter(groups.values())))
    expected = set(product({d for d, s in arms}, {s for d, s in arms}))
    require(len(expected) >= 2 and all(set(g) == expected for g in groups.values()), "Incomplete D/S cross")
    labels = {arm: "D_" + arm[0] + "_S_" + arm[1] for arm in sorted(arms)}
    pairs = [paired(dict(seed=k, plan=plans[k][0], arrived=plans[k][1], traffic_scale=rate),
                    {name: groups[k][a] for a, name in labels.items()}, labels[min(arms)]) for k in sorted(groups)]
    return dict(protocol="native7200_one_GS", groups=pairs,
                scope="同计划、种子、倍率和请求数。文件不含请求指纹及权重身份，不能验证逐请求配对或 T 的贡献。")


def registration(folder):
    """Read only the final registration when the original jobs accompany the CSV."""
    for filename in ("registration.resume02.json", "registration.r02.json", "registration.json"):
        path = folder / filename
        if path.is_file():
            plan = json.loads(path.read_bytes())
            require(plan["periods"] == 168 and plan["training_GS"] == 0, "Incorrect EXP116 registration")
            return plan
    require(not (folder / "jobs").exists(), "Missing EXP116 registration for jobs")
    return None


def verify_receipt(folder, plan, name, seed, scheme, metrics):
    revision = plan.get("rerun", {}).get(name, "")
    require(re.fullmatch("[a-zA-Z0-9_-]*", revision), "Invalid rerun folder")
    receipt = json.loads((folder / "jobs" / revision / name / "receipt.json").read_bytes())
    model = plan["models"][str(seed)]["P2" if scheme == "P2" else "P1"]
    job = plan["jobs"][name]
    require(receipt["status"] == "complete" and receipt["physical_GS"] == 168 and receipt["gradients"] == 0
            and receipt["model"] == model and (job["seed"], job["scheme"]) == (seed, scheme)
            and name == f"{job['environment']}.{seed}.{scheme}" and all(receipt[k] == v for k, v in job.items())
            and all(receipt["metrics"][k] == v for k, v in metrics.items())
            and re.fullmatch("[0-9a-f]{64}", receipt["request_sha256"]), f"Receipt mismatch for {name}")
    calls = receipt["network_calls"]
    require(calls["D"] == (0 if scheme == "P4" else 168)
            and calls["T"] == (167 if scheme in ("P1", "P3") else 0)
            and (calls["S"] == 0 if scheme == "P3" else calls["S"] > 0), f"Scheme mismatch for {name}")
    return receipt["request_sha256"]


def historical(text, folder):
    counts = ("requests", "censored", "dropped", "severe", "terminal", "changes")
    values = ("task_e2e", "task_penalized", "p99", "reward", "holding", "initial", "switch", "total")
    fields = {"job", "status", "environment", "seed", "scheme", *counts, *values}
    rows = csv.DictReader(StringIO(text))
    require(rows.fieldnames and len(rows.fieldnames) == len(fields) and set(rows.fieldnames) == fields,
            "Unexpected EXP116 CSV header")
    plan = registration(folder)
    groups, demand = {}, {}
    for row in rows:
        env, seed, scheme = row["environment"], int(row["seed"]), row["scheme"]
        key, name = (env, seed), row["job"]
        require(None not in row and env in WORLDS and seed in SEEDS and scheme in SCHEMES
                and name == f"{env}.{seed}.{scheme}" and row["status"] == "complete", "Unknown or unfinished job")
        group = groups.setdefault(key, {})
        require(scheme not in group, f"Duplicate job {name}")
        m = {k: float(row[k]) for k in values}
        m.update({k: int(row[k]) for k in counts})
        require(all(math.isfinite(x) and (x <= 0 if k == "reward" else x >= 0) for k, x in m.items())
                and m["requests"] > 0 and max(m["terminal"], m["censored"], m["dropped"]) <= m["requests"]
                and m["severe"] <= 168 and m["changes"] <= 167
                and math.isclose(m["total"], m["initial"] + m["switch"] + m["holding"], abs_tol=1e-9),
                f"Invalid metrics for {name}")
        stamp = verify_receipt(folder, plan, name, seed, scheme, m) if plan else None
        identity = (m["requests"], stamp)
        require(demand.setdefault(key, identity) == identity, f"Request mismatch for {name}")
        group[scheme] = m
    require(set(groups) == set(product(WORLDS, SEEDS)) and all(g.keys() == SCHEMES.keys() for g in groups.values()),
            "Expected both seeds and all five schemes in each registered environment")
    pairs = [paired(dict(environment=k[0], seed=k[1], request_sha256=demand[k][1]), groups[k], "P1")
             for k in sorted(groups)]
    return dict(protocol="EXP116_frozen_168_GS", groups=pairs, schemes=SCHEMES,
                units="task_e2e、task_penalized、p99 为秒，reward 为逐期均值，费用为全程累计。",
                scope=("已核对登记、原回执和组内请求指纹，未重放物理轨迹。" if plan else
                       "仅按原 CSV 环境、种子和请求数汇总。无原回执，无法验证权重来源及逐请求身份。"))


def compare(source):
    raw = source.read_bytes()
    ext = source.suffix.lower()
    require(ext in (".json", ".csv"), "Expected a native JSON or EXP116 CSV")
    result = native(json.loads(raw)) if ext == ".json" else historical(raw.decode("utf-8-sig"), source.parent)
    return dict(input_sha256=sha256(raw).hexdigest(), **result)


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--input", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.input is None and args.output is None:
        catalog()
        return
    if args.input is None or args.output is None:
        parser.error("Provide both --input and --output")
    out = args.output.resolve()
    if out.suffix.lower() != ".json" or not out.is_relative_to(RESULTS.resolve()):
        parser.error("Use a new .json file under runs/results/")
    try:
        result = compare(args.input)
        payload = json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False)
        out.parent.mkdir(parents=True, exist_ok=True)
        with out.open("x", encoding="utf8") as stream:
            stream.write(payload + "\n")
    except (OSError, ValueError, TypeError, KeyError, OverflowError) as exc:
        parser.error(str(exc))
    print(result["protocol"], len(result["groups"]), "groups", out)


if __name__ == "__main__":
    main()
