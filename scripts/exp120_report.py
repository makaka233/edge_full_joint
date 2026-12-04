"""Render EXP120 evidence from saved receipts without starting physical work."""
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
import numpy as np

from edge_joint import runtime as core


ROOT = Path("runs/results/EXP120")
HANDOFF = Path("research/EXP120/AI_RESEARCH_REVIEW.md")
ARMS = ("A0", "A1", "A2")
COLORS = dict(zip(ARMS, ("#4f6279", "#a65125", "#087c78")))
HORIZONS = (1, 4, 12)
SCORE_FIELDS = (
    "reward_sum", "task_e2e", "task_penalized", "p99", "holding", "initial", "switch",
    "total", "changes", "censored", "dropped", "severe", "terminal", "cpu_peak",
)


def load_if_present(path):
    return core.read(path) if path.is_file() else None


def save_figure(root, name, figure):
    path = root / name
    figure.savefig(path, dpi=155)
    plt.close(figure)
    return path


def phase_of(record):
    phase = record["phase"]
    return "holdout" if phase == "test" else phase


def case_name(record):
    case = record["case"]
    return str(case["id"]) if isinstance(case, dict) else str(case)


def checkpoint_step(record):
    return record.get("checkpoint_gs", record.get("training_gs"))


def rows_and_axis(record, training_axis):
    rows = record["rows"]
    case = record["case"]
    offset = 0
    if training_axis:
        step = checkpoint_step(record)
        prior_gs = max(0, step - record.get("physical_gs", len(rows))) if step is not None else 0
        offset = case.get("training_start", prior_gs) if isinstance(case, dict) else prior_gs
    return rows, [offset + row["period"] for row in rows]


def cpu_backlog(row):
    pending = row.get("cpu_pending", row.get("cpu_backlog"))
    if pending is not None:
        return pending
    resources = row.get("cpu")
    return sum(item["work_pending"] for item in resources) if resources is not None else None


def completed_e2e(row):
    if "true_completed" in row:
        count = row["true_completed"]
        return row["true_completed_sum"] / count if count else None
    return row.get("e2e_completed")


def replica_count(row):
    replicas = row.get("active_replicas")
    return sum(replicas) if isinstance(replicas, list) else replicas


def total_cost(row):
    return row["holding_cost"] + row["switch_cost"]


def scaled(values, factor=1):
    return np.array([np.nan if value is None else factor * value for value in values])


def load_receipts(root):
    records = []
    problems = []
    for file in sorted(root.glob("**/compact/*.json")):
        try:
            record = core.read(file)
            phase = phase_of(record)
            if phase not in {"train", "validation", "holdout", "smoke"}:
                raise ValueError(f"unknown receipt phase {phase!r}")
            allowed_arms = (*ARMS, "shared") if phase == "validation" else ARMS
            if record["arm"] not in allowed_arms or not record["rows"]:
                raise ValueError("receipt must contain an EXP120 arm and physical rows")
            case_name(record)
            record["source_relative"] = file.relative_to(root).as_posix()
            records.append(record)
        except (KeyError, TypeError, ValueError) as exc:
            problems.append({"path": file.relative_to(root).as_posix(), "error": str(exc)})
    probes = [core.read(f) for f in sorted(root.glob("probes/*/result.json"))]
    return records, probes, problems


def chart_physical(root, records, name, fields, training_axis, title):
    if not records:
        return None
    key = ((lambda r: (r["seed"],)) if training_axis
           else (lambda r: (r["seed"], case_name(r), checkpoint_step(r))))
    panels = defaultdict(list)
    for record in records:
        panels[key(record)].append(record)
    shape = (len(panels), len(fields))
    figure, axes = plt.subplots(*shape, squeeze=False, figsize=(5.3 * shape[1], 2.75 * shape[0]),
                               layout="constrained")
    for row_axes, (panel, group) in zip(axes, sorted(panels.items()), strict=True):
        for ax, (label, getter, factor) in zip(row_axes, fields, strict=True):
            shown = set()
            for record in sorted(group, key=lambda r: (r["arm"], case_name(r))):
                rows, steps = rows_and_axis(record, training_axis)
                arm = record["arm"]
                ax.plot(steps, scaled([getter(r) for r in rows], factor), ".-", color=COLORS[arm],
                        label=arm if arm not in shown else None, lw=.8, ms=2.2)
                shown.add(arm)
            label_parts = " · ".join(str(x) for x in panel if x is not None)
            ax.set(title=label_parts, ylabel=label, xlabel="Training GS" if training_axis else "Held-out world GS")
            ax.grid(alpha=.23)
        row_axes[0].legend(loc="best", ncol=len(shown), frameon=False)
    figure.suptitle(title)
    return save_figure(root, name, figure)


def chart_validation(root, records):
    by_series = defaultdict(list)
    for r in records:
        step = checkpoint_step(r)
        if step is not None:
            by_series[r["seed"], case_name(r), r["arm"]].append(r)
    if not by_series:
        return None
    panels = sorted({(key[0], key[1]) for key in by_series})
    figure, axes = plt.subplots(len(panels), 4, figsize=(16, 3.2 * len(panels)), squeeze=False,
                               layout="constrained")
    for row_axes, (seed, case) in zip(axes, panels, strict=True):
        for ax, (key, label, factor) in zip(row_axes, (
            ("reward_sum", "Raw reward sum", 1), ("task_e2e", "Completed E2E (ms)", 1_000),
            ("task_penalized", "Penalized E2E (ms)", 1_000), ("total", "Deployment cost", 1),
        ), strict=True):
            shared = by_series[seed, case, "shared"]
            for arm in ARMS:
                actual = by_series[seed, case, arm]
                if actual:
                    series = sorted([*shared, *actual], key=checkpoint_step)
                    ax.plot([checkpoint_step(r) for r in series], scaled([r["metrics"].get(key) for r in series], factor),
                            "o-", lw=1.2, ms=4, color=COLORS[arm], label=arm)
            if shared:
                ax.scatter([checkpoint_step(r) for r in shared], scaled([r["metrics"].get(key) for r in shared], factor),
                           color="#222222", s=20, zorder=5, label="Shared initialization")
            ax.set(title=f"{seed} · {case}", ylabel=label, xlabel="Checkpoint training GS")
            ax.grid(alpha=.22)
        row_axes[0].legend(ncol=3, frameon=False)
    figure.suptitle("Fixed validation trajectories by checkpoint")
    return save_figure(root, "02_fixed_validation_checkpoints.png", figure)


def update_rows(record):
    changes = record.get("changes") or {}
    entries = changes if isinstance(changes, list) else [changes]
    return [item for item in entries if item.get("d_gradient") is not None]


def chart_gradients(root, records):
    panels = defaultdict(list)
    for record in records:
        for item in update_rows(record):
            panels[record["seed"], record["arm"]].append(item)
    if not panels:
        return None
    seeds = sorted({key[0] for key in panels})
    figure, axes = plt.subplots(len(seeds), 3, figsize=(12.5, 3.2 * len(seeds)), squeeze=False,
                               layout="constrained")
    fields = (("d_gradient", "D gradient norm before clip"), ("d_gradient_after_clip", "D gradient norm after clip"),
              ("baseline_mae", "Value baseline absolute error"))
    for row_axes, seed in zip(axes, seeds, strict=True):
        for ax, (key, label) in zip(row_axes, fields, strict=True):
            for arm in ARMS:
                entries = panels[seed, arm]
                if entries:
                    steps = [item.get("d_updates", index + 1) for index, item in enumerate(entries)]
                    ax.plot(steps, scaled([item.get(key) for item in entries]), "o-", lw=.95, ms=3,
                            color=COLORS[arm], label=arm)
            ax.set(title=str(seed), xlabel="Completed D update", ylabel=label)
            ax.grid(alpha=.22)
        row_axes[0].legend(ncol=3, frameon=False)
    figure.suptitle("Actual D optimizer evidence")
    return save_figure(root, "04_D_updates.png", figure)


def chart_probe_horizons(root, probes):
    if not probes:
        return None
    fields = (("reward_sum", "Raw reward sum", 1), ("task_e2e", "Completed E2E (ms)", 1_000),
              ("p99", "P99 (ms)", 1_000), ("total", "Deployment cost", 1))
    figure, axes = plt.subplots(2, 2, figsize=(11.2, 7.2), layout="constrained")
    for ax, (key, title, factor) in zip(axes.flat, fields, strict=True):
        for probe in probes:
            mean, sample = (probe["arms"][k]["horizons"] for k in ("mean", "sample"))
            deltas = [
                sample[str(h)][key] - mean[str(h)][key]
                if sample[str(h)].get(key) is not None and mean[str(h)].get(key) is not None else None
                for h in HORIZONS
            ]
            ax.plot(HORIZONS, scaled(deltas, factor), "o-", lw=1, ms=4, label=probe["name"])
        ax.axhline(0, color="#777777", lw=.7)
        ax.set(xticks=HORIZONS, xlabel="Held GS", ylabel=title)
        ax.grid(alpha=.22)
    axes[0, 0].legend(ncol=2, frameon=False)
    figure.suptitle("Same-state layout outcomes, sampled minus mean")
    return save_figure(root, "06_probe_1_4_12_GS.png", figure)


def chart_probe_matrices(root, probes):
    if not probes:
        return None
    figure, axes = plt.subplots(2, 2, figsize=(12.7, 7.3), layout="constrained")
    names = [r["name"] for r in probes]
    points = range(len(probes))
    axes[0, 0].bar(points, [r["hamming"] for r in probes], color="#4f6279", label="Hamming")
    ax2 = axes[0, 0].twinx()
    ax2.plot(points, [r["replica_difference"] for r in probes], "o-", color="#a65125", label="Replica difference")
    axes[0, 0].set(xticks=points, xticklabels=names, ylabel="Changed matrix entries")
    axes[0, 0].tick_params(axis="x", rotation=20)
    ax2.set_ylabel("Sampled − mean replicas")
    for ax, field, label, xlabel in (
        (axes[0, 1], "stage_replica_difference", "Replicas", "Stage"),
        (axes[1, 0], "node_ram_difference", "RAM", "Node"),
        (axes[1, 1], "node_ssd_difference", "SSD", "Node"),
    ):
        values = np.array([r[field] for r in probes])
        limit = max(float(np.abs(values).max()), 1e-9)
        image = ax.imshow(values, aspect="auto", cmap="coolwarm", vmin=-limit, vmax=limit)
        ax.set(yticks=points, yticklabels=names, xlabel=xlabel)
        figure.colorbar(image, ax=ax, label=f"Sampled − mean {label}")
    figure.suptitle("Sampled versus mean legal placement matrices")
    return save_figure(root, "07_probe_layout_differences.png", figure)


def raw_figures(root, records, probes):
    training = [r for r in records if phase_of(r) == "train"]
    validation = [r for r in records if phase_of(r) == "validation"]
    holdout = [r for r in records if phase_of(r) == "holdout"]
    get = lambda key: lambda row: row.get(key)
    paths = [
        chart_physical(root, training, "01_training_reward_raw.png",
                       [("Original reward", get("reward_raw"), 1)], True, "Training reward by physical GS"),
        chart_validation(root, validation),
        chart_physical(root, training, "03_training_E2E_raw.png",
                       [("Completed E2E (ms)", completed_e2e, 1_000), ("Penalized E2E (ms)", get("e2e_penalized"), 1_000)],
                       True, "Training request latency by physical GS"),
        chart_gradients(root, training),
        chart_physical(root, training, "05_training_replicas_cost_raw.png",
                       [("Active replicas", replica_count, 1), ("Holding cost", get("holding_cost"), 1),
                        ("Total deployment cost", total_cost, 1)], True, "Training placement and cost by physical GS"),
        chart_probe_horizons(root, probes),
        chart_probe_matrices(root, probes),
        chart_physical(root, training, "08_training_tail_risk_cpu_raw.png",
                       [("P99 (ms)", get("p99"), 1_000), ("Censored requests", get("censored"), 1),
                        ("Severe reward window", lambda row: int(row["reward_raw"] <= -20), 1),
                        ("CPU pending work", cpu_backlog, 1)], True, "Training tails and queue accumulation"),
        chart_physical(root, holdout, "09_holdout_reward_E2E_cost_raw.png",
                       [("Original reward", get("reward_raw"), 1), ("Completed E2E (ms)", completed_e2e, 1_000),
                        ("Penalized E2E (ms)", get("e2e_penalized"), 1_000), ("Deployment cost", total_cost, 1)],
                       False, "Independent demand worlds, complete physical series"),
        chart_physical(root, holdout, "10_holdout_tail_risk_cpu_raw.png",
                       [("P99 (ms)", get("p99"), 1_000), ("Censored requests", get("censored"), 1),
                        ("Severe reward window", lambda row: int(row["reward_raw"] <= -20), 1),
                        ("CPU pending work", cpu_backlog, 1)], False, "Independent test tails and queue accumulation"),
    ]
    return [p for p in paths if p is not None]


def score_difference(candidate, comparator):
    return {key: (candidate[key] - comparator[key]
                  if candidate.get(key) is not None and comparator.get(key) is not None else None)
            for key in SCORE_FIELDS}


def paired_evidence(records):
    groups = defaultdict(dict)
    for r in records:
        if phase_of(r) != "holdout":
            continue
        key = r["seed"], case_name(r), checkpoint_step(r)
        if r["arm"] in groups[key]:
            raise ValueError(f"multiple holdout receipts for condition {key!r}")
        groups[key][r["arm"]] = r
    pairs = []
    for (seed, case, step), arms in sorted(groups.items()):
        identities = [r.get("request_identity") for r in arms.values()]
        paired = set(arms) == set(ARMS) and None not in identities and len(set(identities)) == 1
        comparisons = {}
        if paired:
            for baseline in ("A0", "A1"):
                comparisons[baseline] = score_difference(arms["A2"]["metrics"], arms[baseline]["metrics"])
        pairs.append(dict(seed=seed, case=case, checkpoint_gs=step, paired=paired, arms=sorted(arms),
                          request_identity=identities[0] if paired else None, A2_minus=comparisons))
    return pairs


def training_pair_checks(records):
    groups = defaultdict(dict)
    for r in records:
        if phase_of(r) == "train":
            groups[r["seed"], case_name(r)][r["arm"]] = r
    pairs = []
    for (seed, case), arms in sorted(groups.items()):
        if set(arms) != set(ARMS):
            continue
        requests = [r.get("request_identity") for r in arms.values()]
        sizes = [r.get("physical_gs", len(r["rows"])) for r in arms.values()]
        updates = [r["updates"]["D"] for r in arms.values()]
        frozen = all(r["updates"]["S"] == r["updates"]["T"] == 0 for r in arms.values())
        initial = all(not isinstance(r["case"], dict) or r["case"].get("training_start", 0) == 0 for r in arms.values())
        init_hashes = [r.get("before", {}).get("D") for r in arms.values()]
        init_matched = (None not in init_hashes and len(set(init_hashes)) == 1) if initial else None
        d_samples = {arm: sum(row.get("d_sample") is True for row in r["rows"]) for arm, r in arms.items()}
        counts_match = all(d_samples[arm] == r.get("changes", {}).get("d_samples") for arm, r in arms.items())
        pairs.append(dict(seed=seed, case=case, request_identity_match=None not in requests and len(set(requests)) == 1,
                          matched_budget=len(set(sizes)) == 1, matched_d_updates=len(set(updates)) == 1,
                          common_initial_d=init_matched, s_t_frozen=frozen, sample_ledger_match=counts_match, d_samples=d_samples))
    return pairs


def stability_status(pairs, complete):
    if not complete or not pairs or any(not pair["paired"] for pair in pairs):
        return "待定", "独立评价、请求配对或运行完整性尚未全部确认。"
    comparisons = [diff for pair in pairs for diff in pair["A2_minus"].values()]
    lower = ("task_e2e", "task_penalized")
    safe = ("p99", "censored", "dropped", "severe", "terminal")
    strict = all(d["reward_sum"] is not None and d["reward_sum"] > 0
                 and all(d[key] is not None and d[key] < 0 for key in lower) for d in comparisons)
    risks = all(all(d[key] is not None and d[key] <= 0 for key in safe) for d in comparisons)
    costs = all(d["total"] is not None and d["total"] <= 0 for d in comparisons)
    if strict and risks and costs:
        return "建议进入单独的联合验证", "A2 在全部匹配独立条件中同时提高原始 Reward、降低完成及惩罚 E2E，费用与记录到的尾部风险均未增大。"
    if strict and risks:
        return "A2 在配对条件中改善 Reward 和时延，存在费用权衡", "A2 的 E2E 与 Reward 方向一致，部分条件需支付更多部署费用。是否值得进入联合验证取决于这项权衡。"
    return "未显示足以晋级的稳定优势", "至少一个种子、需求条件或指标呈现持平、退化或代价权衡，见逐条配对差异。"


def field_text(value, factor=1, digits=3):
    return "—" if value is None else f"{value * factor:,.{digits}f}"


def table(headings, rows):
    return [
        "| " + " | ".join(headings) + " |",
        "| " + " | ".join("---" for _ in headings) + " |",
        *("| " + " | ".join(map(str, row)) + " |" for row in rows),
    ]


def observed_score(record, fields):
    metrics = record["metrics"]
    return [field_text(metrics.get(key), factor, digits) for key, factor, digits in fields]


def render_handoff(plan, evidence, records, probes):
    status, reason = stability_status(evidence["holdout_pairs"], evidence["complete"])
    phase_names = {"train": "训练", "validation": "固定验证", "holdout": "独立评价", "smoke": "烟测"}
    budgets = evidence["physical_gs_in_receipts"]
    source_commit = plan.get("source_commit", plan.get("commit"))
    lines = [
        "# EXP120 Agent-D 长期持有信用与采样一致性",
        "", f"**{status}。** {reason}", "",
        "训练使用冻结的成熟 S，时机由预登记日程控制。每个持有段只采样一张原解码器生成的合法矩阵。",
        "正式联合系统仍需另行验证自主 T 与持续学习 S。",
        "", "## 运行与保护", "",
        f"- 实验提交 {f'`{source_commit}`' if source_commit else '见协议'}，独立分支 `research/exp120-deployment-credit`。",
        "- 原始运行证据和模型位于 `runs/results/EXP120/`。",
        f"- 成熟 S 来源 `{plan.get('source_checkpoint', '见协议')}`，SHA256 "
        f"`{plan.get('source_sha256', '见协议')}`。",
        f"- 回执已确认 {sum(budgets.values())} 个物理 GS。"
        + " ".join(f"{phase_names.get(phase, phase)} {gs} GS。" for phase, gs in budgets.items()),
        f"- 工程失败或无法读取的回执共 {len(evidence['problems'])} 处。逐项见轻量证据。",
        "- [协议](../../runs/results/EXP120/protocol.json) · "
        "[轻量证据](../../runs/results/EXP120/lightweight_evidence.json)",
    ]
    protection = evidence["protection_after"]
    if protection:
        verified = protection.get("verified", protection.get("passed"))
        lines += [f"- 历史保护 SHA256 后验核验状态 {verified}。",
                  "- [后验保护核验](../../runs/results/EXP120/protection_after.json)"]
    else:
        lines += ["- 历史保护 SHA256 后验回执尚未写入。"]
    missing = evidence["missing_outputs"]
    if missing:
        lines += ["", f"已登记而尚未看到的回执有 {len(missing)} 个。"]
    lines += [
        "", "## 持有日程与回报口径", "",
        "A0 每 1 GS 采样一张部署矩阵，A1 每 4 GS 采样，A2 依预登记的 1、4、12 GS 日程采样。",
        "日程在 D 采样前确定。KEEP 继续推进原物理队列且没有 D 采样。"
        "每次真实采样累加实际经过的持有奖励和之后的收益，延迟结算在原截止期限后入账。",
        "若 $c_t$ 是当期部署费用、$q_t$ 是当期到达请求的原始惩罚时延费用，信用释放序列从 $-c_t$ 出发。"
        "上期的 $q_{t-1}$ 在本期减去 $q_{t-1}/\\gamma$，真实终点再减去最后一批 $q_t$。"
        "按各实际 GS 折扣后，释放序列与原始 Reward 的整世界总和相同。"
        "完整世界结束后，按每个实际 D 采样点计算回报，包含段后连续物理状态的后继影响。",
        "", "同一测试种子的 A0、A1、A2 使用匹配需求。两个训练种子各对应一个新测试种子"
        "（20261211 对应 20261221，20261212 对应 20261222），每对分别进行正常与热点轨迹评价。"
        "本轮的物理预算支持这两对训练与测试种子，不能单独估计训练种子和测试种子的交互影响。",
        "固定验证使用同一轨迹的初始及中间检查点。独立测试使用预先固定的 GS336 检查点。",
        f"共同评价日程为 {plan.get('evaluation_rule', '见协议')}。",
    ]
    train = [r for r in records if phase_of(r) == "train"]
    if train:
        groups = defaultdict(list)
        for r in train:
            groups[r["seed"], r["arm"]].append(r)
        rows = []
        for (seed, arm), worlds in sorted(groups.items()):
            updates = [u for r in worlds for u in update_rows(r)]
            samples = sum(sum(row.get("d_sample") is True for row in r["rows"]) for r in worlds)
            d_count = sum(r.get("updates", {}).get("D", 0) for r in worlds)
            observed_changes = sum(r["metrics"]["changes"] for r in worlds if r["metrics"].get("changes") is not None)
            seconds = sum(r.get("seconds", 0) for r in worlds)
            gradient = [u["d_gradient"] for u in updates]
            error = [u["baseline_mae"] for u in updates if u.get("baseline_mae") is not None]
            weight_deltas = [u["d_change"] for u in updates if u.get("d_change") is not None]
            minima = [r["metrics"]["worst_reward"] for r in worlds if r["metrics"].get("worst_reward") is not None]
            scores = [r["metrics"].get("reward_sum") for r in worlds]
            rows.append([seed, arm, sum(len(r["rows"]) for r in worlds), samples, d_count,
                         observed_changes, field_text(seconds, digits=1),
                         field_text(max(gradient, default=None)), field_text(max(error, default=None)),
                         field_text(min(weight_deltas, default=None), digits=6),
                         field_text(min(minima, default=None)), " / ".join(field_text(score) for score in scores)])
        lines += ["", "## 真实物理训练", "",
                  *table(("训练种子", "组", "物理 GS", "D 采样", "D 更新", "实际布局变化", "耗时合计 (s)", "梯度范数最大值",
                          "基线 MAE 最大值", "D 更新最小参数变化", "最差单步 Reward", "各独立训练世界 Reward 总和"), rows),
                  "", "训练图逐 GS 呈现原始分数，各自连续训练世界独立成段。有效动作数按真实持有段起点计。"]
        pair_checks = evidence["training_pairs"]
        if pair_checks:
            lines += ["", *table(("种子", "训练世界", "请求同源", "GS 匹配", "D 更新匹配",
                                  "初始 D 相同", "冻结 S / T", "实际采样对账"),
                                 [[p["seed"], p["case"], p["request_identity_match"], p["matched_budget"],
                                   p["matched_d_updates"], p["common_initial_d"], p["s_t_frozen"],
                                   p["sample_ledger_match"]] for p in pair_checks])]
    for phase in ("validation", "holdout"):
        subset = [r for r in records if phase_of(r) == phase]
        if not subset:
            continue
        labels = ("Reward", "完成 E2E (ms)", "惩罚 E2E (ms)", "P99 (ms)", "持有费", "初装费", "切换费", "总费用",
                  "实变", "截尾", "丢弃", "严重负峰", "期末残留", "CPU 峰值")
        scales = (1, 1_000, 1_000, 1_000, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1)
        digits = (3, 2, 2, 2, 6, 6, 6, 6, 0, 0, 0, 0, 0, 3)
        criteria = list(zip(SCORE_FIELDS, scales, digits, strict=True))
        rows = [[r["seed"], r["arm"], case_name(r), checkpoint_step(r), *observed_score(r, criteria)]
                for r in sorted(subset, key=lambda r: (r["seed"], case_name(r), checkpoint_step(r) or 0, r["arm"]))]
        lines += ["", f"## {phase_names[phase]}", "",
                  *table(("训练种子", "组", "需求轨迹", "检查点 GS", *labels), rows)]
    pairs = evidence["holdout_pairs"]
    if pairs:
        differences = [(p, baseline, diff) for p in pairs for baseline, diff in p["A2_minus"].items()]
        rows = [[p["seed"], p["case"], f"A2 − {baseline}",
                 *[field_text(diff[k], factor, digits) for k, factor, digits in (
                     ("reward_sum", 1, 3), ("task_e2e", 1_000, 2), ("task_penalized", 1_000, 2), ("p99", 1_000, 2),
                     ("total", 1, 6), ("censored", 1, 0), ("severe", 1, 0), ("cpu_peak", 1, 3))]]
                for p, baseline, diff in differences]
        lines += ["", "## 独立轨迹配对差异", "",
                  *table(("训练种子", "需求轨迹", "差值", "Reward", "完成 E2E (ms)", "惩罚 E2E (ms)",
                          "P99 (ms)", "总费用", "截尾", "严重负峰", "CPU 峰值"), rows)]
        if any(d["total"] is not None and d["total"] < 0 and d["task_e2e"] is not None and d["task_e2e"] > 0
               for _, _, d in differences):
            lines += ["", "至少一个配对条件中，A2 降低了部署费用，但实际完成时延增加。"]
    checkpoints = evidence["checkpoints"]
    if checkpoints:
        lines += ["", "## 模型与固定验证选模", "",
                  *table(("训练种子", "组", "Best 的验证 GS", "Last SHA256", "Best SHA256"),
                         [[z["seed"], z["arm"], z["best_validation_gs"], z["models"]["last"], z["models"]["best"]]
                          for z in checkpoints]),
                  "", "模型保存在对应的 `lanes/<组>.<种子>/models/`。"]
    if probes:
        lines += ["", "## 采样与均值部署的同状态反事实", "",
                  "正差为采样矩阵结果减去均值矩阵结果。多个时域共享同一次物理运行。"]
        rows = []
        for probe in probes:
            mean, sample = (probe["arms"][k]["horizons"] for k in ("mean", "sample"))
            for h in HORIZONS:
                diff = score_difference(sample[str(h)], mean[str(h)])
                rows.append([probe["name"], h, probe["hamming"], probe["replica_difference"],
                             *[field_text(diff[k], factor, digits) for k, factor, digits in (
                                 ("reward_sum", 1, 3), ("task_e2e", 1_000, 2), ("task_penalized", 1_000, 2),
                                 ("p99", 1_000, 2), ("censored", 1, 0), ("total", 1, 6), ("cpu_peak", 1, 3))]])
        lines += ["", *table(("开口", "持有 GS", "Hamming", "副本差", "Reward 差", "完成 E2E 差 (ms)",
                               "惩罚 E2E 差 (ms)", "P99 差 (ms)", "截尾差", "费用差", "CPU 峰值差"), rows),
                  "", "物理效应依状态和持有期解释。每个开口只比较一个预登记高斯样本与它的均值布局，"
                  "因此估计的是这些配对布局的条件效应。"]
        longer = [score_difference(probe["arms"]["sample"]["horizons"]["12"],
                                   probe["arms"]["mean"]["horizons"]["12"]) for probe in probes]
        worse = sum(d["reward_sum"] is not None and d["reward_sum"] < 0 for d in longer)
        better = sum(d["reward_sum"] is not None and d["reward_sum"] > 0 for d in longer)
        positions = [probe["hamming"] for probe in probes]
        max_e2e = max((abs(d["task_e2e"]) for d in longer if d["task_e2e"] is not None), default=None)
        lines += [
            f"配对开口的矩阵 Hamming 中位为 {np.median(positions):.1f}，最大为 {max(positions)}。",
            f"在 12 GS 条件下，采样的原始 Reward 更高 {better}/{len(longer)}，更低 {worse}/{len(longer)}，"
            f"完成 E2E 的最大绝对差为 {field_text(max_e2e, 1_000, 2)} ms。",
            "这些开口仅支持估计成对布局的物理后果，对后续联合训练的总体影响仍需检验。",
        ]
        shared_cpu = [(p["name"], p.get("min_shared_cpu_utilization_difference")) for p in probes]
        present = [(name, change) for name, change in shared_cpu if change is not None]
        if present:
            lines += ["", *table(("开口", "采样减均值的最小共享 CPU 峰值利用率差"),
                                 [[name, field_text(change)] for name, change in present])]
    if evidence["figures"]:
        lines += ["", "## 原始曲线", "",
                  *[f"- [{Path(path).stem}](../../runs/results/EXP120/{path})" for path in evidence["figures"]]]
    lines += ["", "## 复现与下一阶段", "",
              "采集日程、物理窗口与外置信用目标在训练入口中实现。"
              "同状态反事实及原始绘图均有独立脚本。"
              "[部署训练](../../edge_joint/adaptive_training.py) · "
              "[持有信用与学习器](../../edge_joint/placement_training.py) · "
              "[同状态反事实](../../scripts/exp120_probe.py) · "
              "[绘图与交接](../../scripts/exp120_report.py) · [复现、启动与暂停恢复](REPRODUCE.md)"]
    if status == "建议进入单独的联合验证":
        lines.append("下一阶段应单独检验改进后的 D 接入自主 T、恢复 S 更新后的表现，用新留出需求隔离联动影响。")
    elif status == "未显示足以晋级的稳定优势":
        lines.append("保留原始失败证据，优先按严重负峰、CPU 余量和布局变更查找退化入口。"
                     "本轮主要按相同物理预算比较，后续可另行登记匹配有效 D 样本的对照。")
    return "\n".join(lines) + "\n"


def report(root=ROOT, handoff=HANDOFF):
    root, handoff = Path(root), Path(handoff)
    plan = core.read(root / "protocol.json")
    records, probes, problems = load_receipts(root)
    statuses = {name: load_if_present(root / name) for name in ("protection_after.json", "batch.json", "stopped.json")}
    failures = [file for file in sorted(root.glob("**/stopped.json")) if file != root / "stopped.json"]
    problems += [{"path": file.relative_to(root).as_posix(), "failure": core.read(file)} for file in failures]
    if statuses["stopped.json"]:
        problems.append({"path": "stopped.json", "failure": statuses["stopped.json"]})
    batch = statuses["batch.json"] or {}
    if batch.get("status") == "failed":
        problems.append({"path": "batch.json", "failure": batch})
    figures = raw_figures(root, records, probes)
    budgets = Counter()
    for r in records:
        budgets[phase_of(r)] += r.get("physical_gs", len(r["rows"]))
    budgets["probe"] = sum(p["physical_gs"] for p in probes)
    holdout_pairs = paired_evidence(records)
    training_pairs = training_pair_checks(records)
    protected = statuses["protection_after.json"] or {}
    expected = plan["expected_outputs"]
    missing = [name for name in expected if not (root / name).is_file()]
    complete = bool(expected) and not missing and not problems and protected.get("verified", protected.get("passed", False))
    checkpoints = [core.read(path) for path in sorted(root.glob("lanes/*/completion.json"))]
    evidence = dict(experiment="EXP120", complete=complete, protocol_sha256=core.sha(root / "protocol.json"),
                    physical_gs_in_receipts=dict(budgets), protection_after=statuses["protection_after.json"],
                    batch_status=statuses["batch.json"], problems=problems, holdout_pairs=holdout_pairs,
                    training_pairs=training_pairs, missing_outputs=missing, checkpoints=checkpoints,
                    figures=[p.relative_to(root).as_posix() for p in figures],
                    results=[{k: v for k, v in r.items() if k not in ("rows", "ledger")} for r in records],
                    probes=[{"name": p["name"], "hamming": p["hamming"], "physical_gs": p["physical_gs"]} for p in probes])
    core.write(root / "lightweight_evidence.json", evidence)
    text = render_handoff(plan, evidence, records, probes)
    handoff.parent.mkdir(parents=True, exist_ok=True)
    handoff.write_text(text, encoding="utf-8")
    return evidence


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--handoff", type=Path, default=HANDOFF)
    args = parser.parse_args()
    print(json.dumps({"figures": len(report(args.root, args.handoff)["figures"])}, ensure_ascii=False))
