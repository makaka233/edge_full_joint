"""Render each registered EXP116 scenario from the frozen evaluation receipts."""

import argparse
from collections import defaultdict
from pathlib import Path
import json
import os

import matplotlib

matplotlib.use("Agg")
from matplotlib import font_manager, pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator, StrMethodFormatter
import numpy as np

from comparison.exp116_frozen.run import PERIODS, ROOT, SCHEMES, SEEDS, job_path, scenario


SCENARIOS = {
    "S1": ("有线链路带宽", "有线链路带宽倍率"),
    "S2": ("节点 CPU 容量", "CPU 容量倍率"),
    "S3": ("活动用户规模", "固定活动用户数"),
    "S4": ("接入人口分布", "接入分布对数正态 σ"),
    "S5-A": ("可部署 RAM 预算", "可部署 RAM 倍率"),
    "S5-B": ("可部署 SSD 逻辑配额", "可部署 SSD 配额倍率（对数轴）"),
    "S6": ("阶段计算异构程度", "实际服务内阶段计算 CV 均值"),
    "S7": ("内部中间数据量", "内部中间数据量倍率"),
    "S8": ("日内业务负载振幅", "日内振幅倍率"),
}
STYLES = {
    "P1": ("最新联合策略", "#0072B2", "o", "-"),
    "P2": ("完整服务联合", "#C84D13", "s", "--"),
    "P3": ("确定性调度", "#00845D", "^", ":"),
    "P4": ("静态冗余部署", "#A14C83", "D", "-."),
    "P5": ("固定两小时部署", "#684F99", "x", (0, (3, 1, 1, 1))),
}
LATENCY_STYLE = {
    "P1": ("P1 Proposed", "#ff0000", "s"),
    "P2": ("P2 Full-service", "#008000", "P"),
    "P3": ("P3 Deterministic", "#00cbd7", "d"),
    "P4": ("P4 Static", "#e000dc", "x"),
    "P5": ("P5 Fixed-period", "#2448e7", "o"),
}
LATENCY_AXES = {
    "S1": ("Wired-link bandwidth multiplier", "wired-link bandwidth"),
    "S2": ("Node CPU capacity multiplier", "node CPU capacity"),
    "S3": ("Number of active users", "the number of active users"),
    "S4": ("User distribution $\\sigma$", "user distribution"),
    "S5-A": ("Available RAM multiplier", "RAM budget"),
    "S5-B": ("Available SSD quota multiplier (log scale)", "SSD quota"),
    "S6": ("Mean within-service workload CV", "stage workload CV"),
    "S7": ("Intermediate data size multiplier", "intermediate data size"),
    "S8": ("Intra-day load amplitude multiplier", "intra-day load amplitude"),
}
FAMILIES = ("S1", "S2", "S3", "S4", "S5", "S6", "S7", "S8")
LATENCY_LEGEND = {
    "S4": ("upper left", (0.014, 0.74)),
    "S5-B": ("upper right", (0.99, 0.80)),
    "S6": ("upper center", (0.57, 0.92)),
    "S7": ("upper right", (0.99, 0.91)),
    "S8": ("upper left", (0.014, 0.71)),
}
METRICS = (
    ("task_e2e", "完成 E2E（ms）", 1000),
    ("task_penalized", "全请求惩罚 E2E（ms）", 1000),
    ("p99", "惩罚 E2E P99（ms）", 1000),
    ("reward", "平均原始 Reward", 1),
    ("total", "总费用", 1),
    ("changes", "实际布局变化次数", 1),
)
SAFETY = ("censored", "dropped", "terminal", "severe")


def read(path):
    return json.loads(path.read_bytes())


def load_receipts(plan):
    groups = defaultdict(dict)
    identities = defaultdict(set)
    for name, expected in plan["jobs"].items():
        env, seed, scheme = (expected[k] for k in ("environment", "seed", "scheme"))
        folder = job_path(plan, name)
        receipt = read(folder / "receipt.json")
        if any(receipt[k] != v for k, v in expected.items()):
            raise ValueError(f"Unexpected receipt identity: {name}")
        if receipt["status"] != "complete" or receipt["physical_GS"] != PERIODS or receipt["gradients"]:
            raise ValueError(f"Incomplete or non-frozen receipt: {name}")
        models = plan["models"][str(seed)]
        if receipt["model"] != models["P2" if scheme == "P2" else "P1"]:
            raise ValueError(f"Model mismatch: {name}")
        for ledger in ("requests.jsonl.gz", "periods.jsonl.gz"):
            if (folder / ledger).stat().st_size == 0:
                raise ValueError(f"Empty ledger: {name}/{ledger}")
        if receipt["network_calls"]["T"] != (PERIODS - 1 if scheme in ("P1", "P3") else 0):
            raise ValueError(f"Unexpected timing calls: {name}")
        identities[env, seed].add(receipt["request_sha256"])
        groups[env][seed, scheme] = receipt["metrics"]
    expected = {(seed, scheme) for seed in SEEDS for scheme in SCHEMES}
    if set(groups) != set(plan["environments"]) or any(set(rows) != expected for rows in groups.values()):
        raise ValueError("The registered scenario matrix is incomplete")
    if any(len(hashes) != 1 for hashes in identities.values()):
        raise ValueError("Paired request identities differ")
    return groups


def workload_cv(plan, levels):
    scenario.ROOT = ROOT / "preflight"
    case = plan["evaluation_cases"][str(SEEDS[0])]
    cv = []
    for level in levels:
        env = scenario.world(case, plan["candidate"], family="S6", level=level)
        workloads = [env.w.stages[chain, 0] for chain in env.c.services]
        cv.append(float(np.mean([work.std() / work.mean() for work in workloads])))
    return cv


def draw_scenario(axes, family, aliases, groups, plan, definition):
    levels = [point["level"] for point in aliases]
    x = workload_cv(plan, levels) if family == "S6" else levels
    rows = [groups[point["environment"]] for point in aliases]
    base_index = levels.index(definition["baseline"])
    chart_safety = [sum(m[key] for group in rows for m in group.values()) for key in SAFETY]
    for index, (ax, (key, title, scale)) in enumerate(zip(axes, METRICS, strict=True)):
        ax.set_axisbelow(True)
        ax.axvline(x[base_index], color="#7D8793", linewidth=0.9, linestyle="--", alpha=0.7)
        for scheme in SCHEMES:
            _, color, marker, line = STYLES[scheme]
            values = np.array([[group[seed, scheme][key] for seed in SEEDS] for group in rows]) * scale
            means = values.mean(axis=1)
            spread = (values.max(axis=1) - values.min(axis=1)) / 2
            ax.errorbar(x, means, yerr=spread, color=color, linewidth=1.5, elinewidth=0.75,
                        capsize=2.0, marker=marker, markersize=4.2, markeredgewidth=0.95,
                        markerfacecolor="white", linestyle=line)
        if family == "S5-A" and index < 3:
            ax.set_yscale("log")
            ax.yaxis.set_major_formatter(StrMethodFormatter("{x:,.0f}"))
            title += "  ·  对数轴"
        elif family == "S5-A" and key == "reward":
            ax.set_yscale("symlog", linthresh=6)
            title += "  ·  对称对数轴"
        else:
            ax.yaxis.set_major_locator(MaxNLocator(5, integer=key == "changes"))
        ax.set_title(title, loc="left", pad=9)
        if family == "S5-B":
            ax.set_xscale("log")
        ax.set_xticks(x, [f"{v:.3f}" if family == "S6" else f"{v:g}" for v in x])
        ax.set_xlabel(SCENARIOS[family][1], labelpad=4)
        ax.margins(x=0.08, y=0.10)
        ax.grid(axis="y", color="#DCE3EB", linewidth=0.75)
    return "  /  ".join(f"{label} {count:,}" for label, count in zip(
        ("截尾", "丢弃", "终态积压", "严重 Reward 窗口"), chart_safety, strict=True))


def render(report, family, subfamilies, aliases, groups, plan, definitions, output):
    tall = len(subfamilies) == 2
    fig, axes = plt.subplots(4 if tall else 2, 3, figsize=(12, 12 if tall else 7.1))
    fig.subplots_adjust(left=0.070, right=0.978, bottom=0.148 if tall else 0.186, top=0.826 if tall else 0.78,
                        hspace=0.79 if tall else 0.64, wspace=0.31)
    heading = "部署资源预算" if tall else SCENARIOS[family][0]
    fig.text(0.070, 0.965, f"{family}    {heading}", fontsize=21, weight="bold", va="top")
    fig.text(0.070, 0.916 if tall else 0.890,
             "EXP116 五方案冻结对比  |  20261113 与 20261117  |  每条轨迹 168 GS", color="#4B596B")
    handles = [Line2D([], [], label=f"{key}  {label}", color=color, marker=marker,
                      markerfacecolor="white", linestyle=line)
               for key, (label, color, marker, line) in STYLES.items()]
    fig.legend(handles=handles, ncols=5, frameon=False, loc="upper left",
               bbox_to_anchor=(0.066, 0.909 if tall else 0.875), columnspacing=1.4, fontsize=10)
    for index, part in enumerate(subfamilies):
        panels = axes[index * 2:index * 2 + 2].ravel()
        safety = draw_scenario(panels, part, aliases[part], groups, plan, definitions[part])
        if tall:
            fig.text(0.070, panels[0].get_position().y1 + 0.030,
                     f"{part}    {SCENARIOS[part][0]}", fontsize=12, weight="bold")
        fig.text(0.070, 0.073 + (0.022 if tall and index == 0 else 0),
                 f"{part}    {safety}", color="#4B596B", fontsize=10)
    fig.text(0.070, 0.043, "折线为两种子等权均值，竖线为两种子最小至最大值，灰色虚线为场景基准水平。",
             color="#4B596B", fontsize=10)
    fig.savefig(output / f"{family}.png", dpi=180, facecolor="white")
    report.savefig(fig, facecolor="white")
    plt.close(fig)


def latency_panel(ax, family, points, groups, plan):
    levels = [point["level"] for point in points]
    x = workload_cv(plan, levels) if family == "S6" else levels
    handles = {}
    for scheme in ("P2", "P4", "P5", "P3", "P1"):
        label, color, marker = LATENCY_STYLE[scheme]
        means = [1000 * np.mean([groups[p["environment"]][seed, scheme]["task_e2e"] for seed in SEEDS])
                 for p in points]
        handles[scheme], = ax.plot(x, means, color=color, marker=marker, label=label, linewidth=1.05,
                                   markersize=5.7 if scheme == "P5" else 4.3,
                                   markerfacecolor="none" if scheme == "P5" else color,
                                   markeredgewidth=0.9)
    if family == "S5-A":
        ax.set_yscale("log")
        ax.set_yticks((300, 1000, 3000, 10000, 30000))
        ax.yaxis.set_major_formatter(StrMethodFormatter("{x:,.0f}"))
        ax.set_title("(a) RAM budget", fontsize=10)
        ax.set_ylabel("Average task latency (ms, log scale)")
    else:
        ax.yaxis.set_major_locator(MaxNLocator(7))
        ax.set_ylabel("Average task latency (ms)")
    if family == "S5-B":
        ax.set_xscale("log")
        ax.set_title("(b) SSD quota", fontsize=10)
    ax.set_xticks(x, [f"{p:.3f}" if family == "S6" else f"{p:g}" for p in x])
    ax.set_xlabel(LATENCY_AXES[family][0], labelpad=3)
    ax.margins(x=0.025, y=0.075)
    ax.set_axisbelow(True)
    ax.grid(color="#a8a8a8", linewidth=0.65)
    for spine in ax.spines.values():
        spine.set_color("black")
        spine.set_linewidth(0.85)
        spine.set_visible(True)
    default_loc = "upper right" if family == "S5-A" else "best"
    loc, anchor = LATENCY_LEGEND.get(family, (default_loc, None))
    ax.legend(handles=[handles[s] for s in SCHEMES], fontsize=7.8,
              loc=loc, bbox_to_anchor=anchor, frameon=True,
              facecolor="white", edgecolor="#555555", framealpha=1,
              borderpad=0.37, handlelength=2, labelspacing=0.19)


def render_average_latency(aliases, groups, plan, output):
    with plt.rc_context({"font.family": "sans-serif", "font.sans-serif": ["Arial", "DejaVu Sans"],
                         "font.size": 10, "axes.labelsize": 11, "xtick.labelsize": 9,
                         "ytick.labelsize": 9, "axes.unicode_minus": False}):
        for number, family in enumerate(FAMILIES, 1):
            parts = ("S5-A", "S5-B") if family == "S5" else (family,)
            double = len(parts) == 2
            fig, axes = plt.subplots(1, len(parts), figsize=(8.8 if double else 4.9, 3.85), squeeze=False)
            fig.subplots_adjust(left=0.114 if double else 0.177, right=0.963,
                                bottom=0.205, top=0.915, wspace=0.40)
            for ax, part in zip(axes[0], parts, strict=True):
                latency_panel(ax, part, aliases[part], groups, plan)
            subject = "deployment resource budgets" if double else LATENCY_AXES[family][1]
            fig.text(0.018, 0.045, f"Fig. {number}.    Average task latency vs. {subject}.",
                     fontfamily="serif", fontsize=11)
            fig.savefig(output / f"{family}.png", dpi=300, facecolor="white")
            plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--average-latency", action="store_true", help="render paper-style latency-only PNGs")
    args = parser.parse_args()
    plan = read(ROOT / "registration.r02.json")
    groups = load_receipts(plan)
    aliases = defaultdict(list)
    for point in plan["aliases"]:
        aliases[point["family"]].append(point)
    if args.average_latency:
        output = ROOT / "figures" / "average_task_latency"
        output.mkdir(parents=True, exist_ok=True)
        render_average_latency(aliases, groups, plan, output)
        print(f"{len(FAMILIES)} figures, {len(groups)} environments, {len(plan['jobs'])} verified trajectories")
        return

    font_file = Path(os.environ.get("WINDIR", "C:/Windows")) / "Fonts/msyh.ttc"
    if font_file.is_file():
        font_manager.fontManager.addfont(font_file)
        font_name = font_manager.FontProperties(fname=font_file).get_name()
    else:
        font_name = "Noto Sans CJK SC"
        font_manager.findfont(font_name, fallback_to_default=False)
    plt.rcParams.update({"font.family": font_name, "font.size": 10, "axes.unicode_minus": False,
                        "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": "#9AA6B3",
                        "text.color": "#172537", "axes.labelcolor": "#25374A", "pdf.fonttype": 42})
    definitions = scenario.levels()
    output = ROOT / "figures"
    output.mkdir(exist_ok=True)
    with PdfPages(output / "EXP116_eight_scenarios.pdf", metadata={"Title": "EXP116 五方案八场景冻结对比"}) as report:
        for family in FAMILIES:
            parts = ("S5-A", "S5-B") if family == "S5" else (family,)
            render(report, family, parts, aliases, groups, plan, definitions, output)
    print(f"{len(FAMILIES)} figures, {len(groups)} environments, {len(plan['jobs'])} verified trajectories")


if __name__ == "__main__":
    main()
