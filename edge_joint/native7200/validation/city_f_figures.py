"""City F capacity and isolated path diagnostics."""
from fractions import Fraction
import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


INK, LIGHT, GAIN, LOSS = "#203d59", "#47637c", "#007969", "#bb4512"
STYLE = {"font.family": "Microsoft YaHei", "axes.unicode_minus": False,
         "axes.spines.top": False, "axes.spines.right": False, "text.color": INK,
         "axes.edgecolor": "#becbd7", "xtick.color": LIGHT, "ytick.color": INK}


def _save(fig, out, name):
    try:
        with (out / name).open("xb") as f:
            fig.savefig(f, format="png", dpi=150)
    finally:
        plt.close(fig)
    return name


def _capacity(out, frontier):
    order = [(r, k) for r in (4, 5, 6) for k in ("full", "stage")]
    lookup = {(row["r"], row["kind"]): row for row in frontier}
    if len(frontier) != len(order) or set(lookup) != set(order):
        raise ValueError("Expected all six City F packing rows")
    fig, (ax, tab) = plt.subplots(1, 2, figsize=(14.5, 7), gridspec_kw={"width_ratios": [1.48, 1]})
    fig.subplots_adjust(left=.137, right=.985, top=.76, bottom=.22, wspace=.035)
    fig.text(.041, .919, "城市 F   /   每阶段统一部署 r 份所需的最低容量比例", fontsize=18, weight="bold")
    fig.text(.041, .853, "每个节点同时保留原 RAM 与 SSD 的 α 倍。彩色实线覆盖已证可行区间，圆点表示已找到可行矩阵的最低比例。", fontsize=11, color=LIGHT)
    ax.set_xlim(0, 100)
    ax.set_xticks(range(0, 101, 10))
    ax.set_xlabel("相对原节点容量的比例 α（%）", labelpad=8)
    ax.set_yticks(range(6), [f"r = {r}     " + ("完整共址" if k == "full" else "分阶段") for r, k in order])
    ax.tick_params(axis="y", length=0, pad=10)
    ax.grid(axis="x", color="#dce6ed", lw=.7)
    ax.spines["left"].set_visible(False)
    tab.set_axis_off()
    for panel in (ax, tab):
        panel.set_ylim(5.6, -.6)
        for y in (1.5, 3.5):
            panel.axhline(y, color="#dce6ed", lw=.9)
    controls = ((Fraction(3, 5), .61, "60% 对照", LOSS, "--"),
                (Fraction(2, 3), .88, "2/3 主表", "#73439a", "-"))
    tab.text(.22, 1.04, "阈值 α", ha="center", transform=tab.transAxes, weight="bold")
    for a, x, title, color, line in controls:
        ax.axvline(100*float(a), ls=line, color=color, lw=1.6, zorder=3)
        tab.text(x, 1.04, title, ha="center", transform=tab.transAxes, weight="bold", color=color)
    for i, key in enumerate(order):
        row = lookup[key]
        col = INK if key[1] == "full" else GAIN
        lo = Fraction(row["lower_fraction"]) if row["lower"] is not None else None
        hi = Fraction(row["upper_fraction"]) if row["upper"] is not None else None
        if hi is not None:
            ax.hlines(i, 100*float(hi), 100, color=col, lw=5)
            ax.plot(100*float(hi), i, "o", color=col, ms=8, zorder=4, clip_on=False)
        if lo is None:
            caption = "原容量仍不可行"
        elif row["exact"] and hi == lo:
            caption = f"{lo}  ({float(lo):.2%})"
        else:
            caption = f"[{lo}, {hi}]" if hi is not None else f"≥ {lo}，待证"
            ax.hlines(i, 100*float(lo), 100*float(hi or 1), color=LIGHT, lw=1.6, ls=":")
        tab.text(.22, i, caption, ha="center", va="center", color=col)
        for a, x, *_ in controls:
            if lo is None or a < lo:
                text, color = "不可行", LOSS
            elif hi is not None and a >= hi:
                text, color = "可行", GAIN
            else:
                text, color = "待证", LIGHT
            tab.text(x, i, text, ha="center", va="center", color=color, weight="bold")
    fig.text(.041, .079, "紫线为主表 2/3，橙色虚线为敏感性对照 60%。按精确分数判定，灰色点线若出现则表示阈值尚有不确定区间。", color=LIGHT)
    fig.text(.041, .032, "仅检验阶段覆盖与逐节点 RAM、SSD 约束。统一份数用于测量容量边界，未给实际策略规定副本配额。", color=LIGHT)
    return _save(fig, out, "capacity_frontier.png")


def _gaps(out, paths):
    hardware = sorted({r["hardware"] for r in paths})
    rows = {(r["hardware"], r["service"], r["ap"]): r for r in paths}
    if (len(hardware) != 2 or len(paths) != 640 or
            set(rows) != {(h, s, a) for h in hardware for s in range(10) for a in range(32)}):
        raise ValueError("Expected two complete AP-by-service panels")
    panels = np.full((2, 2, 10, 32), np.nan)
    labels = ("完整共址 − 分阶段（full − stage）", "首站锁定 − 完整共址（pinned − full）")
    for (hw, s, ap), row in rows.items():
        for i, (a, b) in enumerate((("full_ms", "stage_ms"), ("pinned_ms", "full_ms"))):
            if row[a] is not None and row[b] is not None:
                diff = row[a] - row[b]
                if not math.isfinite(diff) or diff < 0:
                    raise ValueError("Single-request optima violate nested feasible sets")
                panels[hardware.index(hw), i, s, ap] = diff
    fig, axes = plt.subplots(2, 2, figsize=(15, 8.8), sharey=True)
    fig.subplots_adjust(left=.074, right=.913, top=.8, bottom=.208, wspace=.085, hspace=.39)
    fig.text(.041, .935, "城市 F   /   空载单请求的最短时延差（ms）", fontsize=18, weight="bold")
    fig.text(.041, .882, "主表 α = 2/3。每格分别优化两条路径，颜色越深表示放宽对应约束后理论时延下降越多。灰色表示缺少可比路径。",
             color=LIGHT, fontsize=11)
    limit = float(np.max(panels, initial=0, where=np.isfinite(panels)))
    cmap = plt.get_cmap("Blues").copy()
    cmap.set_bad("#c6c8cc")
    for (i, j), ax in np.ndenumerate(axes):
        values = panels[i, j]
        img = ax.imshow(values, vmin=0, vmax=limit or 1, cmap=cmap, aspect="auto", interpolation="nearest")
        ax.set_yticks(range(10))
        ax.set_xticks([*range(0, 32, 4), 31])
        ax.tick_params(length=0, pad=5)
        if not j:
            ax.set_ylabel("服务编号")
        if i:
            ax.set_xlabel("接入点 AP 编号")
        ax.set_title(f"硬件 {hardware[i]}    /    {labels[j]}", loc="left", fontsize=11, weight="bold", pad=9)
        n = np.isfinite(values).sum()
        mean = f"均值 {np.nanmean(values):.3g}" if n else "无可比路径"
        ax.set_title(f"{n} 格 · {mean}", loc="right", fontsize=9.5, color=LIGHT, pad=9)
    if limit:
        fig.colorbar(img, cax=fig.add_axes([.931, .208, .013, .592]), label="时延差（ms）")
    fig.text(.041, .087, "完整共址要求路径上每台执行节点能容纳整条服务，仍允许逐阶段换站。首站锁定要求全链在同一节点执行。每个可比格等权。", color=LIGHT)
    fig.text(.041, .039, "各格分别求解，未要求共享一张布局，未模拟请求竞争、排队和切换。差值不能用作实际部署收益或全日时延预测。", color=LIGHT)
    return _save(fig, out, "idle_path_gaps.png")


def plot_design(out: Path, frontier: list[dict], paths: list[dict]):
    """Render zero-GS mathematical diagnostics. Paths must use α = 2/3 only."""
    with plt.rc_context(STYLE):
        return [_capacity(out, frontier), _gaps(out, paths)]
