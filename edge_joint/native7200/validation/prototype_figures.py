"""Unfiltered City D curves and signed comparisons, one panel per independent run."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
import numpy as np


ARMS = {
    "keep": ("KEEP", "#18304b", "o"), "scalar": ("统一倍率", "#b87b0e", "^"),
    "pinned": ("首站固定", "#854d9a", "s"), "split5": ("分阶段 5 份", "#007b77", "D"),
    "uneven": ("非均匀", "#c44754", "x"), "exchange": ("交换", "#0072bb", "^"),
    "back": ("交换后换回", "#b95220", "s"), "early": ("开局即用", "#83701b", "D"),
}
INK, MUTED = "#18304b", "#486072"


def _key(row):
    return row["day"], row["key"], row["hardware"]


def _title(group):
    day, key, hardware = group
    return f"日号 {day}    /    需求 {key}    /    硬件 {hardware}"


def _save(fig, path):
    try:
        with path.open("xb") as f:
            fig.savefig(f, dpi=150, format="png")
    finally:
        plt.close(fig)


def _curves(out, series, groups, field, title):
    fig, axes = plt.subplots(4, 2, figsize=(15, 12), sharey=True)
    fig.subplots_adjust(left=.076, right=.98, bottom=.068, top=.85, hspace=.55, wspace=.12)
    fig.text(.046,.95,title,fontsize=19,weight="bold")
    fig.text(.046,.914,"每组从零时独立启动，每期 2 小时。左右两列共用该组的 KEEP，重叠线对应接近或相同的原值。",
             color=MUTED,fontsize=11)
    for row, g in enumerate(groups):
        for col, arms in enumerate((list(ARMS)[:5], ["keep", *list(ARMS)[5:]])):
            ax = axes[row,col]
            ax.set_title(_title(g), loc="left", fontsize=10.5, weight="bold", color=INK)
            ax.set_xticks(range(1,13))
            ax.set_xlim(.65,12.35)
            ax.margins(y=.13)
            ax.grid(axis="y", color="#dce5eb", lw=.8)
            if col:
                for cut in (5.5,9.5):
                    ax.axvline(cut, ls=":", color="#6b7a87", lw=1)
            for name in arms:
                label, color, marker = ARMS[name]
                y = [series[g,name,k][field] for k in range(1,13)]
                ax.plot(range(1,13), y, color=color, marker=marker, ms=4.3, lw=1.6,
                        ls="--" if name in ("scalar","early","uneven") else "-",
                        markerfacecolor="none", label=label)
            if row == 0:
                ax.legend(loc="lower center", bbox_to_anchor=(.5,1.16), ncol=len(arms),
                          frameon=False, columnspacing=1.3, handletextpad=.5, fontsize=10)
    fig.text(.046,.016,"横轴为 GS。右列竖虚线标记 10 点交换和 18 点换回的决策边界。原始到达期按实际终态计分。",
             fontsize=10, color=MUTED)
    _save(fig, out/(field+".png"))


def _diff(out, contrasts, groups):
    fig, axes = plt.subplots(2, 2, figsize=(15, 9))
    fig.subplots_adjust(left=.045,right=.98,top=.83,bottom=.09,wspace=.09,hspace=.28)
    fig.text(.045,.93,"相对 KEEP 的全日配对结果",fontsize=19,weight="bold")
    fig.text(.045,.882,"青色为有利，橙色为不利。前三列正值有利，末列负值有利。颜色只表示方向，按未舍入的数值判定。",
             fontsize=11,color=MUTED)
    fields = ("delta_reward","saved_ms","p99_saved_ms","extra_timeouts")
    labels = ("累计回报差","惩罚节省 ms","P99 节省 ms","新增超时")
    for ax,g in zip(axes.flat,groups,strict=True):
        ax.set(xlim=(0,5.12),ylim=(8,0))
        ax.set_axis_off()
        ax.set_title(_title(g),loc="left",weight="bold",fontsize=12,color=INK,pad=8)
        for j,label in enumerate(labels):
            ax.text(1.62+j,.47,label,ha="center",va="center",color=MUTED)
        for i,name in enumerate(list(ARMS)[1:],1):
            ax.text(.02,i+.5,ARMS[name][0],va="center")
            for j,key in enumerate(fields):
                v = contrasts[g,name][key]
                direction = (v or 0)*(-1 if j == 3 else 1)
                bg,fg = (("#dff2eb","#006651") if direction > 0 else
                         ("#fae9df","#993807") if direction < 0 else ("#f1f4f6",MUTED))
                s = "—" if v is None else "0" if not v else f"{v:+d}" if j == 3 else f"{v:+.4g}"
                ax.add_patch(Rectangle((1.13+j,i+.035),.98,.93,facecolor=bg))
                ax.text(1.62+j,i+.5,s,ha="center",va="center",color=fg,fontsize=10)
    fig.text(.045,.027,"累计回报差、新增超时取试验组减 KEEP。时延节省取 KEEP 减试验组。横线表示缺失。开局即用含事后信息。",
             fontsize=10,color=MUTED)
    _save(fig, out/"contrasts.png")


def plot(out, raw, contrasts):
    """Require complete trajectories and comparisons before creating any figure."""
    out = Path(out)
    series = {(_key(r),r["arm"],r["gs"]):r for r in raw}
    pairs = {(_key(r),r["test"]):r for r in contrasts}
    groups = sorted({_key(r) for r in raw}, key=lambda g:(g[2],g[0],g[1]))
    if (len(groups) != 4 or len(series) != len(raw) or len(pairs) != len(contrasts)
            or set(series) != {(g,n,k) for g in groups for n in ARMS for k in range(1,13)}
            or set(pairs) != {(g,n) for g in groups for n in ARMS if n != "keep"}
            or not all(np.isfinite(r[k]) for r in raw for k in ("reward_raw","penalized_ms"))
            or not all(np.isfinite(r[k]) for r in contrasts for k in
                       ("delta_reward","saved_ms","extra_timeouts","p99_saved_ms") if r[k] is not None)):
        raise ValueError("Incomplete or non-finite City D data")
    with plt.rc_context({"font.family":"Microsoft YaHei", "axes.unicode_minus":False,
                         "axes.spines.top":False, "axes.spines.right":False, "text.color":INK,
                         "axes.edgecolor":"#b4c5d1", "xtick.color":MUTED, "ytick.color":MUTED}):
        _curves(out,series,groups,"reward_raw","环境 D   /   每期原始 Reward")
        _curves(out,series,groups,"penalized_ms","环境 D   /   每期全请求平均惩罚 E2E（ms）")
        _diff(out,pairs,groups)
