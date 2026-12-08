"""Plot the raw and 120-GS trends of the stopped five-seed cold-start study."""

import json
from pathlib import Path
import os

import matplotlib

matplotlib.use("Agg")
from matplotlib import font_manager, pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator, MultipleLocator
import numpy as np

from research.D_LEARNED.report import training_windows


CONTROL = Path("runs/results/DST_cold_v2_validation_4400")
STUDY = Path("runs/results/DST_cold_v2_4400")
OUT = STUDY / "figures"
WIDTH = 120
COLORS = ("#587CA1", "#438D94", "#A54D8B", "#BB7436", "#6673AF")


def windows(seed, recorded):
    try:
        return training_windows(STUDY, seed, recorded)
    except ValueError as exc:
        if "training receipts do not cover every primary physical window once" not in str(exc):
            raise
        # A process stopped at a block boundary can leave one timing cohort unsettled.
        for end in range(recorded - 1, recorded - 9, -1):
            try:
                return training_windows(STUDY, seed, end)
            except ValueError as shorter:
                if "training receipts do not cover every primary physical window once" not in str(shorter):
                    raise
        raise


def rolling_mean(rows, metric, weighted):
    values = np.asarray([row[metric] for row in rows], dtype=float)
    weights = np.asarray([row["requests"] for row in rows], dtype=float) if weighted else np.ones(len(rows))
    kernel = np.ones(WIDTH)
    return np.convolve(values * weights, kernel, mode="valid") / np.convolve(weights, kernel, mode="valid")


def draw(rows, checkpoint, metric, weighted, title, label, file):
    end = min(map(len, rows.values()))
    latest = max(map(len, rows.values()))
    averages = np.array([rolling_mean(seed_rows[:end], metric, weighted) for seed_rows in rows.values()])
    mean_curve = averages.mean(axis=0)
    x = np.arange(WIDTH, end + 1)
    fig, ax = plt.subplots(figsize=(11.3, 5.9))
    fig.subplots_adjust(left=0.094, right=0.978, top=0.745, bottom=0.17)
    fig.text(0.094, 0.965, title, fontsize=19, weight="bold", color="#182535", va="top")
    fig.text(0.094, 0.867, "五种子正式训练  ·  120 GS 滚动统计", fontsize=10, color="#506175")
    if latest > checkpoint:
        ax.axvspan(checkpoint, latest + 1, color="#E8EDF2", alpha=0.75, zorder=0)
    for color, seed_rows in zip(COLORS, rows.values(), strict=True):
        ax.plot(np.arange(1, len(seed_rows) + 1), [r[metric] for r in seed_rows],
                color=color, lw=0.55, alpha=0.24, zorder=2)
    ax.fill_between(x, averages.min(axis=0), averages.max(axis=0), color="#2565A4", alpha=0.20, zorder=3)
    ax.plot(x, mean_curve, color="#093B76", lw=2.05, zorder=5)
    ax.axvline(checkpoint, color="#5A6372", lw=1.05, linestyle="--", zorder=4)
    ax.text(checkpoint-23, 0.95, f"{checkpoint:,} GS 可恢复", transform=ax.get_xaxis_transform(),
            ha="right", va="top", fontsize=9, color="#4B5563")
    ax.set_xlim(0, latest+12)
    ax.set_xlabel("主训练窗口（GS）")
    ax.set_ylabel(label)
    ax.set_axisbelow(True)
    ax.grid(axis="y", color="#CED8E4", alpha=0.85, linewidth=0.65)
    ax.xaxis.set_major_locator(MultipleLocator(400))
    ax.yaxis.set_major_locator(MaxNLocator(7))
    for which in ("top", "right"):
        ax.spines[which].set_visible(False)
    for which in ("left", "bottom"):
        ax.spines[which].set_color("#9DAAB7")
    handles = [Line2D([], [], color=c, lw=1.45, label=str(s)[-2:]) for s, c in zip(rows, COLORS, strict=True)]
    handles.append(Line2D([], [], color="#093B76", lw=2.05, label="五种子滚动均值"))
    fig.legend(handles=handles, ncols=6, loc="upper left", bbox_to_anchor=(0.089, 0.836),
               frameon=False, fontsize=9, handlelength=1.6, columnspacing=1.4)
    wording = "时延按窗口请求数加权，再对种子等权。" if weighted else "Reward 先对窗口等权，再对种子等权。"
    fig.text(0.094, 0.049, f"浅色细线保留逐窗原始值，蓝色带为五种子滚动均值的最小至最大范围。{wording}",
             color="#506175", fontsize=9)
    fig.savefig(OUT / file, dpi=250, facecolor="white")
    plt.close(fig)
    return mean_curve[-1]


def main():
    state = json.loads((CONTROL / "status.json").read_bytes())
    if state["status"] != "stopped_by_user":
        raise ValueError("Expected the stopped formal training run")
    check, = set(state["resume_gs"].values())
    rows = {int(seed): windows(int(seed), step) for seed, step in state["last_logged_gs"].items()}
    font_file = Path(os.environ.get("WINDIR", "C:/Windows")) / "Fonts/msyh.ttc"
    if font_file.exists():
        font_manager.fontManager.addfont(font_file)
        font = font_manager.FontProperties(fname=font_file).get_name()
    else:
        font = "Noto Sans CJK SC"
    plt.rcParams.update({"font.family": font, "font.size": 10, "axes.unicode_minus": False})
    OUT.mkdir(exist_ok=True)
    reward = draw(rows, check, "reward", False, "冷启动调度 · Reward 趋势", "平均原始 Reward", "reward_trend.png")
    latency = draw(rows, check, "mean_ms", True, "冷启动调度 · 时延趋势", "请求加权惩罚 E2E（ms）", "latency_trend.png")
    print("Settled windows:", {s: len(run) for s, run in rows.items()})
    print(f"Latest common 120 GS: reward={reward:.6f}, penalized latency={latency:.6f} ms")
    print("Score exceptions:", {k: sum(row[k] for run in rows.values() for row in run) for k in ("censored", "drops")})


if __name__ == "__main__":
    main()
