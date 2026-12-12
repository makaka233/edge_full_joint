"""Held-out City F day contrasts. Static winners are retrospective controls only."""
from math import isclose, isfinite

from .environment_b_pair import require
from .prototype_report import difference


WHOLE = ("A", "C5", "C9")
STATIC = WHOLE + ("B", "D5", "D9")
ARMS = STATIC + ("C", "D")
PARTS = ("cpu", "wireless", "access", "inter", "penalty")


def contrasts(daily):
    """Compare daily raw returns and request-weighted delays on the same arrivals."""
    groups = {}
    for row in daily:
        group = row["hardware"], row["day"], row["key"]
        arms = groups.setdefault(group, {})
        name = row["arm"]
        require(name in ARMS and name not in arms and row["gs"] == 0, "Expected unique daily arms")
        require(isfinite(row["reward"]) and row["arrived"] > 0, "Invalid daily result")
        if name in STATIC:
            require(row["changes"] == 0 and row["switch"] == 0, "Static control changed")
        arms[name] = row
    require(len(groups) == 4, "Expected four City F groups")
    results = []
    for (hardware, day, key), arms in sorted(groups.items()):
        require(set(arms) == set(ARMS) and len({r["arrived"] for r in arms.values()}) == 1,
                "Incomplete or unmatched arms")
        # A tie follows the declared order, regardless of completion order.
        def winner(names):
            return max(names, key=lambda a: arms[a]["reward"])

        labels = dict(arms, best3=arms[winner(WHOLE)], best6=arms[winner(STATIC)])
        for left, right in (("D", "B"), ("C", "A"), ("D", "best6"), ("C", "best3"),
                            ("best6", "best3"), ("D", "C")):
            a, b = labels[left], labels[right]
            if a["completed_ms"] is None or b["completed_ms"] is None:
                # Neither completion contrast exists if a whole arm timed out.
                diff = difference(*(dict(x, p99_completed_ms=float("nan")) for x in (a,b)))
                diff["p99_saved_ms"] = completed = None
            else:
                diff = difference(a, b)
                completed = b["completed_ms"]-a["completed_ms"]
            parts = {f"{k}_saved_ms": b[k+"_ms"]-a[k+"_ms"] for k in PARTS}
            require(isclose(diff["saved_ms"], sum(parts.values()), abs_tol=2e-7, rel_tol=0),
                    "Delay components do not close")
            results.append(dict(hardware=hardware, day=day, key=key, arrived=a["arrived"],
                                pair=left+"_vs_"+right, challenger=a["arm"], reference=b["arm"],
                                **diff, **parts, completed_saved_ms=completed,
                                **{"delta_"+k: a[k]-b[k] for k in
                                   ("total_cost", "changes", "end_active", "tail_active")}))
    return results


def plot(out, daily, pairs):
    """Two signed day contrasts per pair, with a common zero and no clipping."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    def group(row):
        return row["hardware"], row["day"], row["key"]

    groups = sorted({group(r) for r in daily})
    index = {(group(r), r["pair"]): r for r in pairs}
    require(len(groups) == 4 and len(index) == len(pairs) == 24, "Incomplete paired figure")
    names = {"D_vs_B": "D 对 B", "D_vs_best6": "D 对最佳常驻",
             "C_vs_best3": "C 对最佳完整常驻", "D_vs_C": "D 对 C"}
    rows = [(5*i+j, name, index[g, k]) for i, g in enumerate(groups)
            for j, (k, name) in enumerate(names.items())]
    file = "paired_gains.png"
    ink = "#203d59"
    with plt.rc_context({"font.family": "Microsoft YaHei", "axes.unicode_minus": False,
                         "text.color": ink, "ytick.color": ink, "xtick.color": ink}):
        fig, axes = plt.subplots(1, 2, figsize=(14, 9), sharey=True)
        fig.subplots_adjust(left=.245, right=.98, bottom=.15, top=.825, wspace=.1)
        fig.text(.035, .94, "城市 F   /   四组留出需求的全日配对结果", fontsize=19, weight="bold")
        fig.text(.035, .89, "正值代表前者更好，负值代表前者更差。最佳常驻按同组全日回报事后选取。", fontsize=12)
        panels = (("net_ms_per_gs", "净回报增益（每期等价 ms，含费用）"),
                  ("saved_ms", "全请求惩罚 E2E 节省（按请求加权，ms）"))
        for ax, (field, title) in zip(axes, panels):
            limit = max(abs(r[field]) for _, _, r in rows) or 1.
            ax.set(xlim=(-1.37*limit, 1.37*limit), ylim=(18.7, -.7))
            ax.set_title(title, fontsize=13, color=ink, pad=12)
            ax.spines[:].set_visible(False)
            ax.tick_params(length=0, pad=7)
            ax.grid(axis="x", color="#dfe7ee", linewidth=.7)
            ax.axvline(0, color=ink, linewidth=1)
            for y in (4, 9, 14):
                ax.axhline(y, color="#dfe7ee")
            for y, _, row in rows:
                v = row[field]
                color = "#08776b" if v > 0 else "#b44328" if v < 0 else ink
                ax.barh(y, v, height=.53, color=color, zorder=2)
                ax.annotate(f"{v:+.3g}" if v else "0", (v, y), va="center", color=color,
                            ha="left" if v >= 0 else "right", xytext=(5 if v >= 0 else -5, 0),
                            textcoords="offset points")
        axes[0].set_yticks([y for y, _, _ in rows], [s for _, s, _ in rows])
        for i, (hardware, day, key) in enumerate(groups):
            axes[0].text(-.56, 5*i+1.5, f"硬件 {hardware}\n第 {day} 日\n需求 {key}",
                         transform=axes[0].get_yaxis_transform(), va="center", fontsize=10)
        fig.text(.035, .055, "B 为分阶段常驻，C 为完整部署调整，D 为分阶段调整。完整常驻对照含 3 张布局，全部常驻对照含 6 张。", fontsize=11)
        try:
            with (out / file).open("xb") as stream:
                fig.savefig(stream, format="png", dpi=150)
        finally:
            plt.close(fig)
    return file
