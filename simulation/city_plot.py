"""Single-day physical diagnostics, rendered without a GUI."""
from pathlib import Path

import numpy as np


def write_plots(directory, timelines, summary):
    """Plot minute intervals for arrivals and minute-end snapshots for active work."""
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure
    from matplotlib.ticker import MaxNLocator, PercentFormatter

    arms = list(summary)
    n = len(arms)
    rows = {a: {} for a in arms}
    for row in timelines:
        minute = row["minute"]
        arm = rows[row["arm"]]
        if minute in arm or not 0 <= minute < 1440:
            raise ValueError("Expected unique minutes in [0, 1440) for each arm")
        arm[minute] = row
    if not n or any(len(data) != 1440 for data in rows.values()):
        raise ValueError("A full day of minute observations is required for every arm")

    ordered = [[rows[a][m] for m in range(1440)] for a in arms]
    rps = np.array([[r["rps"] for r in day] for day in ordered])
    services = np.array([[r["service_rps"] for r in day] for day in ordered])
    active = np.array([[r["active"] for r in day] for day in ordered])
    shared = (rps == rps[0]).all() and (services == services[0]).all()
    demand_label = "Same minute counts for all arms" if shared else f"Demand shown for {arms[0]}"
    groups = ((1, 9), (2, 5, 8), (0, 3, 4, 6, 7))
    grouped = np.array([services[0][:, group].sum(axis=1) for group in groups])
    total = grouped.sum(axis=0)
    shares = np.divide(grouped, total, out=np.full(grouped.shape, np.nan), where=total > 0)

    ink, muted, grid = "#152e46", "#49647a", "#d9e3ea"
    blue, green, amber = "#215d9f", "#008570", "#bb5a12"
    fig = Figure(figsize=(14, 11), dpi=160, facecolor="white")
    FigureCanvasAgg(fig)
    fig.text(.055, .955, "City edge network over 24 hours", color=ink, size=20, weight="bold")
    fig.text(.945, .956, demand_label, color=muted, size=11, ha="right")

    def panel(rect):
        ax = fig.add_axes(rect)
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0, colors=muted, labelsize=9, pad=6)
        ax.set_axisbelow(True)
        return ax

    arrival = panel([.085, .776, .86, .115])
    mix = panel([.085, .574, .86, .122])
    for ax in (arrival, mix):
        ax.set_xlim(0, 1440)
        ax.set_xticks(range(0, 1441, 120), [f"{h:02d}:00" for h in range(0, 25, 2)])
        ax.grid(color=grid, lw=.7)
        for t in (480, 1080):
            ax.axvline(t, ls="--", lw=1, color=ink, alpha=.65)
    arrival.set_title("Arrivals per second by minute", loc="left", color=ink, weight="bold")
    arrival.stairs(rps[0], baseline=None, color=blue, lw=1.05)
    arrival.set_ylim(bottom=0)
    arrival.yaxis.set_major_locator(MaxNLocator(5, integer=True))
    mix.set_title("Share of arrivals by service", loc="left", color=ink, weight="bold")
    labels = ("Search and OCR (1, 9)", "Video, speech and AR (2, 5, 8)", "Other services")
    for values, label, color in zip(shares, labels, (blue, green, amber)):
        mix.stairs(values, baseline=None, color=color, lw=1.1, label=label)
    mix.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    mix.legend(loc="lower right", bbox_to_anchor=(1, 1), ncol=3, frameon=False,
               borderaxespad=0, fontsize=9, labelcolor=ink)

    fig.text(.055, .508, "In-flight requests at each minute end", color=ink, size=13, weight="bold")
    fig.text(.945, .508, "Dashed lines mark the 08:00 and 18:00 decisions", color=muted,
             size=10, ha="right")
    # Column zero relative to a decision comes from the preceding minute.
    offsets = np.arange(-30, 31)
    windows = [active[:, h * 60 + offsets - 1] for h in (8, 18)]
    vmax = max(1, np.max(windows))
    for h, left, window in zip((8, 18), (.15, .555), windows):
        ax = panel([left, .328, .358, .155])
        image = ax.imshow(window, aspect="auto", interpolation="nearest",
                          extent=(-30.5, 30.5, n - .5, -.5), vmin=0, vmax=vmax, cmap="viridis")
        ticks = np.arange(-30, 31, 15)
        ax.set_xticks(ticks, [f"{t//60:02d}:{t%60:02d}" for t in h * 60 + ticks])
        ax.set_yticks(range(n), arms if h == 8 else [])
        ax.axvline(0, color="white", ls="--", lw=1.3)
        ax.hlines(np.arange(.5, n - 1), -30.5, 30.5, color="white", lw=.8)
    bar = fig.colorbar(image, cax=fig.add_axes([.93, .328, .01, .155]))
    bar.locator = MaxNLocator(5, integer=True)
    bar.update_ticks()
    bar.outline.set_visible(False)
    bar.ax.tick_params(labelsize=9, colors=muted, length=0)

    fig.text(.055, .26, "Full-day outcomes", color=ink, size=13, weight="bold")
    fig.text(.945, .26, "Interstage share uses completed requests", color=muted, size=10, ha="right")
    tab = panel([.055, .03, .89, .212])
    tab.set_axis_off()
    tab.set_xlim(0, 1)
    tab.set_ylim(n + 1, 0)
    headers = ("Arm", "Penalized mean (ms)", "P99 (ms)", "Timeouts", "Interstage share", "Total reward")
    for i, name in enumerate([None] + arms):
        calendar = name == "calendar"
        fill = ink if not i else ("#d7f3eb" if calendar else ("#eef4f8" if i % 2 else "white"))
        tab.axhspan(i, i + 1, color=fill, lw=0)
        fields = headers
        if i:
            v = summary[name]
            fields = (name, f"{v['penalized_ms']:,.2f}", f"{v['p99_ms']:,.2f}",
                      f"{v['timeout']:,}", f"{v['inter_pct']:.2f}%", f"{v['reward']:,.4f}")
        for j, (x, value) in enumerate(zip((.014, .369, .50, .627, .815, .985), fields)):
            tab.text(x, i + .5, value, ha="right" if j else "left", va="center", size=10,
                     color=ink if i else "white", weight="bold" if not i or calendar else "normal")

    path = Path(directory) / "physical.png"
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path)
    return path
