"""Single-day physical diagnostics, rendered without a GUI."""
from pathlib import Path

import numpy as np


def write_plots(directory, timelines, summary, start_hour=0, profile=None, day=0):
    """Minute zero starts at start_hour local time. Snapshots represent minute ends."""
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure
    from matplotlib.ticker import MaxNLocator, PercentFormatter

    arms = list(summary)
    n = len(arms)
    if not isinstance(start_hour, (int, np.integer)) or not 0 <= start_hour <= 7:
        raise ValueError("Start at a whole hour between 00:00 and 07:00 to include both decisions")
    first = start_hour * 60
    minutes = 1440 - first
    edges = np.arange(first, 1441)
    rows = {a: {} for a in arms}
    for row in timelines:
        minute = row["minute"]
        arm = rows[row["arm"]]
        if minute in arm or not 0 <= minute < minutes:
            raise ValueError(f"Expected unique minutes in [0, {minutes}) for each arm")
        arm[minute] = row
    if not n or any(len(data) != minutes for data in rows.values()):
        raise ValueError("Each arm needs every minute from the start through midnight")

    ordered = [[rows[a][m] for m in range(minutes)] for a in arms]
    rps = np.array([[r["rps"] for r in day] for day in ordered])
    services = np.array([[r["service_rps"] for r in day] for day in ordered])
    active = np.array([[r["active"] for r in day] for day in ordered])
    shared = (rps == rps[0]).all() and (services == services[0]).all()
    demand_label = "Same minute counts for all arms" if shared else f"Demand shown for {arms[0]}"
    groups = ((1, 6, 9), (2, 5, 8), (0, 3, 4, 7))
    grouped = np.array([services[0][:, group].sum(axis=1) for group in groups])
    total = grouped.sum(axis=0)
    shares = np.divide(grouped, total, out=np.full(grouped.shape, np.nan), where=total > 0)

    ink, muted, grid = "#152e46", "#49647a", "#d9e3ea"
    blue, green, amber = "#215d9f", "#008570", "#bb5a12"
    fig = Figure(figsize=(14, 11), dpi=160, facecolor="white")
    FigureCanvasAgg(fig)
    weekday = ("Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun")[day%7]
    title = f"{weekday} · {profile} · {start_hour:02d}:00–24:00" if profile else f"City edge network, {start_hour:02d}:00–24:00"
    fig.text(.055, .955, title, color=ink, size=20, weight="bold")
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
        ax.set_xlim(first, 1440)
        ticks = [start_hour, *range(start_hour + 2 - start_hour % 2, 25, 2)]
        ax.set_xticks([h * 60 for h in ticks], [f"{h:02d}:00" for h in ticks])
        ax.grid(color=grid, lw=.7)
        for t in (480, 1080):
            ax.axvline(t, ls="--", lw=1, color=ink, alpha=.65)
    arrival.set_title("Arrivals per second by minute", loc="left", color=ink, weight="bold")
    arrival.stairs(rps[0], edges, baseline=None, color=blue, lw=1.05)
    arrival.set_ylim(bottom=0)
    arrival.yaxis.set_major_locator(MaxNLocator(5, integer=True))
    mix.set_title("Share of arrivals by service", loc="left", color=ink, weight="bold")
    labels = ("Daytime (1, 6, 9)", "Evening (2, 5, 8)", "Other (0, 3, 4, 7)")
    for values, label, color in zip(shares, labels, (blue, green, amber)):
        mix.stairs(values, edges, baseline=None, color=color, lw=1.1, label=label)
    mix.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    mix.legend(loc="lower right", bbox_to_anchor=(1, 1), ncol=3, frameon=False,
               borderaxespad=0, fontsize=9, labelcolor=ink)

    fig.text(.055, .508, "In-flight requests at each minute end", color=ink, size=13, weight="bold")
    fig.text(.945, .508, "Dashed lines mark the 08:00 and 18:00 decisions", color=muted,
             size=10, ha="right")
    # Column zero relative to a decision comes from the preceding minute.
    offsets = np.arange(-30, 31)
    windows = [active[:, (h - start_hour) * 60 + offsets - 1] for h in (8, 18)]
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

    static = [a for a in arms if a.startswith("split_")
              and summary[a]["completed_ms"] is not None]
    fastest = min(static, key=lambda a: summary[a]["completed_ms"]) if static else None
    reference = summary[fastest]["completed_ms"] if fastest else None
    fig.text(.055, .26, "Completed request latency", color=ink, size=13, weight="bold")
    note = (f"Savings vs. fastest static split ({fastest}). Both calendar rows switch at 08:00 and 18:00."
            if fastest else "No static layout completed a request")
    fig.text(.945, .26, note, color=muted, size=10, ha="right")
    tab = panel([.055, .03, .89, .212])
    tab.set_axis_off()
    tab.set_xlim(0, 1)
    tab.set_ylim(n + 1, 0)
    headers = ("Arm", "Mean E2E (ms)", "P99 (ms)", "Timeouts", "Interstage share", "Saved (ms)")
    def metric(value, suffix=""):
        return "—" if value is None else f"{value:,.2f}{suffix}"

    for i, name in enumerate([None] + arms):
        calendar = name in ("calendar", "whole_calendar")
        fill = ink if not i else ("#d7f3eb" if calendar else ("#eef4f8" if i % 2 else "white"))
        tab.axhspan(i, i + 1, color=fill, lw=0)
        fields = headers
        if i:
            v = summary[name]
            mean = v["completed_ms"]
            saved = reference - mean if reference is not None and mean is not None else None
            fields = (name, metric(mean), metric(v['p99_ms']),
                      f"{v['timeout']:,}", metric(v['inter_pct'], "%"), metric(saved))
        for j, (x, value) in enumerate(zip((.014, .369, .50, .627, .815, .985), fields)):
            tab.text(x, i + .5, value, ha="right" if j else "left", va="center", size=10,
                     color=ink if i else "white", weight="bold" if not i or calendar else "normal")

    path = Path(directory) / "physical.png"
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path)
    return path
