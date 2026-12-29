"""Validate and plot one REBUILD192 training ledger, without inference or evaluation.

From the project root:
    python -B -m research.REBUILD192.learning_curves --run ABC --window 8
"""
import argparse
import csv
from hashlib import sha256
import json
import math
from pathlib import Path
import time


ROOT = Path(__file__).resolve().parents[2] / "runs/results/REBUILD192"
METRICS = ("reward", "delay", "p99", "backlog", "copies", "wall_s")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def number(value):
    return type(value) in (int, float) and math.isfinite(value)


def plan(argv):
    """Read explicit launch arguments only. Never infer missing defaults."""
    parser = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    for key in ("steps", "pairs", "updates", "seed"):
        parser.add_argument("--" + key, type=int)
    options, _ = parser.parse_known_args(argv)
    result = {key: value for key, value in vars(options).items() if value is not None}
    require(all(n > 0 for k, n in result.items() if k != "seed"), "nonpositive run size")
    return result


def validate(lines, expected, summary=None):
    """Return whole updates only. Fail on incomplete input, including partial final pairs."""
    batches = {}
    steps = expected.get("steps")
    seed = expected.get("seed")
    for line_no, line in enumerate(lines, 1):
        row = json.loads(line)
        prefix = f"episodes.jsonl line {line_no} "
        require(isinstance(row, dict), prefix + "expected an object")
        for key in ("update", "index", "arm", "steps", "requests"):
            require(type(row.get(key)) is int and row[key] >= 0, prefix + key)
        u, i, a = row["update"], row["index"], row["arm"]
        if seed is None:
            seed = row.get("seed")
        require(row.get("seed") == seed, prefix + "different training seed")
        require(row.get("split", "fit") == "fit", prefix + "non-training ledger")
        if steps is None:
            steps = row["steps"]
        require(u > 0 and a in (0, 1), prefix + "invalid update or arm")
        require(row["steps"] == steps > 0, prefix + "unexpected episode length")
        require(row["requests"] > 0, prefix + "no requests")
        for key in ("total", *METRICS):
            require(number(row.get(key)), prefix + "missing or nonfinite " + key)
            if key != "reward":
                require(row[key] >= 0, prefix + "negative " + key)
        require(row["backlog"] == int(row["backlog"]), prefix + "fractional backlog")
        delay = row["total"] / row["requests"]
        require(math.isclose(delay, row["delay"], rel_tol=1e-9, abs_tol=1e-12),
                prefix + "total / requests differs from delay")
        if "raw_return" in row:
            require(number(row["raw_return"]) and math.isclose(
                -delay, row["raw_return"], rel_tol=1e-9, abs_tol=1e-12),
                prefix + "raw return differs from negative delay")
        require(-1 <= row["reward"] <= 0 and math.isclose(
            -delay / (1 + delay), row["reward"], rel_tol=1e-9, abs_tol=1e-12),
            prefix + "reward differs from bounded episode return")
        pair = batches.setdefault(u, {}).setdefault(i, {})
        require(a not in pair, prefix + f"duplicate update {u}, system {i}, arm {a}")
        pair[a] = row

    n = len(batches)
    require(n > 0 and sorted(batches) == list(range(1, n + 1)),
            "missing updates or empty ledger")
    require(n <= expected.get("updates", n), "more updates than registered")
    ordered = []
    seen = set()
    for u in range(1, n + 1):
        pairs = batches[u]
        require(len(pairs) == expected.get("pairs", len(pairs)),
                f"update {u} has unexpected system count")
        batch = []
        for i, pair in sorted(pairs.items()):
            if pair.get(0, {}).get("split") == "fit":
                require(i not in seen, f"update {u} reuses training system {i}")
                seen.add(i)
            require(pair.keys() == {0, 1}, f"update {u}, system {i} incomplete pair")
            require(pair[0]["requests"] == pair[1]["requests"],
                    f"update {u}, system {i} mismatched request counts")
            require(pair[0].get("hash") == pair[1].get("hash"),
                    f"update {u}, system {i} mismatched external flow hash")
            batch.extend((pair[0], pair[1]))
        ordered.append(batch)
    if summary is not None:
        require(n == expected.get("updates", n), "finished run missing planned updates")
        count = sum(map(len, ordered))
        for key, value in (("updates", n), ("episodes", count), ("deployments", count * steps)):
            require(summary.get(key) == value, "summary disagrees on " + key)
        require(number(summary.get("wall")) and summary["wall"] >= 0, "invalid run wall time")
    return ordered


def aggregate(rows):
    total = math.fsum(row["total"] for row in rows)
    requests = sum(row["requests"] for row in rows)
    result = dict(episodes=len(rows), deployments=sum(row["steps"] for row in rows),
                  requests=requests, total=total, max_backlog=max(row["backlog"] for row in rows))
    for key in METRICS:
        result[key] = total / requests if key == "delay" else (
            math.fsum(row[key] for row in rows) / len(rows))
    return result


def series(batches, window):
    require(window > 0, "window must be positive")
    points = []
    cumulative = 0
    for u, batch in enumerate(batches, 1):
        point = dict(update=u, **aggregate(batch))
        cumulative += point["deployments"]
        point["cumulative_deployments"] = cumulative
        if u >= window:
            avg = aggregate([row for group in batches[u-window:u] for row in group])
            point.update({"window_" + k: v for k, v in avg.items()})
        points.append(point)
    return points


def verify_updates(lines, points):
    """Episode rows are written before the corresponding parameter update."""
    records = [json.loads(line) for line in lines]
    require(len(records) == len(points), "episode/update counts differ, retry after update")
    for record, point in zip(records, points):
        u = point["update"]
        for key, metric in (("update", "update"), ("mean_reward", "reward"),
                            ("delay", "delay"), ("copies", "copies"), ("peak", "max_backlog")):
            require(number(record.get(key)) and math.isclose(
                record[key], point[metric], rel_tol=1e-9, abs_tol=1e-12),
                f"updates.jsonl disagrees on {key} at update {u}")


def plot(destination, run, rows, points, window, status):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import MaxNLocator, StrMethodFormatter

    fig, axes = plt.subplots(3, 2, sharex=True, figsize=(13, 10))
    fig.subplots_adjust(left=.09, right=.97, top=.855, bottom=.105, hspace=.35, wspace=.23)
    fig.text(.09, .96, f"REBUILD192   /   {run}     Training episodes", fontsize=17,
             color="#172D43", weight="bold", parse_math=False)
    fig.text(.09, .93, f"{status}    |    {len(points):,} updates    |    {len(rows):,} episodes"
             f"    |    {rows[0]['steps']} deployments per episode", color="#40546A")
    raw_x = [r["update"] for r in rows]
    x = [p["update"] for p in points]
    smooth = [p for p in points if "window_reward" in p]
    labels = ("Bounded diagnostic only", "Mean request delay (s)", "Episode P99 delay (s)",
              "Peak frame-end backlog (requests)", "Mean deployed copies")
    for ax, key, title in zip(axes.flat, METRICS[:5], labels):
        y = [r[key] for r in rows]
        ax.scatter(raw_x, y, s=13, color="#466F91", alpha=.42, linewidths=0,
                   label="Every episode", rasterized=True)
        ax.plot(x, [p[key] for p in points], color="#82909B", lw=.8, marker=".",
                ms=3, label="Update mean")
        if smooth:
            ax.plot([p["update"] for p in smooth], [p["window_" + key] for p in smooth],
                    color="#B64A18", marker="." if len(smooth) == 1 else None, lw=1.8,
                    label=f"Trailing mean over {window} complete updates")
        if key in ("delay", "p99", "backlog") and max(y) > 100 * min(y):
            if min(y) > 0:
                ax.set_yscale("log")
                title += "  [log scale]"
            else:
                ax.set_yscale("symlog", linthresh=1 if key == "backlog" else .001)
                title += "  [symlog scale]"
        ax.set_title(title, loc="left", fontsize=11, weight="bold")
    ax = axes[-1, -1]
    ax.plot(x, [p["cumulative_deployments"] for p in points], lw=1.8, color="#187868",
            marker="." if len(x) == 1 else None)
    ax.yaxis.set_major_formatter(StrMethodFormatter("{x:,.0f}"))
    ax.set_title("Cumulative deployments across both arms", loc="left", fontsize=11, weight="bold")
    for ax in axes.flat:
        ax.set_axisbelow(True)
        ax.grid(axis="y", color="#E3E8EC", linewidth=.7)
        ax.spines[["right", "top"]].set_visible(False)
        ax.tick_params(labelsize=9, colors="#40546A")
        ax.xaxis.set_major_locator(MaxNLocator(integer=True, nbins=8))
    for ax in axes[-1]:
        ax.set_xlabel("Training update")
    fig.legend(*axes[0, 0].get_legend_handles_labels(), loc="lower left",
               bbox_to_anchor=(.08, .87), frameon=False, ncol=3, fontsize=10)
    fig.text(.09, .035, "Delay means weight every request. Other means weight every episode. "
             "P99 uses each episode's histogram upper bin edge.", fontsize=9)
    if not smooth:
        fig.text(.09, .015, f"No complete {window}-update window yet.", fontsize=9)
    fig.savefig(destination, format="png", dpi=180)
    plt.close(fig)


def returns(out, rows, points, audit):
    """Keep the uncompressed, all-request objective visible alongside the diagnostic."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import MaxNLocator
    fig,axes=plt.subplots(2,2,figsize=(13,8),sharex=True)
    fig.subplots_adjust(left=.10,right=.96,top=.775,bottom=.15,hspace=.35,wspace=.25)
    window=audit["window_updates"]
    fig.text(.1,.95, f"{audit['run']}    /    Complete episode returns and costs",fontsize=17,
             weight="bold",color="#132C44",parse_math=False)
    fig.text(.1,.91,f"{audit['status']}    |    {len(rows):,} episodes    |    "
             f"{audit['steps']} deployments per episode    |    {audit['requests']:,} requests incl. paired replays")
    data=[dict(update=r["update"],system=r["index"],arm=r["arm"],requests=r["requests"],
               negative_area=-r["total"],raw_return=-r["delay"],delay=r["delay"],
               bounded_display=r["reward"],p99=r["p99"],p999=r["p999"],backlog=r["backlog"])
          for r in rows]
    with (out/"episodes.csv").open("x",encoding="utf-8",newline="") as stream:
        writer=csv.DictWriter(stream,fieldnames=list(data[0]))
        writer.writeheader()
        writer.writerows(data)
    specs=[
        ("negative_area","Negative residence time (million request-s)",lambda p,k:-p[k+"total"]/p[k+"episodes"]/1e6),
        ("raw_return","Negative episode mean delay (s)",lambda p,k:-p[k+"delay"]),
        ("delay","All-request mean delay (s)",lambda p,k:p[k+"delay"]),
        ("bounded_display","Bounded diagnostic only",lambda p,k:p[k+"reward"])]
    complete=[p for p in points if "window_reward" in p]
    for ax,(name,title,get) in zip(axes.flat,specs):
        raw=[r[name]/(1e6 if name=="negative_area" else 1.) for r in data]
        ax.scatter([r["update"] for r in data],raw,s=10,alpha=.38,linewidths=0,
                   color="#417796",label="Every completed episode")
        ax.plot([p["update"] for p in points],[get(p,"") for p in points],
                color="#73828E",lw=.85,label="Current batch")
        if complete:
            ax.plot([p["update"] for p in complete],[get(p,"window_") for p in complete],
                    color="#BB430E",lw=1.9,label=f"Last {window} complete batches")
        if name=="delay":
            ax.set_yscale("log")
            title+="    [log scale]"
        if name=="raw_return":
            ax.set_yscale("symlog",linthresh=1.)
            title+="    [linear to 1 s, then log]"
        ax.set_title(title,loc="left",weight="bold",fontsize=11)
        ax.set_axisbelow(True)
        ax.grid(axis="y",color="#E3E8EC",linewidth=.7)
        ax.spines[["right","top"]].set_visible(False)
        ax.xaxis.set_major_locator(MaxNLocator(integer=True,nbins=8))
        ax.tick_params(labelsize=9,colors="#40546A")
    for ax in axes[-1]:ax.set_xlabel("Collection batch")
    fig.legend(*axes[0,0].get_legend_handles_labels(),loc="lower left",
               bbox_to_anchor=(.09,.842),frameon=False,ncol=3,fontsize=10)
    fig.text(.1,.043,"Delay means weight every request. Residence and diagnostic means weight every episode. "
             "All costs include natural drain.",fontsize=9)
    fig.savefig(out/"returns.png",dpi=165)
    plt.close(fig)


def snapshot(folder, window):
    config = folder / "run.json"
    meta = json.loads(config.read_text(encoding="utf-8")) if config.exists() else {}
    expected = plan(meta.get("argv", []))
    end = folder / "summary.json"
    summary = json.loads(end.read_text(encoding="utf-8")) if end.exists() else None
    raw = (folder / "episodes.jsonl").read_bytes()
    batches = validate(raw.splitlines(), expected, summary)
    points = series(batches, window)
    updates = folder / "updates.jsonl"
    check_updates = updates.exists() or "seed" in expected
    if check_updates:
        verify_updates(updates.read_bytes().splitlines(), points)
    rows = [row for batch in batches for row in batch]
    status = "Completed run" if summary is not None else "Ledger snapshot"
    audit = dict(run=folder.name, status=status, planned=expected, updates=len(points),
                 revision=meta.get("revision"), seed=rows[0].get("seed"),
                 window_updates=window, steps=rows[0]["steps"], ledger_sha256=sha256(raw).hexdigest(),
                 run_wall_s=summary["wall"] if summary else None,
                 update_ledger_checked=check_updates, **aggregate(rows))
    return rows, points, audit


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", required=True)
    parser.add_argument("--window", type=int, default=8)
    args = parser.parse_args()
    folder = (ROOT / args.run).resolve()
    require(folder.parent == ROOT.resolve() and folder.is_dir(), "expected one REBUILD192 run")
    require(args.window > 0, "window must be positive")
    # The trainer appends episode rows one at a time, then logs the update.
    # Retry briefly across that write boundary, without dropping any tail rows.
    for attempt in range(5):
        try:
            rows, points, audit = snapshot(folder, args.window)
            break
        except (ValueError, FileNotFoundError):
            if attempt == 4 or (folder / "summary.json").exists():
                raise
            time.sleep(.35)
    out = folder / f"curves_{len(points)}_{args.window}"
    out.mkdir()
    returns(out, rows, points, audit)
    plot(out / "training.png", folder.name, rows, points, args.window, audit["status"])
    with (out / "updates.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=points[-1].keys())
        writer.writeheader()
        writer.writerows(points)
    (out / "audit.json").write_text(json.dumps(audit, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(out)


if __name__ == "__main__":
    main()
