"""Plot only recorded REBUILD180 costs. No simulator, interpolation of missing data or fitted trend."""
import argparse
from collections import defaultdict
from functools import lru_cache
import json
import math
from pathlib import Path

from PIL import Image, ImageColor, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[2] / "runs/results/REBUILD180"
INK, SOFT, GRID = "#122A40", "#46617A", "#D8E4ED"
COLORS = ("#006F77", "#BD5317", "#5848B1", "#AA326D", "#386097", "#517927")
W, LEFT, RIGHT, SCALE = 1740, 176, 1664, 2


def child(name):
    path = (ROOT / name).resolve()
    if path.parent != ROOT.resolve() or path.name != name:
        raise ValueError(f"Expected one local run or output name, got {name!r}")
    return path


def training(name):
    path = child(name) / "updates.jsonl"
    rows = [json.loads(v) for v in path.read_text("utf8").splitlines() if v.strip()]
    if not rows or [r["step"] for r in rows] != list(range(1, 1 + len(rows))):
        raise ValueError(f"Missing, duplicate or unordered training batches in {path}")
    total = 0
    for r in rows:
        total += r['length']
        if (r['length'] <= 0 or r['periods'] <= 0 or r['length'] % r['periods']
                or total != r['deployments'] or not 0 <= r['pending_10k'] <= r['length']):
            raise ValueError(f"Inconsistent deployment counters in {name} at step {r['step']}")
        if (not math.isfinite(r["mean_s"]) or r["mean_s"] < 0 or r["arrivals"] <= 0
                or r["completed"] != r["arrivals"]
                or not math.isclose(r["mean_s"] * r["arrivals"], r["total_delay_s"], abs_tol=.001)
                or not math.isclose(r["reward"], -r["mean_s"], abs_tol=1e-10, rel_tol=1e-8)):
            raise ValueError(f"Invalid all-request reward in {name} at step {r['step']}")
    return rows


def aggregate(rows):
    # Both fields already include the inherited cohort exactly once per trajectory.
    return math.fsum(r["total_delay_s"] for r in rows) / sum(r["arrivals"] for r in rows)


def evaluation(names, train):
    """Sum request seconds first. Refuse panels mixing different external inputs."""
    data = defaultdict(dict)
    for name in names:
        report = json.loads((child(name) / "summary.json").read_text("utf8"))
        source = report["source"]
        if source not in train or not report["complete"] or not report["flows"]:
            raise ValueError(f"Missing training source or incomplete evaluation in {name}")
        if report.get("ablate", "none") != "none":
            raise ValueError("Do not mix ablated policies into the development panel")
        for r in report["flows"]:
            key = source, r["step"]
            if (not r["complete"] or r["seed"] in data[key] or not 0 <= r["step"] <= len(train[source])
                    or r["arrived"] <= 0 or r["completed"] != r["arrived"]
                    or not math.isfinite(r["request_s"]) or r["request_s"] < 0):
                raise ValueError(f"Duplicated, invalid or unsettled evaluation in {name}")
            data[key][r["seed"]] = r
    panel = None
    results = defaultdict(dict)
    for (source, step), block in data.items():
        inputs = {s: (v["periods"], v["input_digest"], v["arrived"]) for s, v in block.items()}
        if panel is not None and panel != inputs:
            raise ValueError("Development seeds, horizons, external inputs or arrival counts differ")
        panel = inputs
        results[source][step] = (math.fsum(v["request_s"] for v in block.values())
                                 / sum(v["arrived"] for v in block.values()))
    return results, panel


@lru_cache(None)
def font(size, bold):
    for name in (("msyhbd.ttc" if bold else "msyh.ttc"), "NotoSansSC-VF.ttf",
                 "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"):
        try:
            return ImageFont.truetype(name, size * SCALE)
        except OSError:
            pass
    raise RuntimeError("Install Microsoft YaHei or Noto Sans CJK for Chinese plots")


def pale(color):
    return tuple(round(0.49 * n + 0.51 * 255) for n in ImageColor.getrgb(color))


def symlog(delay):
    return delay / 0.25 if delay <= 0.25 else 1 + math.log10(delay / 0.25)


def render(train, results, panel, *, experiment="REBUILD180", detail=""):
    colors = dict(zip(train, COLORS))
    longest = max(train.values(), key=len)
    n = len(longest)
    # Labels share x positions but count different things. Never count evaluation as training.
    counts = [0] + [r["deployments"] for r in longest]
    for rows in train.values():
        if [r["deployments"] for r in rows] != counts[1:len(rows)+1]:
            raise ValueError("Incompatible batch sizes. Render separate figures.")
    tick = max(1, next(m * 10**i for i in range(10) for m in (1, 2, 4, 5) if 10 * m * 10**i >= n))
    xticks = [x for x in range(0, n, tick) if n - x > tick * .48] + [n]
    raw = {key: [(r["step"], -r["reward"]) for r in rows] for key, rows in train.items()}
    smooth = {key: [(k, aggregate(rows[k-8:k])) for k in range(8, len(rows)+1)]
              for key, rows in train.items()}
    risk = {key: [(r["step"], r["pending_10k"]/r["length"]) for r in rows] for key, rows in train.items()}
    val = {key: sorted(points.items()) for key, points in results.items()}
    steps = sorted(set().union(*(v.keys() for v in results.values())))
    panels = [
        ("01   训练 Reward", "浅色为每批原值，深色为最近 8 批按请求量加权的均值。0 至 −0.25 秒为线性刻度，以下为对数刻度。", raw, 270),
        ("02   正常时延区间", "线性放大 Reward（毫秒）。上、下边缘的三角分别表示高于 −150 或低于 −350 毫秒的逐批原值。", raw, 248),
        ("03   严重积压比例", "每根柱表示该批周期末未完成请求过万的边界数占该批全部部署边界的比例。", risk, 108),
    ]
    if results:
        horizons = "、".join(str(v) for v in sorted(set(k[0] for k in panel.values())))
        panels.append(("04   共同场景评估", f"每点汇总同一组 {len(panel)} 条 {horizons} 周期评估流。{detail}自然结清后按请求量加权，纵轴刻度同图 01。", val, 230))
    table_h = math.ceil(len(steps) / 9) * (40 * (1 + len(results)) + 22)
    height = 222 + sum(134 + len(data)*(h+70) for _, _, data, h in panels) + table_h + 74
    im = Image.new("RGB", (W * SCALE, height * SCALE), "white")
    draw = ImageDraw.Draw(im)

    def pt(x, y):
        return round(x * SCALE), round(y * SCALE)

    def label(x, y, text, size=21, color=INK, bold=False, anchor="lm", limit=None):
        txt = str(text)
        f = font(size, bold)
        while limit and f.getlength(txt) > limit * SCALE and size > 12:
            size -= 1
            f = font(size, bold)
        if limit and f.getlength(txt) > limit * SCALE:
            raise ValueError(f"Label too long to display in full: {txt}")
        draw.text(pt(x, y), txt, font=f, fill=color, anchor=anchor)

    def line(x0, y0, x1, y1, color, width=1):
        draw.line((pt(x0, y0), pt(x1, y1)), fill=color, width=round(width * SCALE))

    def X(step):
        return LEFT + (RIGHT-LEFT) * step / n

    label(66, 43, "Agent-D   /   " + experiment, 24, COLORS[0], True)
    label(RIGHT, 43, "真实物理仿真    ·    从零训练", 22, SOFT, anchor="rm")
    label(64, 101, "部署策略的 Reward 变化", 43, INK, True)
    label(RIGHT, 101, "Reward = −全请求平均端到端时延（秒）     越接近 0 越好", 25, INK, anchor="rm")
    periods = {r["periods"] for rows in train.values() for r in rows}
    lanes = {r["length"] // r["periods"] for rows in train.values() for r in rows}
    setting = (f"每批 {next(iter(lanes))} 条轨迹 × {next(iter(periods))} 次部署。"
               if len(periods) == len(lanes) == 1 else "")
    label(66, 155, f"{setting}每批更新 Actor 一次，使用一轮在策略样本。横轴第二行给出累计计分部署次数，不含额外承接和评估。", 22, SOFT)
    line(66, 189, RIGHT, 189, GRID)
    y = 222
    for idx, (title, note, data, h) in enumerate(panels):
        label(66, y, title, 29, INK, True)
        label(RIGHT, y, note, 20, SOFT, anchor="rm", limit=1210)
        y += 31
        zoom, severe, dev = idx == 1, idx == 2, idx == 3
        if zoom:
            ticks = [.15, .20, .25, .30, .35]
        elif severe:
            ticks = [0., .5, 1.]
        else:
            largest = max(1., max(d for series in data.values() for _, d in series))
            ticks = [0., .25] + [10.**k for k in range(math.ceil(math.log10(largest))+1)]
        for key, values in data.items():
            color, rows = colors[key], train[key]
            y0, y1 = y+43, y+43+h
            def Y(d):
                if zoom:
                    return y0 + h * (d - .15) / .20
                if severe:
                    return y1 - h * d
                return y0 + h * symlog(d) / symlog(ticks[-1])

            line(LEFT, y+7, LEFT+31, y+7, color, 5)
            label(LEFT+44, y+7, key, 20, color, True, limit=640)
            if zoom:
                high = sum(d < .15 for _, d in values)
                low = sum(d > .35 for _, d in values)
                stat = f"高于窗口  {high} 批      低于窗口  {low} 批"
            elif severe:
                count = sum(r["pending_10k"] for r in rows)
                total = rows[-1]["deployments"]
                stat = f"过万边界 / 全部边界    {count:,} / {total:,}    ({count/total:.2%})"
            elif dev:
                stat = f"评估 {len(values)} 个检查点     第 {values[-1][0]} 次更新后  −{values[-1][1]:,.5f} s"
            else:
                stat = (f"{len(rows)} 次更新   /   {rows[-1]['deployments']:,} 次计分部署"
                        f"      末 {min(8, len(rows))} 批加权 Reward  −{aggregate(rows[-8:]):,.5f} s")
            label(RIGHT, y+7, stat, 19, SOFT, anchor="rm", limit=788)
            if not zoom and not severe:
                draw.rectangle((pt(LEFT, Y(.15)), pt(RIGHT, Y(.35))), fill="#EFF7F6")
            for t in xticks:
                line(X(t), y0, X(t), y1, "#EAF0F4")
            for d in ticks:
                yy = Y(d)
                line(LEFT, yy, RIGHT, yy, GRID if d else "#7D96AB")
                if severe:
                    txt = f"{d:.0%}"
                elif zoom:
                    txt = f"−{d*1000:.0f}"
                else:
                    txt = "0" if not d else f"−{d:.2f}" if d < 1 else f"−{d:,.0f}"
                label(LEFT-19, yy, txt, 18, SOFT, anchor="rm")
            if severe:
                bar = min(15, .78 * (RIGHT-LEFT) / n)
                for k, d in values:
                    if d:
                        line(X(k), y1, X(k), Y(d), color, max(.5, bar))
            else:
                if zoom and all(d > .35 for _, d in values):
                    label((LEFT+RIGHT)/2, y0+h*.36, "所有批次平均时延均超过 350 毫秒。", 22, SOFT, anchor="mm")
                series = [(values, False)] if dev else [(values, True), (smooth[key], False)]
                for pts, faint in series:
                    ink = pale(color) if faint else color
                    xy = [(X(k), Y(d)) for k, d in pts]
                    for (x, v), (u, w) in zip(xy, xy[1:]):
                        if max(v, w) < y0 or min(v, w) > y1:
                            continue
                        # Clip only to the detail viewport. Never bridge excluded observations.
                        a, b = (max(y0, min(y1, z)) for z in (v, w))
                        slope = (u-x)/(w-v) if v != w else 0.
                        line(x+(a-v)*slope, a, u+(b-w)*slope, b, ink, 1.4 if faint else 3.5)
                    for x, v in xy:
                        if y0-.001 <= v <= y1+.001:
                            r = 5 if dev else min(3, .38 * (RIGHT-LEFT)/n)
                            draw.ellipse((pt(x-r, v-r), pt(x+r, v+r)), fill=ink)
                        elif faint:
                            edge, dy = (y0-9, 8) if v < y0 else (y1+9, -8)
                            half = min(4, .42 * (RIGHT-LEFT)/n)
                            draw.polygon([pt(x, edge), pt(x-half, edge+dy), pt(x+half, edge+dy)], fill=color)
            y = y1+27
        label(LEFT-32, y+9, "Actor 更新", 18, INK, True, anchor="rm")
        label(LEFT-32, y+40, "累计计分步", 18, SOFT, anchor="rm")
        for t in xticks:
            label(X(t), y+9, t, 19, INK, True, anchor="mm")
            label(X(t), y+40, f"{counts[t]:,}", 18, SOFT, anchor="mm")
        y += 103
    for start in range(0, len(steps), 9):
        cols = steps[start:start+9]
        label(68, y, "评估 Reward（秒）", 20, SOFT, True)
        width = (RIGHT-360)/len(cols)
        for j, step in enumerate(cols):
            label(360+(j+.5)*width, y, f"第 {step} 次", 19, SOFT, anchor="mm")
        for key in train:
            if key not in results:
                continue
            y += 40
            label(68, y, key, 21, colors[key], True, limit=276)
            for j, step in enumerate(cols):
                value = results[key].get(step)
                txt = "—" if value is None else f"−{value:,.5f}"
                label(360+(j+.5)*width, y, txt, 20, colors[key], anchor="mm", limit=width-10)
        y += 62
    line(66, height-59, RIGHT, height-59, GRID)
    label(66, height-30, "所有失败均保留。起始积压请求的既有等待计入一次。深色均线从第 8 批开始。", 19, SOFT)
    label(RIGHT, height-30, "积压过万指周期边界未完成请求数 > 10,000。", 19, SOFT, anchor="rm")
    return im.resize((W, height), Image.Resampling.LANCZOS)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sources", nargs="+", required=True)
    parser.add_argument("--eval-runs", nargs="*", default=[])
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    if not 1 <= len(set(args.sources)) == len(args.sources) <= len(COLORS):
        parser.error("Provide one to six distinct training sources")
    out = child(args.output)
    if out.suffix.lower() != ".png":
        parser.error("Output must be a PNG filename within the REBUILD180 results folder")
    runs = {s: training(s) for s in args.sources}
    img = render(runs, *evaluation(args.eval_runs, runs))
    img.save(out, dpi=(180, 180))
    print(out)
