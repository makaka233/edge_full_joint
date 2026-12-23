"""Audit the archived REBUILD148 run offline. No environment creation or parameter loading."""
import csv
import hashlib
import json
import os
import sys
from collections import Counter, defaultdict
from pathlib import Path
from zipfile import ZipFile

import numpy as np

sys.path.insert(0, str(Path.cwd()))
from training.environment import CURRENT_ENGINE, load_library, read_catalog, read_routes
from training.learning import reward
from training.rollout import assess, pairing, screen, summarize, unpack

BASE = Path("runs/results/REBUILD148")
ZIP = BASE / "REBUILD148-results-20261223-145156.zip"
OUT = BASE / "audit-99abb7"
HIGH = 73350
SHA = "0a1c8ae7780e9ace5b463c692a27e03cbd58a79c98835b0ec9cb68f48f3e33a0"
COMMIT = "b6b20ec577ce89c4ea631ce9b759dfb0a5d26879"


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def table(name, rows):
    with (OUT / (name + ".csv")).open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=rows[0])
        w.writeheader()
        w.writerows(rows)


def read_archive():
    assert digest(ZIP) == SHA
    with ZipFile(ZIP) as z:
        assert len(set(z.namelist())) == len(z.namelist()) == 542 and z.testzip() is None
        base = "run-20261223-115730-99abb7/"
        status = json.loads(z.read(base + "status.json"))
        cfg, version = status["config"], status["version"]
        assert status["state"] == "done" and version["commit"] == COMMIT
        assert cfg == json.loads(Path("configs/deployment.json").read_bytes())
        assert all(digest(k) == v for k, v in version["source"].items())
        assert digest(CURRENT_ENGINE) == version["engine"] == cfg["engine_sha256"]
        data = {}
        for line in z.read(base + "metrics.jsonl").splitlines():
            m = json.loads(line)
            key = s, kind, u = m["seed"], m["kind"], m["update"]
            d = json.loads(z.read(base + f"{s}-{kind}-{u:04}.json"))
            assert key not in data and m == d["metrics"]
            data[key] = d
        assert len(data) == 538
    return status, data


def layout(v):
    x = unpack(v["packed"])
    assert x.sum(1).tolist() == v["copies"] and min(v["copies"]) >= 1
    return x


def train_summary(s, data, catalog, pairs, stages, trends):
    history, events, metrics = {}, [], []
    for u in range(1, 257):
        d = data[s, "train", u]
        m = d["metrics"]
        metrics.append(m)
        assert len(d["transitions"]) == 4
        for t, window in enumerate(d["transitions"]):
            assert len(window) == 8
            for lane, v in enumerate(window):
                prior = history.get(lane)
                carry = prior is not None and not prior["terminal"]
                assert v["period"] == (prior["period"] + 1 if carry else 1)
                if carry:
                    assert v["seed"] == prior["seed"]
                assert v["risk"] == bool(v["reason"])
                assert v["terminal"] == (v["risk"] or v["settled"])
                assert reward(v["delta"], v["risk"]) == v["reward"]
                events.append(dict(v, update=u, offset=t,
                                   start=prior["pending"] if carry else 0))
                history[lane] = v
        batch = events[-32:]
        assert sum(v["risk"] for v in batch) == m["risk"]
        assert np.isclose(np.mean([v["reward"] for v in batch]), m["reward"])
        assert np.isclose(sum(v["delta"] for v in batch), m["residence_s"])
        assert sum(v["arrivals"] for v in batch) == m["arrivals"]
        trends.append(dict(model=s, update=u, reward=m["reward"], risk=m["risk"],
                           seconds=m["residence_s"]/m["arrivals"], copies=m["copies"],
                           grad=m["grad"], value_loss=m["value_loss"], **m["grad_by_head"]))

    x = np.stack([layout(v) for v in events])
    counts = x.sum(2)
    stops = [v for v in events if v["risk"]]
    result = dict(steps=len(events), risk=len(stops), reasons=dict(Counter(v["reason"] for v in stops)),
                  settled=sum(v["settled"] for v in events), max_period=max(v["period"] for v in events),
                  unfinished=sum(not v["terminal"] for v in history.values()),
                  clipped=sum(m["grad"] > 1 for m in metrics))
    cells = []
    for label, sl in [("early", slice(0, 2048)), ("late", slice(-2048, None))]:
        a, n, g = events[sl], counts[sl], x[sl]
        delta = np.array([v["delta"] for v in a])
        returns = np.array([v["reward"] for v in a])
        bad = np.array([v["risk"] or v["delta"] >= 10*v["arrivals"] for v in a])
        high = [v for v in a if v["risk"] and v["start"] >= HIGH]
        for j in range(22):
            stages.append(dict(model=s, block=label, service=int(catalog.stages[j, 0])+1,
                               row=j+1, copies=n[:, j].mean(), single=(n[:, j] == 1).mean(),
                               **{f"n{k}": int((n[:, j] == k).sum()) for k in range(1, 33)}))
        cell = defaultdict(Counter)
        for j, k in pairs:
            overlap = (g[:, j] & g[:, k]).any(1)
            for left, right, same in zip(n[:, j], n[:, k], overlap):
                cell[j, int(left), int(right)][bool(same)] += 1
        cells.append(cell)
        block = metrics[:64] if label == "early" else metrics[-64:]
        result[label] = dict(reward=returns.mean(), risk=sum(v["risk"] for v in a),
                             prev_high=len(high), first_step_high=sum(v["offset"] == 0 for v in high),
                             shrinking=sum(v["pending"] < v["start"] for v in high),
                             copies=n.sum(1).mean(), singleton=(n == 1).sum(1).mean(),
                             has_single=(n == 1).any(1).mean(),
                             fast=g[:, :, catalog.nodes[:, 0] == 27].sum()/g.sum(),
                             colocated=sum(c[True] for c in cell.values())/(len(a)*len(pairs)),
                             heavy=bad.mean(), heavy_area=delta[bad].sum()/delta.sum(),
                             heavy_reward=returns[bad].sum()/returns.sum(),
                             seconds=delta.sum()/sum(v["arrivals"] for v in a),
                             value_loss=np.mean([m["value_loss"] for m in block]),
                             gradients={k: np.mean([m["grad_by_head"][k] for m in block])
                                        for k in block[0]["grad_by_head"]})
    # Match aggregate frequencies for the same adjacent stage pair and both replica counts.
    weights = {k: min(cells[0][k].total(), cells[1][k].total()) for k in cells[0].keys() & cells[1].keys()}
    result["common_pairs"] = sum(weights.values())
    result["matched_colocation"] = [
        sum(w*c[k][True]/c[k].total() for k, w in weights.items())/sum(weights.values()) for c in cells]
    return result


def exposure(step, pairs, routes):
    """Intersect fixed paths over all host pairs, without estimating actual traffic."""
    hosts = [np.flatnonzero(r) for r in layout(step)]
    return [(i+1, j+1, int(e), business) for (i, j), business in pairs.items()
            for e in np.flatnonzero(routes[hosts[i]][:, hosts[j]].all((0, 1)))]


def trace(s, row, pairs, routes, records):
    steps = row["steps"]
    j = len(steps)-1
    assert steps[j]["risk"]["reason"] == 2 and steps[j]["report"]["pending"] >= HIGH
    while j and steps[j-1]["report"]["pending"] >= HIGH:
        j -= 1
    before, area, arrived = 0, 0, 0
    for t, step in enumerate(steps):
        r, f = step["report"], step["risk"]
        span = r["time"] - t*7200
        delta = f["area"] - area
        edge = step["links"]["busiest"]
        paths = exposure(step, pairs, routes)
        match = [f"{i}>{k}" for i, k, e, _ in paths if e == edge]
        services_by_edge = defaultdict(set)
        for _, _, e, business in paths:
            services_by_edge[e].add(business)
        services = step.get("service_area")
        if services is not None:
            assert np.isclose(sum(services), delta, rtol=1e-7, atol=.001)
        if f["reason"]:
            assert np.isclose(f["high"], 3600)
        records.append(dict(model=s, scenario=row["seed"], period=t+1, seconds=span,
                            pending_in=before, pending_out=r["pending"], high_s=f["high"],
                            onset=t == j, risk=f["reason"], copies=sum(step["copies"]),
                            single=step["copies"].count(1), cpu=step["cpu"]["busiest"],
                            cpu_busy=step["cpu"]["busy"]/span, link=edge,
                            link_busy=step["links"]["busy"]/span, constrained=bool(paths),
                            shared_path=any(len(v) >= 2 for v in services_by_edge.values()),
                            busiest_shared_path=len(services_by_edge[edge]) >= 2,
                            link_matches=" ".join(match), reward=reward(delta, bool(f["reason"])),
                            area=delta, arrivals=r["arrived"]-arrived,
                            burden=delta/(r["arrived"]-arrived),
                            service=1+int(np.argmax(services)) if services else None,
                            share=max(services)/sum(services) if services else None))
        before, area, arrived = r["pending"], f["area"], r["arrived"]
    return records[-len(steps)+j]


def evaluate(status, data, pairs, routes, dev, records, failures):
    cfg = status["config"]
    traces, comparisons = [], []
    calls = Counter()
    for s in cfg["seeds"]:
        for kind, points in [("dev", [0]+cfg["checkpoints"]), ("holdout", [0, 256])]:
            for u in points:
                d = data[s, kind, u]
                rows, m = d["rows"], d["metrics"]
                horizon = cfg["horizon"] if kind == "dev" else 168
                assert [r["seed"] for r in rows] == cfg["development_seeds" if kind == "dev" else "test_seeds"]
                for r in rows:
                    calls[kind] += len(r["steps"])
                    assert r == summarize(r["seed"], r["rep"], r["steps"], horizon)
                    traces.append((r["seed"], r["steps"]))
                    for v in r["steps"]:
                        layout(v)
                assert all(m[k] == v for k, v in screen(rows).items())
                if kind == "dev":
                    dev.append({k: v for k, v in m.items() if k not in ("change", "previous")})
        initial, final = [data[s, "holdout", u]["rows"] for u in (0, 256)]
        assert assess(initial, final, cfg["test_seeds"]) == status["assessment"][str(s)]
        for a, b in zip(initial, final):
            item = trace(s, b, pairs, routes, records)
            failures.append(dict(model=s, scenario=a["seed"], initial_h=a["seconds"]/3600,
                                 final_h=b["seconds"]/3600, stop_period=len(b["steps"]),
                                 start_period=item["period"], before=item["pending_in"],
                                 after=item["pending_out"], final_pending=b["pending"],
                                 high_s=item["high_s"], copies=item["copies"], single=item["single"],
                                 link=item["link"], link_matches=item["link_matches"]))
    pairing(traces)
    for u in [0]+cfg["checkpoints"]:
        for a, b in zip(*(data[s, "dev", u]["rows"] for s in cfg["seeds"])):
            if a["failed"] or b["failed"]:
                continue
            ra, rb = [np.mean([reward(v, False) for v in np.diff([0]+[t["risk"]["area"] for t in r["steps"]])])
                      for r in (a, b)]
            comparisons.append(dict(update=u, scenario=a["seed"], seconds1=a["sum_s"],
                                    seconds2=b["sum_s"], reward1=ra, reward2=rb,
                                    reversed=bool((ra-rb)*(a["sum_s"]-b["sum_s"]) > 0)))
    table("reward_comparison", comparisons)
    return dict(calls=dict(calls), comparisons=len(comparisons),
                reversals=sum(c["reversed"] for c in comparisons))


def profile(items):
    return dict(n=len(items), match=sum(bool(r["link_matches"]) for r in items),
                any_constrained=sum(r["constrained"] for r in items),
                shared_path=sum(r["shared_path"] for r in items),
                busiest_shared_path=sum(r["busiest_shared_path"] for r in items),
                cpu99=sum(r["cpu_busy"] >= .99 for r in items),
                busy99=sum(r["link_busy"] >= .99 for r in items),
                copies=np.median([r["copies"] for r in items]),
                single=np.median([r["single"] for r in items]),
                single_range=[f(r["single"] for r in items) for f in [min, max]])


def main():
    if not __debug__:
        raise RuntimeError("Keep audit assertions enabled")
    status, data = read_archive()
    OUT.mkdir(exist_ok=True)
    dll = load_library()
    catalog, routes = read_catalog(dll), read_routes(dll).astype(bool)
    pairs = {(i, i+1): int(catalog.stages[i, 0])+1 for i in range(21)
             if catalog.stages[i, 0] == catalog.stages[i+1, 0]}
    stages, trends, dev, records, failures = [], [], [], [], []
    seeds = status["config"]["seeds"]
    result = dict(sha256=SHA, commit=COMMIT, calls=status["calls"], run_seconds=status["elapsed"])
    result["train"] = {s: train_summary(s, data, catalog, pairs, stages, trends) for s in seeds}
    result["eval"] = evaluate(status, data, pairs, routes, dev, records, failures)
    assert result["calls"] == len(trends)*32 + sum(result["eval"]["calls"].values())
    onset = [r for r in records if r["onset"]]
    low = [r for r in records if max(r["pending_in"], r["pending_out"]) < HIGH]
    result["onset"] = profile(onset)
    result["low"] = profile(low)
    carry = [f for f in failures if f["stop_period"] > f["start_period"]]
    result["holdout"] = dict(initial_h=np.mean([f["initial_h"] for f in failures]),
                             final_h=np.mean([f["final_h"] for f in failures]),
                             later=sum(f["final_h"] > f["initial_h"] for f in failures),
                             start_at_most_145=sum(f["before"] <= 145 for f in failures),
                             carry=len(carry), shrinking=sum(f["final_pending"] < f["after"] for f in carry))
    result["earlier_recovery"] = sum(r["pending_in"] >= HIGH > r["pending_out"] for r in records)
    result["complete_periods"] = dict(Counter(
        "under1" if r["burden"] < 1 else "under10" if r["burden"] < 10 else "atLeast10"
        for r in records if not r["risk"]))
    for k, v in [("stages", stages), ("training", trends), ("dev", dev),
                 ("final_periods", records), ("stops", failures)]:
        table(k, v)
    (OUT / "summary.json").write_text(json.dumps(result, indent=2, allow_nan=False), encoding="utf-8")
    plots(seeds, trends, dev, failures)


def plots(seeds, trends, dev, failures):
    os.environ["MPLCONFIGDIR"] = str((OUT / "mpl").resolve())
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.family": ["Microsoft YaHei", "DejaVu Sans"],
                         "axes.spines.top": False, "axes.spines.right": False,
                         "axes.spines.left": False, "axes.spines.bottom": False,
                         "axes.unicode_minus": False, "font.size": 10})
    colors = ["#006d77", "#bf4f24"]
    fig, axs = plt.subplots(3, 2, figsize=(13, 11))
    fig.subplots_adjust(left=.08, right=.96, hspace=.62, wspace=.22, top=.87, bottom=.1)
    fig.text(.06, .95, "REBUILD148    从零训练的奖励、时延与停算", fontsize=19, weight="bold")
    fig.text(.06, .91, "每组 256 次更新    /    训练图浅线为原始值，深线为最近 16 次更新的统计    /    开发集按实际检查点绘制")
    for ax, title in zip(axs.flat, ["平均即时奖励", "训练期每个到达请求分摊的已发生时间（秒）",
                                    "每张图平均副本总数", "每 32 次训练推进中的停算次数",
                                    "走满四期的开发轨迹分摊时间（秒）", "8 条开发轨迹中触发停算的条数"]):
        ax.set_title(title, loc="left", pad=10, fontsize=12, weight="bold")
        ax.grid(axis="y", alpha=.22)
        ax.set_xticks(range(0, 257, 32))
        ax.set_xlim(-2, 258)
    for s, color in zip(seeds, colors):
        tr = [m for m in trends if m["model"] == s]
        for ax, key in zip(axs.flat, ["reward", "seconds", "copies", "risk"]):
            y = np.array([m[key] for m in tr])
            ax.plot(range(1, 257), y, color=color, alpha=.23, lw=.9)
            ax.plot(range(16, 257), np.convolve(y, np.ones(16)/16, "valid"),
                    color=color, label=str(s), lw=2)
        d = [m for m in dev if m["seed"] == s]
        for ax, key in zip(axs[2], ["weighted_s", "risk"]):
            ax.plot([m["update"] for m in d], [m[key] for m in d], color=color,
                    marker="o", ms=4, lw=1.6, label=str(s))
            ax.set_xlabel("更新次数")
    axs[0, 0].legend(ncol=2, frameon=False)
    axs[2, 1].set_ylim(-.1, 8.2)
    fig.text(.06, .024, "训练时间含停算前的部分期，曲线按各批的分摊值取均值。开发时间排除停算轨迹，每个时点的样本可能不同。两者都不能代替两周结清时延。", fontsize=9)
    fig.savefig(OUT / "learning.png", dpi=160)
    plt.close(fig)
    fig, ax = plt.subplots(figsize=(11, 8))
    fig.subplots_adjust(left=.22, top=.84, bottom=.13, right=.94)
    fig.text(.07, .935, "两周验收    16 条末轮轨迹全部提前停算", fontsize=18, weight="bold")
    fig.text(.07, .88, "灰点为初始模型，彩色点为第 256 次更新后。横轴只显示前 70 小时，完整目标为 336 小时。")
    order = sorted(failures, key=lambda r: (r["scenario"], r["model"]))
    for i, r in enumerate(order):
        a, b = r["initial_h"], r["final_h"]
        color = colors[seeds.index(r["model"])]
        ax.plot([a, b], [i, i], color=color, alpha=.45, lw=2)
        ax.scatter([a, b], [i, i], c=["#81909a", color], s=48, zorder=3)
        ax.text(b+1.2, i, f"{b:.2f}", va="center", color=color)
    ax.set_yticks(range(16), [f"{r['scenario']}   /   {r['model']}" for r in order])
    ax.invert_yaxis()
    ax.set_xlim(0, 70)
    ax.set_xlabel("触发停算时已经过的仿真小时")
    ax.grid(axis="x", alpha=.22)
    fig.text(.045, .84, "场景编号   /   模型种子", fontsize=10)
    fig.text(.07, .035, "每个场景的两组模型共用外生输入和抽样随机数。配对结果只描述这 8 个场景。")
    fig.savefig(OUT / "stops.png", dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    main()
