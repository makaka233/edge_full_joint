"""Analyze saved REBUILD160 evidence, including incomplete live experiments.

Run from the project root: python -B research/REBUILD160/analyze.py --run PATH
No simulation, policy inference, checkpoint loading, interpolation or smoothing.
"""
import argparse
import csv
import hashlib
import json
import math
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
import re

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.ticker import MaxNLocator
import numpy as np


PATTERN = re.compile(r"^(\d+)-(train|dev)-(\d{4})\.json$|^(\d+)-(test|initial|final|repeat)\.json$")
COLORS = ["#2563a6", "#dc7b24", "#498a51", "#934d9c"]


def write_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False)+"\n", encoding="utf-8")


def write_csv(path, rows):
    keys = list(dict.fromkeys(key for row in rows for key in row))
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, keys)
        writer.writeheader()
        writer.writerows(rows)


def ratio(a, b):
    return float(a/b) if b else None


def decode(packed):
    bits = np.unpackbits(np.frombuffer(bytes.fromhex(packed), dtype=np.uint8))
    if bits.size != 704:
        raise ValueError("deployment must contain exactly 704 bits")
    return bits.reshape(22, 32)


def reward(row):
    if row["status"] == "risk":
        return -1.+.5*min(row["seconds"]/(7200*row["horizon"]), 1.)
    if row["status"] in ("window", "settled") and row["arrivals"]:
        return 1./(1.+math.log1p(row["area"]/row["arrivals"]))
    return None


def load(run):
    status = json.loads((run/"status.json").read_bytes())
    batches, episodes, decisions, pairs, manifest, warnings = [], [], [], [], [], []
    matrices = {}
    for path in sorted(run.glob("*.json")):
        match = PATTERN.fullmatch(path.name)
        if not match:
            continue
        raw = path.read_bytes()
        try:
            source = json.loads(raw)
        except json.JSONDecodeError as exc:
            warnings.append(dict(file=path.name, reason="not yet a complete JSON snapshot", error=str(exc)))
            continue
        seed = int(match[1] or match[4])
        phase = match[2] or match[5]
        update = int(match[3]) if match[3] else status["config"].get("updates")
        tag = path.stem
        rows = source["rows"]
        stored = source["metrics"]
        selected, row_rewards = [], []
        totals = Counter()
        outcome = Counter()
        for row in rows:
            if not row["steps"]:
                raise ValueError(f"{tag}: complete batch contains an empty episode")
            last = row["steps"][-1]["report"]
            if (last["arrived"] != row["arrivals"] or last["pending"] != row["pending"]
                    or last["arrived"] != last["completed"]+last["pending"]
                    or not math.isclose(last["delay"]+last["age"], row["area"], rel_tol=1e-8, abs_tol=1e-6)):
                raise ValueError(f"{tag}: request/residence accounting mismatch")
            outcome[row["status"]] += 1
            for key, value in (("arrivals", last["arrived"]), ("completed", last["completed"]),
                               ("pending", last["pending"]), ("completed_delay", last["delay"]),
                               ("unfinished_age", last["age"]), ("area", row["area"])):
                totals[key] += value
            r = reward(row)
            row_rewards.append(r)
            episodes.append(dict(tag=tag, model_seed=seed, phase=phase, update=update,
                                 scenario=row["seed"], draw=row.get("rep", row.get("draw", 0)),
                                 horizon=row["horizon"], status=row["status"], seconds=row["seconds"],
                                 arrivals=last["arrived"], completed=last["completed"], pending=last["pending"],
                                 observed_residence_seconds=row["area"], completed_delay_seconds=last["delay"],
                                 unfinished_age_seconds=last["age"], observed_residence_per_arrival_s=ratio(row["area"], last["arrived"]),
                                 completed_requests_mean_s=ratio(last["delay"], last["completed"]), reward=r,
                                 severe=bool(row["severe"]), native_risk=row["status"] == "risk"))
            for step in row["steps"]:
                if not step.get("policy_called", "policy" in step):
                    continue
                policy = step["policy"]
                matrix = decode(step["packed"])
                counts = matrix.sum(1).tolist()
                if step["packed"] != policy["emitted"] or counts != policy["counts"] or counts != step["copies"]:
                    raise ValueError(f"{tag}: emitted matrix/counts differ from saved policy")
                selected.append(matrix)
                decisions.append(dict(tag=tag, model_seed=seed, phase=phase, update=update,
                                      scenario=row["seed"], draw=row.get("rep", row.get("draw", 0)),
                                      period=step["period"], copies=int(matrix.sum()), singles=counts.count(1),
                                      free_placements=int(policy["free_placements"]),
                                      free_fraction=ratio(policy["free_placements"], matrix.sum()),
                                      quantity_log_probability=policy["quantity_lp"],
                                      placement_log_probability=policy["placement_lp"],
                                      packed=step["packed"], **{f"K_{i}": int(k) for i, k in enumerate(counts)}))
        if not selected:
            raise ValueError(f"{tag}: no executed policy decisions")
        tensor = np.stack(selected)
        matrices[tag] = tensor
        free = [d["free_placements"] for d in decisions if d["tag"] == tag]
        copies = tensor.sum((1, 2))
        metric = dict(tag=tag, model_seed=seed, phase=phase, update=update, episodes=len(rows),
                      horizons=";".join(map(str, sorted({r["horizon"] for r in rows}))), decisions=len(selected),
                      reward=float(np.mean(row_rewards)) if all(r is not None for r in row_rewards) else None,
                      observed_residence_per_arrival_s=ratio(totals["area"], totals["arrivals"]),
                      completed_requests_mean_s=ratio(totals["completed_delay"], totals["completed"]),
                      pending=int(totals["pending"]), arrivals=int(totals["arrivals"]), completed=int(totals["completed"]),
                      observed_residence_seconds=float(totals["area"]),
                      unfinished_age_seconds=float(totals["unfinished_age"]),
                      copies=float(copies.mean()), single=float((tensor.sum(2) == 1).sum(1).mean()),
                      free_placements=float(np.mean(free)), free_fraction=float(sum(free)/copies.sum()),
                      severe=float(np.mean([r["severe"] for r in rows])),
                      protected_stop_fraction=outcome["risk"]/len(rows),
                      under_one=sum(r["status"] in ("window", "settled") and r["area"]/r["arrivals"] < 1
                                    for r in rows)/len(rows),
                      naturally_settled=outcome["settled"] == len(rows),
                      full_population_end_to_end_mean_s=ratio(totals["area"], totals["arrivals"])
                      if outcome["settled"] == len(rows) else None,
                      **{f"status_{key}": outcome[key] for key in ("window", "risk", "settled", "interrupted")},
                      **{f"K_{i}": float(value) for i, value in enumerate(tensor.sum(2).mean(0))})
        for key in ("reward", "observed_residence_per_arrival_s", "completed_requests_mean_s", "pending", "copies",
                    "single", "free_placements", "severe", "under_one", "protected_stop_fraction"):
            observed, expected = metric[key], stored.get(key)
            if observed is None and expected is None:
                continue
            if observed is None or expected is None or not math.isclose(observed, expected, rel_tol=1e-8, abs_tol=1e-8):
                raise ValueError(f"{tag}: independently recomputed {key} differs: {observed} vs {expected}")
        for key in ("quantity_gradient", "placement_gradient"):
            metric[key] = stored.get(key)
        batches.append(metric)
        grouped = {(r["seed"], r.get("rep", r.get("draw", 0))): r for r in rows}
        for (scenario, draw), left in grouped.items():
            if draw % 2 or (scenario, draw+1) not in grouped:
                continue
            right = grouped[scenario, draw+1]
            a, b = left["steps"][0], right["steps"][0]
            if "policy" not in a or "policy" not in b:
                continue
            x, y = decode(a["packed"]), decode(b["packed"])
            ra, rb = a["report"], b["report"]
            av, bv = ratio(ra["delay"]+ra["age"], ra["arrived"]), ratio(rb["delay"]+rb["age"], rb["arrived"])
            same_count = np.array_equal(x.sum(1), y.sum(1))
            pairs.append(dict(tag=tag, model_seed=seed, phase=phase, update=update, scenario=scenario,
                              left_draw=draw, right_draw=draw+1,
                              same_quantity_plan=a["policy"]["plan"] == b["policy"]["plan"],
                              same_per_stage_counts=bool(same_count), emitted_bytes_equal=a["packed"] == b["packed"],
                              bit_hamming=int(np.count_nonzero(x != y)),
                              relocated_replicas=int(np.count_nonzero(x != y)//2) if same_count else None,
                              left_seconds=ra["time"], right_seconds=rb["time"],
                              equal_exposure_time=math.isclose(ra["time"], rb["time"], abs_tol=1e-8),
                              left_arrivals=ra["arrived"], right_arrivals=rb["arrived"],
                              equal_arrivals=ra["arrived"] == rb["arrived"],
                              equal_state_stamp=a.get("stamp") == b.get("stamp"),
                              left_native_risk=a["risk"]["reason"], right_native_risk=b["risk"]["reason"],
                              left_observed_residence_s=av, right_observed_residence_s=bv,
                              absolute_observed_residence_difference_s=abs(av-bv) if av is not None and bv is not None else None))
        manifest.append(dict(file=path.name, sha256=hashlib.sha256(raw).hexdigest(), bytes=len(raw)))
    batches.sort(key=lambda row: (row["model_seed"], row["phase"], row["update"]))
    return status, batches, episodes, decisions, pairs, matrices, manifest, warnings


def configure_font():
    for name in ("msyh.ttc", "msyh.ttf", "simhei.ttf"):
        path = Path("C:/Windows/Fonts")/name
        if path.exists():
            font_manager.fontManager.addfont(str(path))
            family = font_manager.FontProperties(fname=str(path)).get_name()
            plt.rcParams["font.family"] = family
            break
    else:
        family = "DejaVu Sans"
    plt.rcParams.update({"axes.unicode_minus": False, "font.size": 9, "axes.titlesize": 11,
                         "axes.labelsize": 9, "legend.fontsize": 8, "pdf.fonttype": 42,
                         "axes.spines.top": False, "axes.spines.right": False})
    return family


def save_figure(fig, out, name, note):
    fig.set_layout_engine("constrained", rect=(0, .055, 1, .945))
    fig.text(.02, .012, note, fontsize=8, color="#555555", va="bottom")
    fig.savefig(out/(name+".png"), dpi=180, bbox_inches="tight")
    fig.savefig(out/(name+".pdf"), bbox_inches="tight")
    plt.close(fig)


def trends(out, batches, seeds, phase):
    fig, axes = plt.subplots(3, 2, figsize=(13, 10), layout="constrained")
    title = "训练批次" if phase == "train" else "固定开发集"
    fig.suptitle(f"REBUILD160 · {title} · 全部已保存数据（无平滑）", fontsize=15)
    for j, seed in enumerate(seeds):
        records = sorted((r for r in batches if r["model_seed"] == seed and r["phase"] == phase), key=lambda r:r["update"])
        if not records:
            continue
        color, x = COLORS[j % len(COLORS)], [r["update"] for r in records]
        def line(ax, key, label, style="-"):
            ax.plot(x, [r[key] for r in records], style, marker="o", markersize=3, linewidth=1.1,
                    color=color, label=f"{seed} {label}")
        line(axes[0, 0], "reward", "奖励")
        line(axes[0, 1], "observed_residence_per_arrival_s", "全部已到达 A/N")
        line(axes[0, 1], "completed_requests_mean_s", "已完成请求均值", "--")
        line(axes[1, 0], "copies", "副本总数")
        line(axes[1, 1], "single", "单副本阶段数")
        line(axes[2, 0], "under_one", "窗口 A/N < 1s")
        line(axes[2, 0], "severe", "严重失败", "--")
        line(axes[2, 0], "protected_stop_fraction", "原生保护停算", ":")
        line(axes[2, 1], "free_fraction", "可选择位置副本占比")
    titles = [("真实记录的奖励", "奖励"), ("驻留量与完成时延：不排除失败", "秒（对数坐标）"),
              ("每次实际部署的平均副本数", "副本"), ("每次部署的平均单副本阶段数", "阶段"),
              ("质量与失败比例：分母包含全部轨迹", "轨迹比例"), ("非确定位置选择的占比", "副本占比")]
    for ax, (subtitle, ylabel) in zip(axes.flat, titles):
        ax.set(title=subtitle, xlabel="训练更新", ylabel=ylabel)
        ax.xaxis.set_major_locator(MaxNLocator(integer=True))
        ax.grid(alpha=.2)
        if ax.lines:
            ax.legend(loc="best")
    axes[0, 1].set_yscale("log")
    axes[2, 0].set_ylim(-.03, 1.03)
    axes[2, 1].set_ylim(-.03, 1.03)
    save_figure(fig, out, f"{phase}_trends", "A/N 是截至观察停止的驻留量，包含未完成请求年龄；未自然结清时不是最终全部请求 E2E。训练中尚未保存的数据不补齐。")


def backlog_plot(out, batches, seeds):
    fig, axes = plt.subplots(2, 2, figsize=(13, 7.8), layout="constrained")
    for row, phase in enumerate(("train", "dev")):
        for j, seed in enumerate(seeds):
            own = sorted((r for r in batches if r["model_seed"] == seed and r["phase"] == phase), key=lambda r:r["update"])
            if not own:
                continue
            x, color = [r["update"] for r in own], COLORS[j % 4]
            axes[row, 0].plot(x, [r["pending"] for r in own], "-o", markersize=3, linewidth=1,
                              color=color, label=str(seed))
            axes[row, 1].plot(x, [r["free_placements"] for r in own], "-o", markersize=3, linewidth=1,
                              color=color, label=f"{seed} 非确定位置选择数")
            axes[row, 1].plot(x, [r["copies"] for r in own], "--", linewidth=1,
                              color=color, label=f"{seed} 总副本数")
        label = "训练" if phase == "train" else "固定开发集"
        axes[row, 0].set(title=label+" · 未完成请求总数", ylabel="请求数（symlog）")
        axes[row, 0].set_yscale("symlog", linthresh=10)
        axes[row, 1].set(title=label+" · 每次部署的位置选择数", ylabel="平均副本数")
    for ax in axes.flat:
        ax.set_xlabel("训练更新")
        ax.xaxis.set_major_locator(MaxNLocator(integer=True))
        ax.grid(alpha=.2)
        if ax.lines:
            ax.legend()
    fig.suptitle("未完成请求与位置决策自由度 · 无平滑", fontsize=15)
    save_figure(fig, out, "backlog_and_freedom", "未完成请求包含所有已记录轨迹的停止端点；训练与开发集批次大小不同，不直接比较请求总数。free_placements 是记录的非确定位置选择数。")


def counts_plot(out, batches, seeds, config):
    fig, axes = plt.subplots(len(seeds), 2, figsize=(14, 4.3*len(seeds)), squeeze=False, layout="constrained")
    vmax = max((r[f"K_{i}"] for r in batches for i in range(22)), default=1)
    for row, seed in enumerate(seeds):
        for col, phase in enumerate(("train", "dev")):
            xs = list(range(1, config["updates"]+1)) if phase == "train" else config["checkpoints"]
            data = np.full((22, len(xs)), np.nan)
            for item in batches:
                if item["model_seed"] == seed and item["phase"] == phase and item["update"] in xs:
                    data[:, xs.index(item["update"])] = [item[f"K_{i}"] for i in range(22)]
            ax = axes[row, col]
            cmap = plt.get_cmap("viridis").copy()
            cmap.set_bad("#eeeeee")
            im = ax.imshow(data, aspect="auto", interpolation="nearest", vmin=0, vmax=vmax, cmap=cmap)
            stride = max(1, len(xs)//12)
            ax.set_xticks(range(0, len(xs), stride), [xs[i] for i in range(0, len(xs), stride)])
            ax.set_yticks(range(0, 22, 2))
            ax.set(title=f"{seed} · {'训练' if phase == 'train' else '固定开发集'}", xlabel="记录的更新编号", ylabel="服务阶段（从 0 编号）")
    fig.colorbar(im, ax=axes.ravel().tolist(), label="每次部署的阶段平均副本数", shrink=.8)
    fig.suptitle("每个服务阶段的数量分布 · 灰色为尚无记录", fontsize=15)
    save_figure(fig, out, "stage_counts", "每列为一个实际保存批次的全部部署均值；开发集列按记录编号排列。这里没有插值、平滑或挑选阶段。")


def pair_plot(out, pairs, seeds):
    fig, axes = plt.subplots(len(seeds), 2, figsize=(13, 4.2*len(seeds)), squeeze=False, layout="constrained")
    for row, seed in enumerate(seeds):
        records = [p for p in pairs if p["model_seed"] == seed and p["phase"] == "train"]
        if not records:
            for ax in axes[row]:
                ax.text(.5, .5, "尚无训练配对记录", transform=ax.transAxes, ha="center")
                ax.set_axis_off()
            continue
        for col, (key, title, ylabel) in enumerate((("bit_hamming", "实际部署二进制位差异", "不同的 matrix bits"),
                                                  ("absolute_observed_residence_difference_s", "首周期 A/N 的绝对差", "秒（symlog）"))):
            ax = axes[row, col]
            for same, marker, color in ((True, "o", COLORS[row % 4]), (False, "x", "#b63135")):
                selected = [p for p in records if p[key] is not None and
                            (p["equal_exposure_time"] and p["equal_arrivals"]) == same]
                ax.scatter([p["update"] for p in selected], [p[key] for p in selected], s=15, alpha=.45,
                           marker=marker, color=color, label="相同时间与到达数" if same else "暴露时间或到达数不同")
            grouped = defaultdict(list)
            for p in records:
                if p[key] is not None:
                    grouped[p["update"]].append(p[key])
            xs = sorted(grouped)
            ax.plot(xs, [np.mean(grouped[x]) for x in xs], color="#222222", linewidth=1, label="批次均值（无平滑）")
            ax.set(title=f"{seed} · {title}", xlabel="训练更新", ylabel=ylabel)
            ax.xaxis.set_major_locator(MaxNLocator(integer=True))
            ax.grid(alpha=.2)
            ax.legend()
            if col:
                ax.set_yscale("symlog", linthresh=.001)
    fig.suptitle("同场景、同数量计划、不同位置抽样 · 每对首周期原始差异", fontsize=14)
    save_figure(fig, out, "paired_locations", "保留所有已保存配对及失败。时长不同时 A/N 不具有相同暴露范围；差异显示位置影响与随机变动，不证明训练已学会位置优化。")


def position_plots(out, batches, matrices, seeds):
    export, endpoints = [], []
    for seed in seeds:
        dev = sorted((r for r in batches if r["model_seed"] == seed and r["phase"] == "dev"), key=lambda r:r["update"])
        if not dev:
            continue
        for name, item in (("first", dev[0]), ("latest", dev[-1])):
            data = matrices[item["tag"]]
            frequency = data.mean(0)
            conditional = data.sum(0)/data.sum((0, 2))[:, None]
            endpoints.append(dict(model_seed=seed, endpoint=name, update=item["update"], tag=item["tag"],
                                  decisions=len(data), frequency=frequency, conditional=conditional))
            for i in range(22):
                for j in range(32):
                    export.append(dict(model_seed=seed, endpoint=name, update=item["update"],
                                       stage=i, node=j, decisions=len(data),
                                       deployment_frequency=float(frequency[i, j]), replica_location_share=float(conditional[i, j])))
    for key, name, caption in (("frequency", "endpoint_deployment", "部署出现频率（同时受副本数量影响）"),
                               ("conditional", "endpoint_location_share", "每阶段副本的位置份额（行和为 1）")):
        fig, axes = plt.subplots(len(seeds), 3, figsize=(15, 4*len(seeds)), squeeze=False, layout="constrained")
        maximum = 1. if key == "frequency" else max((e[key].max() for e in endpoints), default=1.)
        for row, seed in enumerate(seeds):
            found = [e for e in endpoints if e["model_seed"] == seed]
            if not found:
                for ax in axes[row]:
                    ax.text(.5, .5, "尚无开发集记录", transform=ax.transAxes, ha="center")
                    ax.set_axis_off()
                continue
            a, b = found
            for col, values in enumerate((a[key], b[key], b[key]-a[key])):
                ax = axes[row, col]
                lim = maximum if col < 2 else max(.01, float(np.max(np.abs(b[key]-a[key]))))
                im = ax.imshow(values, aspect="auto", interpolation="nearest", cmap="viridis" if col < 2 else "RdBu_r",
                               vmin=0 if col < 2 else -lim, vmax=lim)
                ax.set(title=f"{seed} · "+(f"首个开发集 u={a['update']}" if col == 0 else
                                          f"最新开发集 u={b['update']}" if col == 1 else "最新 − 首个"),
                       xlabel="实际物理节点（从 0 编号）", ylabel="服务阶段")
                ax.set_xticks([0, 4, 8, 12, 16, 20, 24, 28, 31])
                ax.set_yticks(range(0, 22, 2))
                fig.colorbar(im, ax=ax, shrink=.75)
        fig.suptitle(caption+" · 固定开发场景的全部部署", fontsize=15)
        save_figure(fig, out, name, "最新端点按已保存的最大开发集更新编号确定，不挑选最好模型。位置份额变化不是固定数量下的因果改进证明。")
    return export


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    args = parser.parse_args()
    run = args.run.resolve()
    status, batches, episodes, decisions, pairs, matrices, manifest, warnings = load(run)
    if not batches:
        raise ValueError("no complete saved batches yet")
    out = run/"analysis"
    out.mkdir(exist_ok=True)
    font = configure_font()
    seeds = status["config"]["seeds"]
    for phase in ("train", "dev"):
        trends(out, batches, seeds, phase)
    backlog_plot(out, batches, seeds)
    counts_plot(out, batches, seeds, status["config"])
    pair_plot(out, pairs, seeds)
    positions = position_plots(out, batches, matrices, seeds)
    write_csv(out/"batches.csv", batches)
    write_csv(out/"episodes.csv", episodes)
    write_csv(out/"decisions.csv", decisions)
    write_csv(out/"paired_first_period.csv", pairs)
    write_csv(out/"endpoint_positions.csv", positions)
    stage_rows = []
    for item in batches:
        counts = matrices[item["tag"]].sum(2)
        for stage in range(22):
            values = counts[:, stage]
            stage_rows.append(dict(tag=item["tag"], model_seed=item["model_seed"], phase=item["phase"],
                                   update=item["update"], stage=stage, decisions=len(values),
                                   mean_copies=float(values.mean()), std_copies=float(values.std()),
                                   min_copies=int(values.min()), median_copies=float(np.median(values)),
                                   max_copies=int(values.max()), single_replica_fraction=float((values == 1).mean())))
    write_csv(out/"stage_counts.csv", stage_rows)
    per_seed = {}
    for seed in seeds:
        own = [b for b in batches if b["model_seed"] == seed]
        train = [b["update"] for b in own if b["phase"] == "train"]
        dev = [b["update"] for b in own if b["phase"] == "dev"]
        p = [v for v in pairs if v["model_seed"] == seed]
        per_seed[str(seed)] = dict(training_updates_saved=train, development_updates_saved=dev,
                                   test_saved=any(b["phase"] == "test" for b in own),
                                   expected_training_updates=status["config"]["updates"],
                                   paired_first_periods=len(p),
                                   quantity_plan_mismatches=sum(not v["same_quantity_plan"] for v in p),
                                   count_mismatches=sum(not v["same_per_stage_counts"] for v in p),
                                   unequal_exposure_pairs=sum(not v["equal_exposure_time"] or not v["equal_arrivals"] for v in p),
                                   byte_identical_pairs=sum(v["emitted_bytes_equal"] for v in p))
    summary = dict(generated_utc=datetime.now(timezone.utc).isoformat(), run=str(run),
                   experiment="REBUILD160", recorded_training_state=status["state"],
                   complete_training=bool(status["state"] == "completed" and all(
                       set(range(1, status["config"]["updates"]+1)) <= set(per_seed[str(s)]["training_updates_saved"])
                       for s in seeds)), source_version=status["version"], source_config=status["config"],
                   model_seeds=per_seed, complete_batch_files=len(batches), episodes=len(episodes), decisions=len(decisions),
                   font=font, sources=manifest, warnings=warnings,
                   interpretation={"smoothing": "none", "selection": "all saved complete batches and all their episodes",
                                   "latency": "A/N includes completed delay plus unfinished age, including native risk trajectories; it is censored at each observed stopping time.",
                                   "completed_latency": "Completed-request delay is conditional on completion and is shown alongside all-arrival residence, never substituted for it.",
                                   "quality": "The recorded under_one metric is non-risk window/settled A/N < 1s, not certified sustainable quality.",
                                   "request_quantiles": "Unavailable: saved aggregate reports do not contain individual request delays.",
                                   "pairing": "First physical period only; no matrix selection. Byte differences and A/N differences do not establish learned causal improvement.",
                                   "partial": "Unfinished latest.json is preserved separately and never joined to completed-batch curves."})
    write_json(out/"summary.json", summary)
    write_json(out/"batches.json", batches)
    write_json(out/"paired_first_period.json", pairs)
    if (run/"latest.json").exists():
        try:
            latest = json.loads((run/"latest.json").read_bytes())
            write_json(out/"latest_snapshot.json", latest)
        except json.JSONDecodeError:
            pass
    print(json.dumps(dict(output=str(out), complete_batch_files=len(batches), episodes=len(episodes),
                          training_complete=summary["complete_training"], by_seed=per_seed), ensure_ascii=False))


if __name__ == "__main__":
    main()
