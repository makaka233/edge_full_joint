"""Read saved REBUILD161 evidence; never simulate, infer, select, or smooth.

python -B research/REBUILD161/analyze.py --run runs/results/REBUILD161/RUN
Complete batch files drive curves. The current partial batch is reported apart.
"""
import argparse
from collections import defaultdict
import csv
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import re
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.ticker import FuncFormatter, MaxNLocator, SymmetricalLogLocator
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from training.deployment_feedback import outcome, population_accounting

TAG = re.compile(r"^(\d+)-(train|dev)-(\d{4})$|^(\d+)-(test)$")
COLORS = ["#2268a6", "#d17b23", "#408953", "#94449c"]


def ratio(a, b):
    return float(a/b) if b else None


def mean(values):
    return float(np.mean(values)) if len(values) else None


def write_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, allow_nan=False, indent=2)+"\n", encoding="utf-8")


def write_csv(path, rows):
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, keys)
        writer.writeheader()
        writer.writerows({k: json.dumps(v, ensure_ascii=False) if isinstance(v, (list, dict)) else v
                         for k, v in r.items()} for r in rows)


def matrix(step):
    x = np.unpackbits(np.frombuffer(bytes.fromhex(step["packed"]), dtype=np.uint8))
    if x.size != 704:
        raise ValueError("deployment must contain 22 x 32 bits")
    return x.reshape(22, 32)


def reward(row):
    if row["status"] == "risk":
        return -1.+.5*min(row["seconds"]/(7200*row["horizon"]), 1.)
    if row["status"] in ("window", "settled") and row["arrivals"]:
        return 1./(1.+math.log1p(row["area"]/row["arrivals"]))
    return None


def same(a, b):
    if a is None or b is None:
        return a is b
    return math.isclose(a, b, rel_tol=1e-7, abs_tol=1e-7)


def read_run(run):
    status_bytes = (run/"status.json").read_bytes()
    status = json.loads(status_bytes)
    cfg = status["config"]
    if cfg["experiment"] != "REBUILD161":
        raise ValueError("expected REBUILD161")
    tables = {k: [] for k in ("batches", "episodes", "decisions", "crossed_groups", "crossed_pairs", "development_changes", "positions")}
    sources = [dict(file="status.json", sha256=hashlib.sha256(status_bytes).hexdigest())]
    warnings, raw_batches = [], {}
    for path in sorted(run.glob("*.json")):
        match = TAG.fullmatch(path.stem)
        if not match:
            continue
        raw = path.read_bytes()
        try:
            saved = json.loads(raw)
        except json.JSONDecodeError as exc:
            warnings.append(dict(file=path.name, error="incomplete JSON snapshot", detail=str(exc)))
            continue
        tag = path.stem
        seed, phase = int(match[1] or match[4]), match[2] or match[5]
        update = int(match[3]) if match[3] else cfg["updates"]
        ident = dict(tag=tag, model_seed=seed, phase=phase, update=update)
        rows, stored = saved["rows"], saved["metrics"]
        if seed not in cfg["seeds"]:
            raise ValueError(tag+": model seed outside registered population")
        expected = ([(cfg["train_start"]+(update-1)*cfg["scenes"]+i, d)
                     for i in range(cfg["scenes"]) for d in range(cfg["draws"])] if phase == "train"
                    else [(s, 0) for s in cfg["development" if phase == "dev" else "test"]])
        if sorted((r["seed"], r["draw"]) for r in rows) != sorted(expected):
            raise ValueError(tag+": scenario/draw population differs from protocol")
        expected_horizon = cfg["horizon"] if phase == "train" else cfg["dev_horizon"] if phase == "dev" else 4
        decisions, rewards, selected = [], [], []
        for row in rows:
            if row["horizon"] != expected_horizon:
                raise ValueError(tag+": observation horizon differs from protocol")
            checked = outcome(row["steps"], row["horizon"])
            if checked.status != row["status"] or checked.status == "interrupted":
                raise ValueError(tag+": complete batch contains an unresolved or mislabeled episode")
            last = row["steps"][-1]["report"]
            rew = reward(row)
            severe = bool(row["status"] == "risk" or row["area"] >= 10*row["arrivals"])
            if severe != row["severe"] or not same(row["sum_s"], row["area"]/row["arrivals"]):
                raise ValueError(tag+": inconsistent severe or residence label")
            rewards.append(rew)
            ep = dict(**ident, scenario=row["seed"], draw=row["draw"], status=row["status"], horizon=row["horizon"],
                      seconds=row["seconds"], calls=len(row["steps"]), reward=rew, arrivals=last["arrived"],
                      completed=last["completed"], pending=last["pending"], area=row["area"],
                      unfinished_age=last["age"], completed_delay=last["delay"],
                      observed_residence_s=ratio(row["area"], last["arrived"]),
                      completed_requests_s=ratio(last["delay"], last["completed"]),
                      natural_e2e_s=checked.delay, severe=severe, native_risk=checked.status == "risk",
                      under_one=checked.status in ("settled", "window") and row["sum_s"] < 1)
            tables["episodes"].append(ep)
            for step in row["steps"]:
                if not step["policy_called"]:
                    continue
                x, policy = matrix(step), step["policy"]
                counts = x.sum(1).tolist()
                free, forced, stop = (np.asarray(policy[k]) for k in ("free_by_stage", "resource_exhausted", "voluntary_stop"))
                if (step["packed"] != policy["emitted"] or counts != policy["counts"] or counts != step["copies"]
                        or not all(v.shape == (22,) for v in (free, forced, stop)) or int(free.sum()) != policy["free_placements"]
                        or (free < 0).any() or (free > counts).any() or ((forced+stop) > 1).any()):
                    raise ValueError(tag+": inconsistent policy diagnostics")
                decision = dict(**ident, scenario=row["seed"], draw=row["draw"], period=step["period"],
                                copies=int(x.sum()), singles=counts.count(1), free_placements=int(free.sum()),
                                free_fraction=ratio(free.sum(), x.sum()), resource_exhausted=int(forced.sum()),
                                voluntary_stop=int(stop.sum()), round_limit_unmarked=int(22-forced.sum()-stop.sum()),
                                quantity_lp=policy["quantity_lp"], placement_lp=policy["placement_lp"],
                                counts=counts, free_by_stage=free.tolist(), resource_exhausted_by_stage=forced.tolist(),
                                voluntary_stop_by_stage=stop.tolist(), total_host_options=policy["total_host_options"], packed=step["packed"])
                decisions.append(decision)
                selected.append(x)
        tables["decisions"].extend(decisions)
        accounting = population_accounting(rows)
        batch = dict(**ident, **accounting, reward=mean(rewards), decisions=len(decisions),
                     copies=mean([d["copies"] for d in decisions]), single=mean([d["singles"] for d in decisions]),
                     free_placements=mean([d["free_placements"] for d in decisions]),
                     free_fraction=ratio(sum(d["free_placements"] for d in decisions), sum(d["copies"] for d in decisions)),
                     resource_exhausted=mean([d["resource_exhausted"] for d in decisions]),
                     voluntary_stop=mean([d["voluntary_stop"] for d in decisions]),
                     round_limit_unmarked=mean([d["round_limit_unmarked"] for d in decisions]),
                     severe=mean([r["severe"] for r in rows]),
                     under_one=mean([r["status"] in ("window", "settled") and r["sum_s"] < 1 for r in rows]),
                     per_stage=np.stack(selected).sum(2).mean(0).tolist())
        for name in ("reward", "copies", "single", "free_placements", "severe", "under_one",
                     "observed_residence_per_arrival_s", "completed_requests_mean_s", "protected_stop_fraction"):
            if not same(batch[name], stored[name]):
                raise ValueError(f"{tag}: saved {name} disagrees with recomputed accounting")
        for name in ("quantity", "placement", "baseline"):
            if name+"_gradient" in stored:
                batch[name+"_gradient"] = stored[name+"_gradient"]
            if name+"_credit" in stored:
                c = stored[name+"_credit"]
                choices = [(r["credit"][name], sum(
                    (sum(s["copies"])-22+sum(s["policy"]["voluntary_stop"])) if name == "quantity"
                    else s["policy"]["free_placements"]
                    for s in r["steps"] if s["policy_called"])) for r in rows]
                if (not same(c["choices"], sum(n for _, n in choices))
                        or not same(c["raw_squared"], sum(d*d*n for d, n in choices))
                        or not math.isfinite(c["adjusted_squared"]) or c["adjusted_squared"] < 0):
                    raise ValueError(tag+": gradient-credit choice count or raw square sum is inconsistent")
                for key, value in c.items():
                    batch[name+"_"+key] = value
                batch[name+"_squared_ratio"] = ratio(c["adjusted_squared"], c["raw_squared"])
                batch[name+"_raw_per_choice"] = ratio(c["raw_squared"], c["choices"])
                batch[name+"_adjusted_per_choice"] = ratio(c["adjusted_squared"], c["choices"])
        tables["batches"].append(batch)
        raw_batches[seed, phase, update] = rows
        sources.append(dict(file=path.name, sha256=hashlib.sha256(raw).hexdigest(), episodes=len(rows)))
        if phase == "train":
            crossed(rows, ident, tables)
        if phase == "dev" and update in (0, cfg["updates"]):
            tensor = np.stack(selected)
            share = tensor/tensor.sum(2, keepdims=True)
            for stage in range(22):
                for node in range(32):
                    tables["positions"].append(dict(**ident, stage=stage, node=node, decisions=len(tensor),
                        deployment_probability=float(tensor[:, stage, node].mean()),
                        stage_normalized_share=float(share[:, stage, node].mean())))
    development_changes(raw_batches, tables)
    live = None
    if (run/"latest.json").exists():
        try:
            saved = json.loads((run/"latest.json").read_bytes())
            live = dict(tag=saved["tag"], complete_batch_exists=(run/(saved["tag"]+".json")).exists(),
                        rows=[dict(scenario=r["seed"], draw=r["draw"], status=r["status"], steps=len(r["steps"]),
                                   seconds=r["seconds"], arrivals=r["arrivals"], pending=r["pending"], area=r["area"])
                              for r in saved["rows"]])
        except (json.JSONDecodeError, KeyError) as exc:
            warnings.append(dict(file="latest.json", error=str(exc)))
    return status, tables, sources, warnings, live


def crossed(rows, ident, tables):
    groups = defaultdict(dict)
    for row in rows:
        groups[row["seed"], row["draw"]//4][row["draw"]%4] = row
    for (scenario, group), cells in groups.items():
        if set(cells) != set(range(4)):
            raise ValueError("crossed group is not a complete 2 x 2 population")
        r = [reward(cells[i]) for i in range(4)]
        c = dict(**ident, scenario=scenario, noise_group=group,
                 R00=r[0], R01=r[1], R10=r[2], R11=r[3],
                 quantity_noise_difference=.5*(r[2]+r[3]-r[0]-r[1]),
                 placement_noise_difference=.5*(r[1]+r[3]-r[0]-r[2]),
                 interaction=r[3]-r[2]-r[1]+r[0])
        for i in range(4):
            row = cells[i]
            expected = dict(reward=r[i], quantity=r[i]-r[i^2], placement=r[i]-r[i^1])
            if not all(same(row["credit"][k], v) for k, v in expected.items()):
                raise ValueError("saved paired terminal reward contrast is inconsistent")
            c[f"K{i//2}{i%2}"] = sum(row["steps"][0]["copies"])
        tables["crossed_groups"].append(c)
        for kind, edges in (("quantity", ((0, 2), (1, 3))), ("placement", ((0, 1), (2, 3)))):
            for i, j in edges:
                a, b = cells[i], cells[j]
                x, y = a["steps"][0], b["steps"][0]
                if x["stamp"] != y["stamp"]:
                    raise ValueError("crossed first-period decisions did not share the same observed state")
                mx, my = matrix(x), matrix(y)
                l1 = int(np.abs(mx.sum(1).astype(int)-my.sum(1)).sum())
                hamming = int(np.count_nonzero(mx != my))
                if hamming < l1 or (hamming-l1)%2:
                    raise ArithmeticError("inconsistent matrix/count difference decomposition")
                tables["crossed_pairs"].append(dict(**ident, scenario=scenario, noise_group=group,
                    changed_noise=kind, draw_a=a["draw"], draw_b=b["draw"],
                    first_period_same_state=True, same_stage_counts=l1 == 0,
                    first_period_bit_hamming=hamming, first_period_count_l1=l1,
                    first_period_location_exchange_pairs=(hamming-l1)//2,
                    reward_difference=r[j]-r[i], absolute_reward_difference=abs(r[j]-r[i]),
                    first_period_observed_residence_difference_s=y["risk"]["area"]/y["report"]["arrived"]-x["risk"]["area"]/x["report"]["arrived"],
                    first_period_equal_exposure=x["report"]["time"] == y["report"]["time"] and x["report"]["arrived"] == y["report"]["arrived"],
                    final_seconds_a=a["seconds"], final_seconds_b=b["seconds"],
                    final_arrivals_a=a["arrivals"], final_arrivals_b=b["arrivals"],
                    final_status_a=a["status"], final_status_b=b["status"]))


def development_changes(raw, tables):
    for (seed, phase, update), rows in sorted(raw.items()):
        if phase != "dev" or update == 0 or (seed, "dev", 0) not in raw:
            continue
        initial = {r["seed"]: r for r in raw[seed, "dev", 0]}
        for row in rows:
            a, b = initial[row["seed"]]["steps"][0], row["steps"][0]
            if a["stamp"] != b["stamp"]:
                raise ValueError("fixed development initial state changed")
            x, y = matrix(a), matrix(b)
            l1, h = int(np.abs(x.sum(1).astype(int)-y.sum(1)).sum()), int(np.count_nonzero(x != y))
            tables["development_changes"].append(dict(model_seed=seed, update=update, scenario=row["seed"],
                first_period_bit_hamming=h, first_period_count_l1=l1, first_period_location_exchange_pairs=(h-l1)//2,
                same_stage_counts=l1 == 0, copies_initial=int(x.sum()), copies_current=int(y.sum()),
                first_period_equal_exposure=a["report"]["time"] == b["report"]["time"] and a["report"]["arrived"] == b["report"]["arrived"]))


def setup_plot():
    available = {f.name for f in font_manager.fontManager.ttflist}
    plt.rcParams.update({"font.family": "Microsoft YaHei" if "Microsoft YaHei" in available else "DejaVu Sans",
                         "font.size": 9, "axes.titlesize": 10, "axes.unicode_minus": False,
                         "figure.dpi": 120, "savefig.dpi": 160, "axes.spines.top": False,
                         "axes.spines.right": False})


def finish(fig, out, name, title, footer):
    fig.suptitle(title, fontsize=14)
    fig.text(.025, .012, footer, fontsize=8, va="bottom")
    fig.tight_layout(rect=(0, .065, 1, .96), h_pad=2.0, w_pad=2.2)
    fig.savefig(out/(name+".png"))
    fig.savefig(out/(name+".pdf"))
    plt.close(fig)


def trend(ax, batches, seeds, fields, ylabel, log=False):
    plotted = []
    for index, seed in enumerate(seeds):
        rows = sorted([b for b in batches if b["model_seed"] == seed], key=lambda b: b["update"])
        for j, (field, label) in enumerate(fields):
            selected = [b for b in rows if b.get(field) is not None]
            if selected:
                plotted.extend(b[field] for b in selected)
                ax.plot([b["update"] for b in selected], [b[field] for b in selected],
                        color=COLORS[index], linestyle=("-", "--", ":")[j%3], marker=("o", "s", "^")[j%3],
                        markersize=3, linewidth=1.2, label=f"{seed} {label}")
    ax.set(xlabel="更新次数", ylabel=ylabel)
    ax.xaxis.set_major_locator(MaxNLocator(integer=True))
    ax.grid(alpha=.2)
    if log:
        ax.set_yscale("symlog", linthresh=1e-4)
        positive = [v for v in plotted if v > 0]
        subs = range(1, 10) if positive and max(positive)/min(positive) < 10 else [1, 2, 5]
        ax.yaxis.set_major_locator(SymmetricalLogLocator(base=10, linthresh=1e-4, subs=subs))
        ax.yaxis.set_major_formatter(FuncFormatter(lambda x, _: f"{x:g}"))
    handles, labels = ax.get_legend_handles_labels()
    if handles:
        ax.legend(fontsize=7, ncols=1 if len(handles) < 5 else 2)
    else:
        ax.text(.5, .5, "尚无已完成批次", ha="center", transform=ax.transAxes)


def figures(out, cfg, tables):
    setup_plot()
    seeds = cfg["seeds"]
    for phase in ("train", "dev"):
        rows = [b for b in tables["batches"] if b["phase"] == phase]
        fig, axes = plt.subplots(3, 2, figsize=(13, 11))
        panels = [([("reward", "终端回报")], "回报", False),
                  ([("observed_residence_per_arrival_s", "驻留 A/N"), ("completed_requests_mean_s", "完成者")], "秒（含风险；对称对数轴）", True),
                  ([("protected_stop_fraction", "保护停算"), ("severe", "严重"), ("under_one", "完整窗口 <1秒")], "轨迹比例", False),
                  ([("copies", "总副本 K"), ("single", "单副本阶段")], "每次部署平均数量", False),
                  ([("free_placements", "有多位置可选的部署")], "每次部署平均选择数", False),
                  ([("resource_exhausted", "无可行主机"), ("voluntary_stop", "网络停止"), ("round_limit_unmarked", "32轮未标结束")], "每次部署平均阶段数", False)]
        for ax, (fields, label, log) in zip(axes.flat, panels):
            trend(ax, rows, seeds, fields, label, log)
        axes[1, 0].set_ylim(-.03, 1.03)
        finish(fig, out, phase+"_trends", "REBUILD161 · "+("训练（全部原始批次）" if phase == "train" else "固定开发集（全部登记检查点）"),
               "不平滑、不插值；驻留 A/N 含未完年龄与失败轨迹，完成者均值有完成条件。短窗不等于全部请求自然结清。\n"
               "缺失种子/更新不补值；同一批内副本与停止统计按实际执行部署计，轨迹比例按全部登记样本计。")
    train = [b for b in tables["batches"] if b["phase"] == "train"]
    fig, axes = plt.subplots(2, 2, figsize=(13, 8))
    for index, kind in enumerate(("quantity", "placement")):
        trend(axes[0, index], train, seeds, [(kind+"_raw_squared", "对照差值平方和"), (kind+"_adjusted_squared", "减前缀基线后平方和")],
              ("数量" if index == 0 else "位置")+" · 内部动作残差平方和", True)
        trend(axes[1, index], train, seeds, [(kind+"_squared_ratio", "修正/原始平方和")], "比例")
        axes[1, index].axhline(1, color="#777", linewidth=.8, linestyle=":")
    finish(fig, out, "credit", "REBUILD161 · 更新前的前缀基线诊断",
           "平方和按日志中实际可学习动作累计；原始量是配对终端回报差 D，不是原始回报。\n"
           "这些是回报残差平方和，不能等同参数梯度方差；大于1表示该批前缀基线增加了残差。选择数、每选择均值、梯度范数见 CSV。")
    fig, axes = plt.subplots(2, 2, figsize=(13, 8))
    for col, kind in enumerate(("quantity", "placement")):
        aggregate = []
        pairs = [p for p in tables["crossed_pairs"] if p["changed_noise"] == kind]
        for seed in seeds:
            for update in sorted({p["update"] for p in pairs if p["model_seed"] == seed}):
                batch = [p for p in pairs if p["model_seed"] == seed and p["update"] == update]
                aggregate.append(dict(model_seed=seed, update=update,
                    hamming=mean([p["first_period_bit_hamming"] for p in batch]),
                    count_l1=mean([p["first_period_count_l1"] for p in batch]),
                    exchange=mean([p["first_period_location_exchange_pairs"] for p in batch]),
                    count_changed=mean([not p["same_stage_counts"] for p in batch]),
                    unequal_exposure=mean([not p["first_period_equal_exposure"] for p in batch])))
        trend(axes[0, col], aggregate, seeds, [("hamming", "矩阵 Hamming"), ("count_l1", "阶段数量 L1"), ("exchange", "位置交换对")],
              ("切换数量噪声" if kind == "quantity" else "切换位置噪声")+" · 首周期差异")
        trend(axes[1, col], aggregate, seeds, [("count_changed", "阶段数量改变"), ("unequal_exposure", "观察时长或到达数不同")], "配对比例")
        axes[1, col].set_ylim(-.03, 1.03)
    finish(fig, out, "crossed_locations", "REBUILD161 · 每个场景的 2×2 交叉噪声",
           "数量噪声边：00/10、01/11；位置噪声边：00/01、10/11。只比较共同初始状态下的首周期矩阵。\n"
           "同噪声不保证同动作/同数量；交换对=(Hamming−阶段数量L1)/2，只是组合差异。不是固定数量干预，也不是位置学习的因果证据。")
    fig, axes = plt.subplots(len(seeds), 2, figsize=(14, 5*len(seeds)), squeeze=False)
    positions = tables["positions"]
    vmax = max([p["stage_normalized_share"] for p in positions], default=.1)
    for i, seed in enumerate(seeds):
        for j, update in enumerate((0, cfg["updates"])):
            ax = axes[i, j]
            p = [p for p in positions if p["model_seed"] == seed and p["update"] == update]
            ax.set_title(f"{seed} · 更新 {update}")
            if p:
                a = np.zeros((22, 32))
                for cell in p:
                    a[cell["stage"], cell["node"]] = cell["stage_normalized_share"]
                im = ax.imshow(a, aspect="auto", vmin=0, vmax=vmax, cmap="YlGnBu", interpolation="nearest")
                fig.colorbar(im, ax=ax, shrink=.85, label="阶段内归一化位置份额")
                ax.set(xlabel="物理节点", ylabel="服务阶段", yticks=range(0, 22, 3), xticks=range(0, 32, 4))
            else:
                ax.set_facecolor("#f3f3f3")
                ax.set(xticks=[], yticks=[])
                ax.text(.5, .5, "登记检查点尚未完成", ha="center", transform=ax.transAxes)
    finish(fig, out, "endpoint_locations", "REBUILD161 · 固定开发集位置分布（初始与登记末轮）",
           "每次部署先按阶段副本数归一化，再平均；颜色尺度统一。包含风险轨迹中已执行的部署，执行周期数可能不同。\n"
           "未挑最佳检查点；完整位置概率、原始副本和固定开发首周期变化分别保存在 positions / decisions / development_changes.csv。")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    args = parser.parse_args()
    run = args.run.resolve()
    status, tables, sources, warnings, live = read_run(run)
    out = run/"analysis"
    out.mkdir(exist_ok=True)
    for name, rows in tables.items():
        write_csv(out/(name+".csv"), rows)
    figures(out, status["config"], tables)
    progress = []
    for seed in status["config"]["seeds"]:
        progress.append(dict(model_seed=seed,
            completed_training_updates=sorted(b["update"] for b in tables["batches"] if b["model_seed"] == seed and b["phase"] == "train"),
            completed_development_updates=sorted(b["update"] for b in tables["batches"] if b["model_seed"] == seed and b["phase"] == "dev"),
            test_completed=any(b["model_seed"] == seed and b["phase"] == "test" for b in tables["batches"])))
    report = dict(generated_utc=datetime.now(timezone.utc).isoformat(), run=str(run), state=status["state"],
                  config=status["config"], version=status["version"], progress=progress, sources=sources,
                  warnings=warnings, live_progress=live, tables=tables,
                  interpretation={"reward": "Undiscounted terminal reward over the registered observation horizon; all executed periods share that terminal return.",
                    "latency": "Request-weighted observed residence = sum(completed delay + unfinished age) / sum(arrivals), including risk episodes. Completed mean is conditional; neither is a natural-settlement E2E before settlement.",
                    "crossing": "Within each scene and draw//4 group, draw bits select quantity and placement noise. Shared noise does not imply identical conditional probabilities, actions, or final stage counts.",
                    "credit": "raw_squared sums paired terminal-reward contrasts squared over each eligible internal action. adjusted_squared subtracts the update-before-training prefix baseline. These are residual moments, not measured gradient variance.",
                    "positions": "First-period comparisons share the initial observed state. Later policies see different physical states. Location exchanges at unequal stage counts do not identify an isolated placement effect.",
                    "partial": "Only immutable complete batches enter curves. latest progress is separate and never treated as a full batch.",
                    "quantiles": "Request-level median and tails are unavailable in these aggregate counters; no quantiles are imputed."})
    write_json(out/"summary.json", report)
    print(json.dumps(dict(output=str(out), batches=len(tables["batches"]), episodes=len(tables["episodes"]),
                          crossed_groups=len(tables["crossed_groups"]), warnings=len(warnings), progress=progress), ensure_ascii=False))


if __name__ == "__main__":
    main()
