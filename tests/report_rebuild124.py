"""Audit the persisted run without invoking a policy or stepping the simulator."""
import json
from hashlib import sha256
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from training.agent_d_run import ROOT, compare
from training.deployment_feedback import outcome


def load(path):
    return json.loads(path.read_bytes())


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def audit(rows):
    for r in rows:
        z = outcome(r["steps"], 2)
        assert (z.area, z.arrivals, z.pending, z.failure, z.status) == (
            r["area"], r["n"], r["pending"], r["f"], r["status"])
        assert r["delay"] is None
    return sum(len(r["steps"]) for r in rows)


def cell(r):
    value = "停"+str(r["steps"][-1]["risk"]["reason"]) if r["f"] else f'{r["area"]/r["n"]:.3f}'
    return f'{value} / {r["pending"]}'


def table(headers, rows):
    lines.append("")
    for row in [headers, ["---"]*len(headers), *rows]:
        assert len(row) == len(headers)
        lines.append("| "+" | ".join(map(str, row))+" |")
    lines.append("")


meta = load(ROOT/"manifest.json")
assert meta["complete"]
calls = audit(load(ROOT/"control.json"))
logs, updates, verdicts, checks, held, examples = [], [], [], [], [], []
value_steps = 0
for seed, model in meta["models"].items():
    folder = ROOT/seed
    ref = load(folder/"development.json")
    initial = load(folder/"eval-0.json")
    selected = load(folder/"eval-4.json")
    dev = ref
    calls += audit(dev)+audit(initial)+audit(selected)
    records = model["batches"]
    assert len(records) == 4
    for j, b in enumerate(records, 1):
        raw = load(folder/f"batch-{j:05d}.json")
        calls += audit(raw["train"])+audit(raw["candidate"])
        assert all(b[k] == raw[k] for k in b)
        v, s = b["verdict"], b["stats"]
        if raw["candidate"]:
            assert compare(dev, raw["candidate"]) == v
        if v["accept"]:
            dev = raw["candidate"]
        elif j > 1:
            assert b["selected"] == records[j-2]["selected"]
        value_steps += s["value_steps"]
        assert s["alignment"] >= -1e-10 and s["log_error"] < 1e-8
        updates.append([seed, j, s["failures"], f'{s["risk"]:.4g}', f'{s["delay"]:.4g}',
                        "—" if s["cosine"] is None else f'{s["cosine"]:.4f}', int(s["projected"]),
                        f'{s["alignment"]:.4f}', f'{s["log_error"]:.2g}'])
        checks.append([seed, j, *[f"{a:.5g} → {c:.5g}" for a, c in zip(s["before"], s["after"])]])
        if "time" in v:
            render = lambda k: "→".join(map(str, v[k]))
            timing = "→".join("—" if x is None else f"{x:.3f}" for x in v["time"])
            verdicts.append([seed, j, render("risk"), len(v["new"]), len(v["fixed"]), render("high"),
                             v["same"], timing, v["reason"]])
    c = compare(initial, selected)
    assert c == model["comparison"]
    logs.append([seed, *[str([k % 1000 for k in c[key]]) for key in ("new", "fixed")],
                 c["same"], c["improved"], *[f"{x:.5f}" if x is not None else "—" for x in c["time"]]])
    for tag, rows in zip(("首版", "选定"), (initial, selected)):
        ok = [r for r in rows if not r["f"]]
        first = [r["steps"][0] for r in rows]
        observed = [r for r in first if r["risk"]["time"] == 7200]
        prefix = sum(r["risk"]["area"] for r in observed)/sum(r["report"]["arrived"] for r in observed)
        held.append([seed, tag, len(rows)-len(ok), sum(r["pending"]>=73350 for r in ok),
                     sum(r["area"]<r["n"] for r in ok), len(observed), f"{prefix:.4f}"])
    examples.append([(cell(l), cell(r)) for l, r in zip(initial, selected)])
assert calls == meta["calls"] and calls <= 440 and value_steps == 160
lines = ["# REBUILD124　训练、开发判定与留出核查", "",
         f'运行提交 [`{meta["sha"]}`](https://github.com/makaka233/edge_full_joint/commit/{meta["sha"]})。'
         f'实际 {calls} 次推进，{value_steps} 次价值网络更新，主验证耗时 {meta["seconds"]:.1f} 秒。'
         "各初始化共享外生场景，按初始化分列。两期窗口内的秒数均为已发生请求·秒之和除以到达数。", "",
         "## 一　采集和更新", "",
         "范数分别在投影和方向归一化前计算。夹角余弦为负时去掉时延梯度中与风险梯度冲突的分量。"
         "对齐列是合成梯度与单位风险梯度的内积，无风险方向时记零。误差为重算完整矩阵对数概率的最大绝对差。"]
table(["初始化", "批", "训练停算", "风险范数", "时延范数", "余弦", "投影", "对齐", "误差"], updates)
lines += ["## 二　独立价值网络", "",
          "同一训练批拟合 20 步前后的均方误差，先按轨迹内决策数平均，再按轨迹平均。"
          "第二、三列预测量为成功部分对时延、到达量的贡献，尺度见[主报告](AI_RESEARCH_REVIEW.md)。训练误差不代表泛化。"]
table(["初始化", "批", "停算概率", "时延贡献", "到达贡献"], checks)
lines += ["## 三　开发集逐批判定", "",
          "每次用当时保留策略与新候选配对。高在途指全程走满后仍有至少 73,350 个请求未完成。"
          "时间只在双方均走满的场景上合并。new_failure 和 more_pending 表示拒绝，risk_reduced 和 faster 表示接受，"
          "no_improvement 表示没有达到改善条件。"]
table(["初始化", "批", "停算", "新增", "解除", "高在途", "共同条数", "合并秒数", "判定"], verdicts)
lines += ["## 四　冻结评价", "", "首版为未更新的随机初始化，选定为按开发判据完成四批后的版本。"
          "首期合并只取完整观察首期的场景，逐组给出数量。低于一秒只计走满两期。"]
table(["初始化", "模型", "停算", "高在途", "低于一秒", "首期完整", "首期合并秒数"], held)
table(["初始化", "新增停算尾号", "解除尾号", "共同走满", "选定更快", "首版秒", "选定秒"], logs)
lines += ["各格列出已发生秒数和期末在途数。停算格只列原因位及停算时未完成数。"]
table(["种子", "12401 首版", "12401 选定", "12402 首版", "12402 选定"],
      [[124790201+i, *x, *y] for i, (x, y) in enumerate(zip(*examples))])
lines += ["## 五　文件核对", "", "原始文件仅在共享工作区。下列哈希对应本次运行，训练清单含运行时长。"
          "复核程序为 [report_rebuild124.py](../../tests/report_rebuild124.py)。"]
files = [ROOT/"manifest.json", ROOT/"control.json"]
for folder in (ROOT/"12401", ROOT/"12402"):
    files += sorted(p for p in folder.iterdir() if p.suffix in (".pt", ".json"))
table(["本地记录", "SHA-256"], [[f"[{f.relative_to(ROOT).as_posix()}](../../{f.as_posix()})", f"`{digest(f)}`"] for f in files])
Path("research/REBUILD124/EVIDENCE.md").write_text("\n".join(lines), encoding="utf8")
