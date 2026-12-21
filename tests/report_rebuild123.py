"""Read existing results only. Generate publishable paired tables."""
import json
from hashlib import sha256
from pathlib import Path
import numpy as np

ROOT = Path("runs/results/REBUILD123")


def read(k):
    return json.loads((ROOT/(k+".json")).read_bytes())


m = read("manifest")
assert m["complete"] and m["calls"] <= 264
lines = ["# REBUILD123　实测数据与复算", "",
         f'运行 [`{m["sha"]}`](https://github.com/makaka233/edge_full_joint/commit/{m["sha"]})。'
         f'隔离引擎 SHA-256 为 `{m["dll"]}`。推进 {m["calls"]} 次，耗时 {m["seconds"]:.2f} 秒。'
         "参考 [事前协议](PROTOCOL.md)。", "", "## 一　历史结清与停算", "",
         "旧环境仅核对记账。尾段和误差的单位为请求·秒。误差指用负奖励之和乘回固定尺度后与记录面积的绝对差。"
         "风险码 1 为累计面积达到上限，2 为滚动高在途时长达到上限。无结清结果不填时延。"]


def table(header, rows):
    lines.append("")
    for row in [header, ["---"]*len(header), *rows]:
        assert len(row) == len(header)
        lines.append("| "+" | ".join(map(str, row))+" |")
    lines.append("")


table(["轨迹", "风险码", "决策数", "实际到达", "尾段", "复算误差", "完整秒数"],
      [[k.split(".")[0], s["reason"], s["size"], s["n"], f'{s["tail"]:.6f}' if s["tail"] is not None else "—",
        f'{s["err"]:.2g}', f'{s["delay"]:.6f}' if s["delay"] is not None else "—"]
       for k, s in read("historical").items()])
lines.extend(["## 二　REBUILD122 的反馈核查", "",
              "各模型与初始化重复使用相同外生场景，不作独立样本推断。前期高在途指第一期完整结束时未完成至少 73,350 个。"])
old = read("feedback122")
a = []
for name in ("gat", "cut", "dot"):
    batches = [b for k, b in old.items() if k.startswith(name)]
    rows = [s for b in batches for s in b["samples"]]
    high = [s for s in rows if s["steps"] == 2 and s["first"] >= 73350]
    a.append([name, len(rows), sum(s["steps"] == 1 for s in rows), len(high),
              sum(s["f"] for s in high), sum(s["f"] for s in rows if s["steps"] == 2 and s["first"] < 73350),
              sum(s["pending"] >= 73350 and not s["f"] for s in rows)])
table(["组", "轨迹", "首期停算", "前期高在途", "其中次期停算", "其余次期停算", "走满仍高在途"], a)
table(["全走满批次（从 0 计）", "最少秒数", "最多秒数", "高在途", "权重绝对值最大项占比"],
      [[k[:-5], f"{min(t['seconds'] for t in b['samples']):.4f}",
        f"{max(t['seconds'] for t in b['samples']):.4f}", sum(t["pending"]>=73350 for t in b["samples"]),
        f"{max(np.abs(b['weights']))/sum(np.abs(b['weights'])):.2%}"]
       for k, b in old.items() if b["mode"] == "window"])
lines.extend(["## 三　实际更新", "",
              "时延只用预定窗口。标为复现的批次与 122 同动作、同请求、同报告，首次用时延反馈后不再要求相同。"
              "范数在裁剪前读取。概率比对同一旧状态和旧图比较更新后与更新前的联合概率。"])
checks = []
calls = 0
for key, entries in m["training"].items():
    calls += sum(len(r["steps"]) for r in read(key+"-replay"))
    for j, u in enumerate(entries):
        rows = read(f"{key}-train{j}")
        calls += sum(len(r["steps"]) for r in rows)
        p = np.exp(u.get("delta", []))
        checks.append([key, j+1, sum(r["F"] for r in rows), u["mode"], int(u["reproduced"]),
                       f'{u["norm"]:.4f}', f'{u["error"]:.3g}',
                       f"{p.min():.3f}–{p.max():.3f}" if len(p) else "—"])
table(["初始化", "批", "停算", "方向", "复现", "范数", "对数概率误差", "概率比范围"], checks)


def data(r):
    s = r["steps"][-1]
    f = s["risk"]
    assert r["F"] == bool(f["reason"])
    assert r["F"] or f["time"] == 14400
    return f["area"], s["report"]["arrived"], f["pending"], f["reason"], s["fingerprint"]


def ratio(r):
    x, n, *_ = data(r)
    return x/n


def pooled(rows):
    return sum(data(r)[0] for r in rows)/sum(data(r)[1] for r in rows)


def cell(r):
    _, _, n, stop, _ = data(r)
    return f"停{stop} / {n}" if stop else f"{ratio(r):.4f} / {n}"


lines.extend(["## 四　16 个未用场景的冻结评价", "",
              "甲为 122 风险策略，乙为本次补充时延反馈的策略。相同种子、初始化和期号使用相同随机流。"
              "甲乙均走满才按到达数加权合并。高在途和低于一秒均只计走满的轨迹。"])
summary, detail, separate = [], [], []
starts, failures = [], []
for k in m["training"]:
    a, b = [read(f"{k}-{tag}") for tag in ("risk", "both")]
    assert [r["seed"] for r in a] == [r["seed"] for r in b] == list(range(123790001, 123790017))
    for tag, rows in zip(("甲", "乙"), (a, b)):
        calls += sum(len(r["steps"]) for r in rows)
        first = [r["steps"][0] for r in rows]
        assert all(t["risk"]["time"] == 7200 and not t["risk"]["reason"] for t in first)
        prefix = sum(t["risk"]["area"] for t in first)/sum(t["report"]["arrived"] for t in first)
        starts.append([k, tag, len(rows), f"{prefix:.5f}", sum(t["risk"]["pending"]>=73350 for t in first)])
        for r in rows:
            if r["F"]:
                t, u = [z["risk"] for z in r["steps"]]
                failures.append([k, tag, r["seed"], t["pending"], f'{t["high"]:.2f}',
                                 f'{u["time"]-7200:.2f}', u["reason"]])
        ok = [r for r in rows if not r["F"]]
        separate.append([k, tag, 16-len(ok), sum(data(r)[2]>=73350 for r in ok),
                         sum(ratio(r)<1 for r in ok), max(data(r)[2] for r in ok)])
    common = [(l, r) for l, r in zip(a, b) if not l["F"] and not r["F"]]
    for l, r in zip(a, b):
        x, y = l["steps"][0], r["steps"][0]
        assert x["fingerprint"] == y["fingerprint"] and x["report"]["arrived"] == y["report"]["arrived"]
    left, right = zip(*common)
    assert all(data(l)[1] == data(r)[1] and data(l)[4] == data(r)[4] for l, r in common)
    summary.append([k, sum(l["F"] and not r["F"] for l, r in zip(a, b)),
                    sum(r["F"] and not l["F"] for l, r in zip(a, b)), len(common),
                    sum(ratio(r)<ratio(l) for l, r in common), f"{pooled(left):.5f}", f"{pooled(right):.5f}"])
    detail.append([(cell(l), cell(r)) for l, r in zip(a, b)])
assert m["calls"] == calls
table(["初始化", "策略", "停算", "高在途", "低于一秒", "走满最大在途"], separate)
table(["初始化", "解除", "新增", "均走满", "乙更快", "甲合并秒", "乙合并秒"], summary)
lines.extend(["各格为已发生总时延除以到达数、末端未完成数。停算时只列风险码和停算时未完成数。"])
table(["种子", "12201 甲", "12201 乙", "12202 甲", "12202 乙"],
      [[123790001+i, *x, *y] for i, (x, y) in enumerate(zip(*detail))])
lines.extend(["### 补充核查", "", "全部场景均走满首期。此处核对相同前缀，不按第二期成败筛选。"
              "下表的高在途时长来自审计记录，未作为网络输入。"])
table(["初始化", "策略", "条数", "首期合并秒数", "期末高在途"], starts)
table(["初始化", "策略", "场景", "首期末在途", "首期末高在途时长（秒）", "次期第几秒停算", "风险码"], failures)
lines.extend(["## 五　复算", "",
              "在主检出根目录使用 [121 隔离库](../REBUILD121/EVIDENCE.md)、[97 轨迹](../REBUILD97/EVIDENCE.md)及"
              "[122 权重与记录](../REBUILD122/EVIDENCE.md)。清单已存在时不重跑仿真，直接执行最后一条复算。"
              "本次 Python 依赖与 122 相同，仿真及模型训练只由原主入口启动。", "",
              "```powershell", "New-Item -ItemType Directory -Force -Path runs/results/REBUILD123",
              "$env:OMP_NUM_THREADS='1'", "$env:MKL_NUM_THREADS='1'", "$env:OPENBLAS_NUM_THREADS='1'",
              "python -B -m unittest discover -s tests -p test_rebuild123.py -v",
              "python -B -m training.deployment rebuild123", "python -B tests/report_rebuild123.py", "```", "",
              "原始数据与模型在共享工作区，表内链接为本地路径。文件哈希用于核对此次运行。"])
table(["结果", "SHA-256"], [[f"[{p.name}](../../runs/results/REBUILD123/{p.name})", f"`{sha256(p.read_bytes()).hexdigest()}`"]
                         for p in sorted(ROOT.iterdir()) if p.suffix in (".json", ".pt")])
Path("research/REBUILD123/EVIDENCE.md").write_text("\n".join(lines), encoding="utf8")
