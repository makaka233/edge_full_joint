"""Read-only aggregation of the completed REBUILD122 run. No model calls."""
from pathlib import Path
from hashlib import sha256
import json
import numpy as np

ROOT = Path("runs/results/REBUILD122")
DOC = Path("research/REBUILD122/EVIDENCE.md")
M = json.loads((ROOT/"manifest.json").read_text())
KEYS = list(M["runs"])
assert len(KEYS) == 6 and M["calls"] <= 580
data = {}
steps = []
errors = []
lines = []


def table(headers, rows):
    lines.extend(["", "| "+" | ".join(map(str, headers))+" |", "|"+"---|"*len(headers)])
    for values in rows:
        assert len(values) == len(headers)
        lines.append("| "+" | ".join(map(str, values))+" |")
    lines.append("")


def last(row):
    return row["steps"][-1]["risk"]


def seconds(rows):
    return sum(last(r)["area"] for r in rows)/sum(r["steps"][-1]["report"]["arrived"] for r in rows)


def ratio(r):
    return seconds([r])


def files(name):
    return json.loads((ROOT/(name+".json")).read_text())


def pair(a, b):
    assert [r["seed"] for r in a] == [r["seed"] for r in b]
    both = [(l, r) for l, r in zip(a, b) if not l["F"] and not r["F"]]
    left, right = zip(*both)
    assert all(x["steps"][-1]["fingerprint"] == y["steps"][-1]["fingerprint"] for x, y in both)
    return [sum(l["F"] and not r["F"] for l, r in zip(a, b)),
            sum(r["F"] and not l["F"] for l, r in zip(a, b)),
            len(both), sum(ratio(y) < ratio(x) for x, y in both),
            f"{seconds(left):.4f}", f"{seconds(right):.4f}"]


for k in KEYS:
    for tag in ["pre", "post"]+[f"train{i}" for i in range(4)]:
        rows = files(f"{k}-{tag}")
        data[k, tag] = rows
        assert len(rows) == 8
        for r in rows:
            assert r["F"] == bool(last(r)["reason"])
            if not r["F"]:
                assert last(r)["time"] == 14400
            for step in r["steps"]:
                steps.append(step)
                x = np.unpackbits(np.frombuffer(bytes.fromhex(step["packed"]), np.uint8)).reshape(22, 32)
                assert x.sum(1).tolist() == step["counts"] and x.any(1).all()
                np.testing.assert_allclose(step["lp"], sum(step["layers"]), atol=1e-10)
                errors.append(step["error"])
repeat = files("repeat")
assert repeat == data["gat-12201", "pre"][:2]
assert len(steps)+sum(len(r["steps"]) for r in repeat) == M["calls"]
lines.extend(["# REBUILD122　可复核数据", "",
              f'执行提交 [`{M["sha"]}`](https://github.com/makaka233/edge_full_joint/commit/{M["sha"]})。'
              f'引擎 SHA-256 为 `{M["dll"]}`。PyTorch {M["torch"]}，NumPy {M["numpy"]}。'
              f'记录运行 {M["seconds"]:.1f} 秒，实际推进 {M["calls"]} 次，含两条重复。'
              f'其余 {len(steps)} 张整图中抽中分量的最大对数概率核算误差为 {max(errors):.3g}，'
              f'训练图复算整图的最大误差为 {max(u["error"] for s in M["runs"].values() for u in s["updates"]):.3g}。',
              "", "三组分别简记为 gat（GATv2）、cut（去掉显式共路输入）和 dot（图 Transformer 点积对照）。每行一个初始化。", "",
              "## 一　受控关系测试", "",
              "每格按左上、右上、左下、右下列出概率。总变差为对应概率差绝对值总和的一半。协方差为左上概率减去第一行和第一列边际概率的乘积，等于二阶行列式。梯度计数按第一层分量零的 S1 核验左右分数差对 104 个已变换链路输入的绝对导数大于 1e−12 统计。"])
tab = []
for k, obj in M["runs"].items():
    for tag in ["before", "after"]:
        diag = obj[tag]
        p, q = np.array(diag["tables"])
        tab.append([k, tag, diag["root_seen"], *[", ".join(f"{v:.6f}" for v in a.flat) for a in (p, q)],
                    f'{diag["tv"]:.6g}', f"{np.linalg.det(p):.6g}", f"{np.linalg.det(q):.6g}"])
table(["结构", "更新", "链路数", "原关联", "交换后", "总变差", "原协方差", "交换后协方差"], tab)
joint = files("joint")
lines.extend(["### 可达前缀与允许复制时的精确边际", "",
              f'复算提交 [{joint["sha"]}](https://github.com/makaka233/edge_full_joint/commit/{joint["sha"]})。'
              "此项为四格测试的补充核查。第一层给出 S1 核验只去左、只去右、两边都去的真实概率。"
              "链路数按只去左的概率导数统计。第四层保留两个父组中所有合法选择，分别列出整体分布变化、原联合分布与独立乘积的总变差、交换后的同一距离，以及交换前后扣除各自独立乘积后的差异（绝对值之和的一半）。"])
tab = []
for k in KEYS:
    for tag, z in joint["rows"][k].items():
        tab.append([k, tag, ", ".join(f"{p:.5f}" for p in z["root"]), z["n"],
                    *[f"{p:.6g}" for p in [z["effect"], *z["dependence"], z["interaction"]]]])
table(["结构", "更新", "第一层三项概率", "链路数", "分布变化", "原依赖", "交换后依赖", "扣除独立项后变化"], tab)
lines.extend(["## 二　每批策略梯度", "",
              "每批八条。范数为裁剪前值。方向余弦在奇偶两半各自去均值后计算，缺表示至少一半无方向。概率比取同一旧状态与旧整图在新旧策略下的条件概率之比。越界仅为监测。"])
tab = []
for k, obj in M["runs"].items():
    for i, u in enumerate(obj["updates"]):
        a = np.exp(u["delta"])
        tab.append([k, i+1, sum(r["F"] for r in data[k, f"train{i}"]), f'{u["norm"]:.3f}',
                    "缺" if u["cosine"] is None else f'{u["cosine"]:.4f}',
                    f"{a.min():.4f}", f"{a.max():.4f}", f'{((a<.8)|(a>1.2)).sum()}/{len(a)}'])
table(["结构", "批", "停算", "范数", "余弦", "最小比", "最大比", "越界"], tab)
lines.extend(["### 训练批中没有停算而梯度为零的记录", "",
              "同批八条按场景次序列出各自的已发生总秒数除以到达数。"])
table(["结构", "批", "每条已发生秒数", "末端最大在途"],
      [[k, i+1, " · ".join(f"{ratio(r):.2f}" for r in rows), max(last(r)["pending"] for r in rows)]
       for k in KEYS for i in range(4) for rows in [data[k, f"train{i}"]] if not any(r["F"] for r in rows)])
lines.extend(["## 三　留出场景", "",
              "每组八条。高在途指走满后仍有至少 73,350 个未完成请求。秒数为已发生总时延按到达数合并，低于一秒按单条走满记录计。副本数按该期实际决策取整图均值。"])
tab = []
for k in KEYS:
    for t in ["pre", "post"]:
        rows = data[k, t]
        ok = [r for r in rows if not r["F"]]
        tab.append([k, t, 8-len(ok), sum(last(r)["pending"] >= 73350 for r in ok),
                    max(last(r)["pending"] for r in ok), sum(ratio(r) < 1 for r in ok),
                    f"{seconds(ok):.4f}", *[f"{np.mean([sum(r['steps'][j]['counts']) for r in rows if len(r['steps'])>j]):.2f}"
                                           for j in range(2)]])
table(["结构", "更新", "停算", "高在途", "走满最大在途", "低于一秒", "走满合并秒", "首图副本", "次图副本"], tab)
lines.extend(["### 配对结果", "",
              "从甲到乙。解除和新增只计停算状态变化。时延只在两边均走满的相同场景上合并，样本集合随比较而变。"])
tab = [[k+" 前", k+" 后", *pair(data[k, "pre"], data[k, "post"])] for k in KEYS]
for init in [12201, 12202]:
    for arm in ["cut", "dot"]:
        k, target = f"{arm}-{init}", f"gat-{init}"
        tab.append([k+" 后", target+" 后", *pair(data[k, "post"], data[target, "post"])])
table(["甲", "乙", "解除", "新增", "均走满", "乙更快", "甲秒", "乙秒"], tab)
lines.extend(["### 单场景核查", "",
              "列为 122790101 到 122790108 的尾号，格中依次为已发生秒数与期末在途数。停算格只记原因位，1 表示累计时延达到上限，2 表示高在途持续时间达到上限。"])
table(["结构", "更新", *range(101, 109)],
      [[k, t, *[f'停{last(r)["reason"]}' if r["F"] else f'{ratio(r):.3f} / {last(r)["pending"]}'
                 for r in data[k, t]]] for k in KEYS for t in ["pre", "post"]])
lines.extend(["### 各阶段副本数", "",
              "更新后留出集，按实际提交的全部首图或次图取均值。阶段按引擎行号从 0 至 21。"])
table(["结构", "期", "逐阶段份数"], [[k, j+1, " · ".join(f"{a:.2f}" for a in np.mean(
    [r["steps"][j]["counts"] for r in data[k, "post"] if len(r["steps"]) > j], 0))]
    for k in KEYS for j in range(2)])
lines.extend(["## 四　复算", "",
              "按 [121 编译说明](../REBUILD121/EVIDENCE.md) 准备同一份隔离库。在主检出根目录运行。已有结果可直接执行最后一条。保护已有清单，完整仿真要求本轮目录此前没有清单。", "",
              "```powershell", "New-Item -ItemType Directory -Force -Path runs/results/REBUILD122",
              "$env:OMP_NUM_THREADS='1'", "$env:MKL_NUM_THREADS='1'", "$env:OPENBLAS_NUM_THREADS='1'",
              "python -B -m training.deployment rebuild122", "python -B -m training.deployment rebuild122 report", "```", "",
              "本地原始资料不上传。每项哈希用于核对本次文件，含运行时长的清单不要求跨机字节一致。"])
table(["文件", "SHA-256"], [[f"[{p.name}](../../runs/results/REBUILD122/{p.name})", f"`{sha256(p.read_bytes()).hexdigest()}`"]
                         for p in sorted(ROOT.iterdir()) if p.suffix in (".json", ".pt")])
DOC.write_text("\n".join(lines), encoding="utf8")
