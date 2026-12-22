"""Offline development curves. Reuse the previous round's standalone SVG renderer."""
import json
from report_rebuild142 import ROOT,ARMS,STEPS,prev,unpack,np,probe
from plot_rebuild141 import PAGE


LABELS = [
    ("分摊时延中位数 ms","逐条走满轨迹的分摊时延取中位数。较少的严重失败可能被掩盖。"),
    ("分摊时延均值 ms","已完成总时延加所有在途请求已耗时间，再除以到达数。按走满轨迹合并。"),
    ("严重失败次数","风险停算或分摊达到十秒。每个模型每个时点最多 32 次。"),
    ("停算次数","未走满轨迹不计入时延，单独计入停算。"),
    ("平均总副本数","按全部终图取平均。"),
    ("平均单副本阶段数","按全部终图取平均。某阶段仅一份副本不能直接判定失败。"),
    ("提议选择熵与最大熵之比","固定第 0 批的非空候选集合，跳过只有一项的步骤。1 表示均匀。"),
    ("最大提议概率","在相同第 0 批候选集合中取概率最大值，再对步骤平均。"),
    ("提出增配的概率 %","固定第 0 批输入。所有增加副本选项的概率总和，对步骤平均。"),
    ("提出为单副本阶段增配的概率 %","固定第 0 批输入。包括其中没法为单副本阶段增配的步骤。"),
    ("相邻检查点终图改变率 %","给定同一随机数，相对上一检查点发生改变的终图比例。"),
    ("两次抽样相差的矩阵单元数","同场景两次独立抽样的终图差异，含候选和采纳随机性。"),
    ("相对均匀分布的总变差距离 × 100","在固定候选集合上，各选项概率差绝对值之和的一半再乘 100。"),
    ("同数量、同方向内的差异 × 100","固定候选集合。将相同数量和方向的概率均分，再与原分布计算总变差距离并乘 100。"),
    ("相邻检查点总变差距离 × 100","在固定候选集合上衡量相邻两个时点的提议概率改变。"),
]


def main():
    data = []
    names = []
    for arm in sorted(ARMS,key=lambda name:name.split("-")[1]):
        names.append(("数量 " if arm.endswith("count") else "流量 ")+arm[:5])
        stats = probe(arm,STEPS)
        last = None
        line = []
        for k in STEPS:
            rows = [r for j in (0,8) for r in prev.read(ROOT/f"dev/{k:03}-{j}.json")["rows"][arm]]
            full = [r for r in rows if not r["f"]]
            x = np.stack([unpack(r["steps"][0]["packed"]) for r in rows])
            _,entropy,maximum,origin,adjacent,tied,single,add = stats[k]
            vals = [np.median([1000*r["area"]/r["n"] for r in full]),
                    1000*sum(r["area"] for r in full)/sum(r["n"] for r in full),
                    sum(bool(r["f"] or r["area"]>=10*r["n"]) for r in rows),len(rows)-len(full),
                    x.sum((1,2)).mean(),(x.sum(2)==1).sum(1).mean(),entropy,maximum/100,add,single,
                    0 if last is None else 100*(last!=x).any((1,2)).mean(),
                    (x[::2]!=x[1::2]).sum((1,2)).mean(),origin,tied,adjacent]
            assert len(vals)==len(LABELS)
            line.append(list(map(float,vals)))
            last = x
        data.append(line)
    text = PAGE.replace("REBUILD141","REBUILD142").replace("随机起步","数量组").replace("继承模型","流量组")
    text = text.replace("继承组在第 0 批前已经做过 960 次位置学习更新。",
                        "所有组冻结位置评分网络，仅训练增减提议。两组提议均从均匀分布开始。")
    text = text.replace("快速改善后，策略还在变化吗？","增减提议如何随训练变化？")
    text = text.replace("普通阶段的表现","典型场景的表现")
    for key,value in zip(("names","labels","notes"),(names,*zip(*LABELS))):
        start = text.index("const "+key+"=")
        end = text.index("\n",start)
        text = text[:start]+f"const {key}="+json.dumps(value,ensure_ascii=False)+";"+text[end:]
    page = text.replace("DATAHERE",json.dumps(dict(steps=STEPS,v=data),allow_nan=False))
    assert "141" not in page.split("<script>")[0] and "继承组" not in page
    (ROOT/"learning.html").write_text(page,encoding="utf8")


if __name__=="__main__":
    main()
