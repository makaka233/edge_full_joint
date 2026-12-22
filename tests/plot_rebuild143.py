"""Standalone development curves for REBUILD143."""
import json
from report_rebuild143 import ROOT, ARMS, STEPS, prev, unpack, np, probe
from plot_rebuild141 import PAGE

LABELS = [
    ("分摊时延中位数 ms","走满轨迹中位数，可能掩盖严重积压。"),
    ("合并分摊时延 ms","走满轨迹的已完成时延加在途已耗时间，按到达请求数合并。"),
    ("严重失败次数","每组每个时点共 32 条轨迹，停算或分摊至少十秒。"),
    ("停算次数","停算样本无法计算走满两小时的时延，单列。"),
    ("平均总副本数","按全部终图平均。"),
    ("平均单副本阶段数","单份副本本身不代表失败。"),
    ("采纳选择熵 bit","给定第 0 批提议，1 比特表示采纳和拒绝等概率。"),
    ("实际采纳比例","沿实际路径的增减采纳次数除以有效提议次数，包含提议集合的变化。"),
    ("高确定性占比 %","固定第 0 批输入，采纳或拒绝概率达到 99% 的比例。"),
    ("极高确定性占比 %","固定第 0 批输入，采纳或拒绝概率达到 99.9% 的比例。"),
    ("相邻时点终图改变率 %","同随机数下与上一检查点相比，终图发生变化的比例。"),
    ("两次抽样的终图单元差","同一场景下两次独立抽样的终图差异。"),
    ("与第 0 批的概率差 百分点","固定第 0 批输入，采纳概率变化绝对值的均值。"),
    ("与前一时点的概率差 百分点","固定第 0 批输入，采纳概率相邻变化绝对值的均值。"),
    ("偏好翻转率 %","固定第 0 批输入，采纳概率在相邻时点跨过 50% 的比例。"),
    ("增配采纳概率 %","固定第 0 批输入，只看增加副本的提议。"),
    ("删减采纳概率 %","固定第 0 批输入，只看减少副本的提议。"),
    ("单副本阶段增配采纳概率 %","固定第 0 批输入，只看当前行有一份副本且提议增配的步骤。"),
    ("偏向采纳的步骤占比 %","固定第 0 批输入，采纳概率超过 50% 的步骤占比。"),
]


def main():
    data,names = [],[]
    for arm in sorted(ARMS,key=lambda name:name.endswith("branch")):
        names.append(("整图 " if arm.endswith("whole") else "反事实 ")+arm[:5])
        stats = probe(arm,STEPS)
        last = None
        line = []
        for k in STEPS:
            info = [prev.read(ROOT/f"dev/{k:03}-{j}.json") for j in (0,8)]
            rows = [r for d in info for r in d["rows"][arm]]
            steps = [s[3] for d in info for t in d["paths"][arm] for s in t["steps"] if s[1]]
            full = [r for r in rows if not r["f"]]
            x = np.stack([unpack(r["steps"][0]["packed"]) for r in rows])
            _,entropy,certain,very,origin,adjacent,flip,*direction = stats[k]
            vals = [np.median([1000*r["area"]/r["n"] for r in full]),
                    1000*sum(r["area"] for r in full)/sum(r["n"] for r in full),
                    sum(bool(r["f"] or r["area"]>=10*r["n"]) for r in rows),len(rows)-len(full),
                    x.sum((1,2)).mean(),(x.sum(2)==1).sum(1).mean(),entropy,np.mean(steps),certain,very,
                    0 if last is None else 100*(last!=x).any((1,2)).mean(),
                    (x[::2]!=x[1::2]).sum((1,2)).mean(),origin,adjacent,flip,*direction]
            assert len(vals)==len(LABELS)
            line.append(list(map(float,vals)))
            last = x
        data.append(line)
    text = PAGE.replace("REBUILD141","REBUILD143").replace("随机起步","整图组").replace("继承模型","反事实组")
    text = text.replace("继承组在第 0 批前已经做过 960 次位置学习更新。",
                        "固定提议网络与位置模型，只有采纳网络更新。开发集两组均为正常抽样。")
    text = text.replace("快速改善后，策略还在变化吗？","采纳概率变得更确定时，时延有改善吗？")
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
