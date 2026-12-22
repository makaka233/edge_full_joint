"""Show actual development measurements and action distributions on fixed inputs."""
import json
from report_rebuild144 import ROOT,ARMS,STEPS,prev,unpack,np,probes
from plot_rebuild141 import PAGE

LABELS = [
    ("分摊时延中位数 ms","走满轨迹的中位数，可能掩盖少数严重积压。"),
    ("合并分摊时延 ms","走满轨迹的完成总时延加在途已耗时间，按到达数合并。"),
    ("严重失败次数","32 条轨迹中停算或分摊达到十秒的次数。"),
    ("停算次数","未走满两小时的轨迹单列。"),
    ("总副本数","所有终图平均。"),
    ("单副本阶段数","所有终图平均。单副本本身不代表失败。"),
    ("数量选择归一化熵","固定起点输入。选择熵除以同一候选集合上均匀分布的熵。"),
    ("位置选择归一化熵","固定起点输入。选择熵除以同一候选集合上均匀分布的熵。"),
    ("数量高度确定比例 %","固定起点输入。至少一个选项达到 99% 概率的步骤占比。"),
    ("位置高度确定比例 %","固定起点输入。至少一个选项达到 99% 概率的步骤占比。"),
    ("相邻检查点终图改变率 %","相同随机数下，相对上一时点有变化的终图比例。"),
    ("同一场景抽样差","两次独立抽样的终图相差单元数。"),
    ("数量相邻概率变化 × 100","固定起点输入，计算相邻时点的总变差距离乘 100。"),
    ("位置相邻概率变化 × 100","固定起点输入，计算相邻时点的总变差距离乘 100。"),
    ("数量不改动概率 %","固定起点输入，当前节点不增减的概率。"),
    ("位置不改动概率 %","固定起点输入，当前节点对不换址的概率。"),
    ("数量相对起点概率变化 × 100","固定起点输入，与第 0 批分布的总变差距离乘 100。"),
    ("位置相对起点概率变化 × 100","固定起点输入，与第 0 批分布的总变差距离乘 100。"),
]


def main():
    data,names = [],[]
    for arm in sorted(ARMS,key=lambda name:name.endswith("learned")):
        names.append(("等分 " if arm.endswith("equal") else "七参数 ")+arm[:5])
        stats,_ = probes(arm,STEPS)
        last = None
        line = []
        for k in STEPS:
            rows = [r for j in (0,8) for r in prev.read(ROOT/f"dev/{k:03}-{j}.json")["rows"][arm]]
            full = [r for r in rows if not r["f"]]
            x = np.stack([unpack(r["steps"][0]["packed"]) for r in rows])
            def both(i):
                return [stats[k,a][i] for a in ("数量","位置")]
            vals = [np.median([1000*r["area"]/r["n"] for r in full]),
                    1000*sum(r["area"] for r in full)/sum(r["n"] for r in full),
                    sum(bool(r["f"] or r["area"]>=10*r["n"]) for r in rows),len(rows)-len(full),
                    x.sum((1,2)).mean(),(x.sum(2)==1).sum(1).mean(),*both(2),*both(4),
                    0 if last is None else 100*(last!=x).any((1,2)).mean(),
                    (x[::2]!=x[1::2]).sum((1,2)).mean(),*both(7),*both(5),*both(6)]
            assert len(vals)==len(LABELS)
            line.append(list(map(float,vals)))
            last = x
        data.append(line)
    text = PAGE.replace("REBUILD141","REBUILD144").replace("随机起步","等分起图").replace("继承模型","七参数起图")
    text = text.replace("继承组在第 0 批前已经做过 960 次位置学习更新。",
                        "两种起图均继承 139 的 GATv2 评分，开发时不更新模型。概率统计跳过只有一个选项的步骤。")
    text = text.replace("快速改善后，策略还在变化吗？","直接选择部署调整后，训练还带来多少改善？")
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
