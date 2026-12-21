"""Recalculate REBUILD129 evidence using saved records, without advancing the simulator."""
from hashlib import sha256
from pathlib import Path
import sys
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from training.load_study import ROOT, RATES, ENGINE, inputs, read, sha, label, validate_group
from training.adaptive_run import periods, quality


def joined(row, t=0):
    s = row["steps"][t]
    if s["risk"]["reason"]:
        raise ValueError("partial period")
    r = s["report"]
    return r["delay"], r["completed"], s["risk"]["area"], r["arrived"], r["pending"]


def times(rows,t=0):
    l,c,a,n,p = np.array([joined(r,t) for r in rows]).T
    return [f"{l.sum()/c.sum():.6f}",f"{a.sum()/n.sum():.6f}",
            f"{np.median(a/n):.6f}",f"{np.max(a/n):.6f}",int(p.sum()),int(p.max())]


def d(row):
    return periods(row)[0]


def table(out,headers,values):
    out.extend(["","|"+"|".join(headers)+"|","|"+"---|"*len(headers)])
    for row in values:
        assert len(row)==len(headers)
        out.append("|"+"|".join(map(str,row))+"|")
    out.append("")


def load():
    meta = read(ROOT/"manifest.json")
    specs,digest = inputs()
    assert meta["done"] and meta["source"]==digest and meta["engine"]==sha(ENGINE)
    assert meta["rates"]==list(RATES)
    groups,paths = [],[]
    for spec in specs:
        files = [ROOT/(label(spec,k)+".json") for k in range(3)]
        group = [read(p) for p in files]
        validate_group(spec,group)
        assert all(d(r) is not None for r in group)
        groups.append(group)
        paths.extend(files)
    assert sum(len(r["steps"]) for g in groups for r in g)==meta["calls"]<=267
    assert len(paths)==len(set(paths))==153
    assert meta["size"]<500000000 and meta["seconds"]<2100
    first = {}
    for g in groups:
        seed = g[0]["seed"]
        for r in g:
            s = r["steps"][0]
            sig = (s["frame"],s["streams"])
            assert sig==first.setdefault(seed,sig)
    lines = sorted(f"{p.name} {sha(p)}\n" for p in paths+[ROOT/"manifest.json"])
    return groups,meta,sha256("".join(lines).encode()).hexdigest()


def initial(out,groups):
    out.extend(["## 首个两小时","",
        "检验图来自末批模型，训练图仅含原首期未达标者。实际到达率按场景去重。"
        "其余指标按图统计。已完成均值按完成数加权，分摊均值按到达数加权，中位和最差按每张图分摊值。"
        "时延单位为秒。所有图均走满首期。最后一组为补充分解，按基准结果筛选，三档使用同一子集。"])
    sets = [("检验 12401",[g for g in groups if g[0]["h"]==1 and g[0]["model"]==12401]),
            ("检验 12402",[g for g in groups if g[0]["h"]==1 and g[0]["model"]==12402]),
            ("检验合计",[g for g in groups if g[0]["h"]==1]),
            ("训练未达标",[g for g in groups if g[0]["h"]==3]),
            ("检验中基准达标",[g for g in groups if g[0]["h"]==1 and d(g[0])<1])]
    results,paired = [],[]
    for tag,subset in sets:
        for k,rate in enumerate(RATES):
            rows = [g[k] for g in subset]
            speeds = {r["seed"]:joined(r)[3]/7200 for r in rows}
            results.append([tag,rate,len(rows),f"{np.mean(list(speeds.values())):.4f}",
                            sum(d(r)<1 for r in rows),sum(d(r)>=10 for r in rows),*times(rows)])
        for a,b in ((0,1),(1,2),(0,2)):
            change = np.array([d(g[a])-d(g[b]) for g in subset])
            paired.append([tag,f"{RATES[a]} → {RATES[b]}",len(change),int((change>0).sum()),
                           int((change<0).sum()),f"{np.median(change):.6f}",f"{change.min():.6f}",f"{change.max():.6f}"])
    table(out,["组别","名义请求/秒","图","实际请求/秒","达标","严重","已完成均值","分摊均值","中位","最差","末在途合计","末在途最大"],results)
    out.append("逐图配对。节省为高负载减低负载的单期分摊值，正值表示时延下降。")
    table(out,["组别","调整","图","下降","上升","节省中位秒","最小","最大"],paired)
    out.extend(["## 同一场景两张检验图的差异","",
                "补充描述。每个场景计算两个末批模型首图的分摊秒数之差的绝对值。"
                "末列按 32 张图计算最大单图已发生时延占全组总量的比例。"])
    gaps = []
    for k,rate in enumerate(RATES):
        rows = [g[k] for g in groups if g[0]['h']==1]
        by = {(r['seed'],r['model']):d(r) for r in rows}
        diff = [abs(by[s,12401]-by[s,12402]) for s in sorted({r['seed'] for r in rows})]
        assert len(diff)==16
        share = max(r['area'] for r in rows)/sum(r['area'] for r in rows)
        gaps.append([rate, f"{np.median(diff):.6f}",f"{max(diff):.6f}", f"{share:.2%}"])
    table(out,["名义请求/秒","差异中位秒","最大差异秒","单图最大占比"],gaps)


def repeated(out,groups):
    hard = [g for g in groups if g[0]["h"]==3]
    common = [g for g in hard if all(not r["f"] for r in g)]
    out.extend(["## 原首期未达标的 19 张图连续固定三期","",
                "停算计入严重。各期达标分母为实际进入该期的图数，停算所在期未达标。"
                "在途统计取每条分支最后一期末或触发风险的瞬间。"])
    summary,means = [],[]
    for k,rate in enumerate(RATES):
        rows = [g[k] for g in hard]
        q = quality(rows)
        ratio = []
        for j in range(3):
            values = [periods(r)[j] for r in rows if len(r["steps"])>j]
            ratio.append(f"{sum(x is not None and x<1 for x in values)}/{len(values)}")
        summary.append([rate,*ratio,q["continuous"],q["severe"],q["failed"],
                        int(np.median([r["pending"] for r in rows])),max(r["pending"] for r in rows)])
        for name,full in (("共同走满",[g[k] for g in common]),("该档走满",[r for r in rows if not r["f"]])):
            if full:
                means.append([rate,name,len(full),*times(full,-1)])
    table(out,["名义请求/秒","首期达标","第二期达标","第三期达标","连续三期","严重","停算","结束在途中位","结束在途最大"],summary)
    out.append("三档之间直接比较只看共同走满。该档走满行单列全部完成窗口者，样本组成可能变化。以下末在途统计不含停算图。")
    table(out,["名义请求/秒","口径","图","已完成均值","分摊均值","中位","最差","末在途合计","末在途最大"],means)
    rows = [g[1] for g in hard if not g[1]['f']]
    if rows:
        worst = max(rows,key=lambda r:r['area'])
        share = worst['area']/sum(r['area'] for r in rows)
        out.append(f"80 档走满的训练图中，场景 {worst['seed']} 的一张图占已发生时延总量的 {share:.2%}。")


def cell(r):
    seq = []
    for step,v in zip(r["steps"],periods(r)):
        delay = f"{v:.5f}" if v is not None else "停算"+str(step["risk"]["reason"])
        seq.append(f'{delay} ({step["report"]["pending"]})')
    return " · ".join(seq)


def main():
    if not __debug__:
        raise RuntimeError("enable assertions")
    groups,m,digest = load()
    out = ["# REBUILD129　三档到达率的逐图证据","",f'执行提交 `{m["sha"]}`。'
           "参见[预先约定](PROTOCOL.md)与[离线复核脚本](../../tests/report_rebuild129.py)。",""]
    initial(out,groups)
    repeated(out,groups)
    for h,name in ((1,"检验首图"),(3,"训练首图中原未达标者")):
        out.extend([f"## {name}","",
                    "各格依次为单期分摊秒数和括号内期末在途数。停算 1 为累计上限，2 为高在途持续超限，3 为同时触发。"])
        table(out,["场景","初始化","来源批次","基准","80","50"],
              [[g[0]["seed"],g[0]["model"],g[0]["origin"],*map(cell,g)] for g in groups if g[0]["h"]==h])
    out.extend(["## 运行身份与核对","",
                f'51 张原图全部复现基准首期。153 条分支共推进 {m["calls"]} 次，用时 {m["seconds"]:.1f} 秒，'
                f'最后一次记录占用 {m["size"]} 字节。两张首批图三档首期分摊方差 {m["variance"]:.6g} 平方秒。',"",
                f'- 输入 128 合并 SHA-256 `{m["source"]}`。',
                f'- 隔离引擎 SHA-256 `{m["engine"]}`。',
                f'- 153 份分支与清单共 154 个 JSON 的合并 SHA-256 `{digest}`。按文件名、空格、文件 SHA-256、LF 组成各行，排序后拼接。'])
    Path("research/REBUILD129/EVIDENCE.md").write_bytes(("\n".join(out)+"\n").encode("utf8"))


if __name__=="__main__":
    main()
