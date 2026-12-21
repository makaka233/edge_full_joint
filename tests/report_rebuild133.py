"""Read-only audit of REBUILD133 data. No model inference, updates or simulation."""
from pathlib import Path
import sys
import numpy as np
import torch

sys.path.insert(0,str(Path(__file__).resolve().parent))
from report_rebuild132 import (matrix,d,severe,paired,summarize,action,digest,weighted,
                               outcome,gap)
from training.placement_dimension import (ROOT,OLD,ARMS,EXTRA,MODELS,TEST,FIRST,PRIOR,archive,
                                          compare,read,sha,software)
from training import placement_dimension as module

OUT = Path("research/REBUILD133")
TRAIN = (*ARMS,"E")
EVAL = ("A0","B0","C0","D0","E0",*TRAIN,*EXTRA)


def check(r):
    z = outcome(r["steps"],1)
    assert (z.status,z.failure,z.arrivals,z.pending,z.area,z.delay)==(
        r["status"],r["f"],r["n"],r["pending"],r["area"],r["delay"])
    assert matrix(r).any(1).all() and np.isfinite(r["steps"][0]["lp"])


def load():
    archive()
    m = read(ROOT/"manifest.json")
    assert m["done"] and m["entry"]==sha(Path(module.__file__))
    assert m["software"]==software() and m["prior"]==PRIOR
    assert (m["calls"],m["forwards"],m["value_steps"])==(7044,13188,7680)
    assert len(m["progress"])==401 and m["seconds"]<6600 and m["size"]<1_000_000_000
    train,ev,logs = {},{},{}
    errors,updates = [],0
    first = None
    for idx,k in enumerate(MODELS):
        root,old = ROOT/str(k),OLD/str(k)
        for j,rec in zip((0,96),m["checks"][idx]):
            assert rec["row"]==read(old/f"eval-{j}.json")["groups"][0][0]
            assert rec["sha"]==sha(old/f"policy-{j:03}.pt")
            check(rec["row"])
        for tag in EVAL:
            obj = read(root/f"eval-{tag}.json")
            assert obj["tag"]==tag
            if tag=="D":
                assert obj["calls"]==3522
            if tag in EXTRA[2:]:
                assert sorted(obj["order"])==list(range(32 if tag=="topology" else 22))
            if tag in ("E","add","rank1"):
                a = np.asarray(obj["log"])
                assert a.shape==(160,6) and np.isfinite(a).all()
                assert (a[:,0]==[32,16,8,4,2]*32).all() and (a[:,4]<=a[:,3]+1e-9).all()
                logs[k,tag] = a
            rows = sum(obj["groups"],[])
            assert [r["seed"] for r in rows]==TEST*2
            for r in rows:
                check(r)
            if first is None:
                first = rows
            for group in obj["groups"]:
                compare(first[:16],group)
            ev[k,tag] = rows
            if tag in ("A0","B0","C0"):
                assert first==rows
        for tag in TRAIN:
            folder = old if tag=="E" else root/tag
            train[k,tag] = []
            for j in range(1,97):
                obj = read(folder/f"train-{j:03}.json")
                rows,stats = obj["rows"],obj["stats"]
                assert [r["seed"] for r in rows]==list(range(FIRST+8*(j-1),FIRST+8*j))
                compare(read(old/f"train-{j:03}.json")["rows"],rows)
                for r in rows:
                    check(r)
                if tag!="E":
                    errors.append(stats["error"])
                    updates += int(stats["updated"])
                train[k,tag].append(obj)
            if tag!="E":
                for j in (0,24,48,72,96):
                    path = folder/f"policy-{j:03}.pt"
                    obj = torch.load(path,map_location="cpu",weights_only=True)
                    assert obj["source"]==m["sha"] and obj["origin"]==dict(control=tag,entry=m["entry"])
                    assert obj["step"]==j and obj["cfg"]["seed"]==k
                    if not j:
                        assert obj["digest"]==m["initial"][tag][idx]
                assert read(folder/"latest.json")["sha"]==sha(path)
        for tag in TRAIN:
            for j,obj in enumerate(train[k,tag]):
                compare(train[MODELS[0],tag][j]["rows"],obj["rows"])
    assert updates==m["updates"] and max(errors)<1e-8
    files = [*ROOT.rglob("*.json"),*ROOT.rglob("*.pt")]
    return m,ev,logs,train,max(errors),digest(ROOT,files),len(files)


def fmt(x):
    if x is None:
        return "—"
    if isinstance(x,(float,np.floating)):
        return f"{x:.2f}"
    return str(x)


def table(head,rows):
    h = head.split()
    lines = [h,["---"]*len(h),*rows]
    assert all(len(r)==len(h) for r in lines),head
    return "\n".join("|"+"|".join(map(fmt,r))+"|" for r in lines)


def votes(pairs):
    values = [gap([(x,y) for x,y in pairs if x["seed"]==i]) for i in TEST]
    return "/".join(str(sum(v is not None and np.sign(v)==s for v in values)) for s in (1,-1,0))


def contrast(k,a,b,ev):
    x,y = ev[k,a],ev[k,b]
    p = paired(x,y)
    sub = [(i,j) for i,j in zip(x,y) if not i["f"] and not j["f"] and max(d(i),d(j))<1000]
    dif = [d(i)-d(j) for i,j in sub]
    return [k,a,b,"/".join(map(str,p["stops"])),"/".join(map(str,p["bad"])),
            p["n"],p["delta"],f'{p["wins"]}/{p["losses"]}/{p["ties"]}',
            p["edge"],p["edgegap"],p["sub"],p["subgap"],np.median(dif) if dif else None,votes(sub)]


def changed(x,y):
    arr = np.stack([matrix(i).astype(int)-matrix(j) for i,j in zip(x,y)])
    diff = np.abs(arr).sum((1,2))
    count = np.abs(arr.sum(2)).sum(1)
    return [int(sum(diff>0)),int(sum(count>0)),diff.mean(),count.mean(),int(diff.max())]


def stats(g):
    s,a = summarize(g),action(g)
    full = [r for r in g if not r["f"]]
    return [s[q] for q in ("risk","severe","good","median","q1","q3","mean","completed")]+[
        max((r["pending"] for r in full),default=None),a["copies"],a["single"],a["halves"]]


def summary(train):
    data,feedback = [],[]
    for (k,t),runs in train.items():
        for j in range(0,96,24):
            rows = sum([r["rows"] for r in runs[j:j+24]],[])
            data.append([k,t,j+24,*stats(rows)])
        v = np.array([b["stats"]["norms"] for b in runs])
        both = [sum(all(not r["f"] and d(r)<1000 for r in b["rows"]) for b in runs[i:i+24])
                for i in range(0,96,24)]
        full = [r for b in runs for r in b["rows"] if not r["f"]]
        mass = 100*sum(r["area"] for r in full if severe(r))/sum(r["area"] for r in full)
        s = runs[-1]["stats"]
        feedback.append([k,t,*list((v>1e-12).sum(0)),*both,mass,s["spread"],s["log_odds"],
                         " / ".join(fmt(q) for q in s["log_scale"])])
    return data,feedback


def common(ev):
    rows = []
    for k in MODELS:
        for tags in (TRAIN,("E",*EXTRA)):
            full = [p for p in zip(*(ev[k,t] for t in tags)) if all(not r["f"] for r in p)]
            edge = [p for p in full if all(r["steps"][0]["report"]["age"]<7200 for r in p)]
            good = [p for p in full if all(d(r)<1000 for r in p)]
            for label,parts in (("共同走满",full),("共同过边界检查",edge),("共同低于一秒",good)):
                heads = set(p[0]["seed"] for p in parts)
                means = [weighted([p[j] for p in parts]) for j in range(5)]
                diff = [gap([(p[0],p[-1]) for p in parts if p[0]["seed"]!=h]) for h in heads] if len(heads)>1 else []
                rows.append([k,label,"/".join(tags),len(parts),len(heads),*means,
                             min(diff,default=None),max(diff,default=None)])
    return rows


def repeated(ev):
    rows = []
    for k in MODELS:
        for t in (*TRAIN,*EXTRA):
            x = ev[k,t]
            pairs = list(zip(x[:16],x[16:]))
            counts = [sum(sum(not r["f"] and d(r)<1000 for r in p)==v for p in pairs) for v in (2,1,0)]
            sub = [abs(d(a)-d(b)) for a,b in pairs if not a["f"] and not b["f"] and max(d(a),d(b))<1000]
            assert len(sub)==counts[0]
            rows.append([k,t,*counts,np.median(sub) if sub else None,max(sub,default=None)])
    return rows


def main():
    from plot_rebuild133 import plot
    m,ev,logs,train,error,key,n = load()
    plot(ROOT,MODELS,TRAIN,ev,train,stats)
    data,feedback = summary(train)
    perf = "停算 严重 低于一秒 中位 Q1 Q3 分摊均值 完成均值 最大在途 副本 单份 跨半区"
    arms = [(t+"0",t) for t in TRAIN]+[(t,"E") for t in ARMS]+[
        ("A","B"),("B","C"),("C","D")]+[(t,"E") for t in EXTRA]
    pulse,change,examples = [],[],[]
    for k in MODELS:
        a = logs[k,"E"]
        for w in [32,16,8,4,2,None]:
            b = a if w is None else a[a[:,0]==w]
            _,count,total,res,top,_ = b.sum(0)
            pulse.append([k,w or "总计",int(count),total,res,100*res/total,
                          100*top/res,100*(res-top)/total,b[:,5].max()])
        for t in (*ARMS,*EXTRA):
            change.append([k,t,*changed(ev[k,t],ev[k,"E"])])
        for j,r in enumerate(ev[k,"E"]):
            if r["f"] or d(r)>=1000 or any(severe(ev[k,t][j]) for t in EXTRA):
                examples.append([k,r["seed"],1+j//16,*[
                    "停" if ev[k,t][j]["f"] else d(ev[k,t][j]) for t in (*TRAIN,*EXTRA)]])
    parts = [
        "# REBUILD133　首装策略与打分干预的配对记录",
        f"执行提交 `{m['sha']}`。[事前协议](PROTOCOL.md)与[离线核验程序](../../tests/report_rebuild133.py)。"
        "时延单位均为毫秒。首期分摊时延为已完成请求时延加在途请求已历时间之和除以到达数，完成均值仅计已完成的请求。"
        "停算没有完整两小时的时延，绝不填零。严重含停算或走满且分摊至少十秒。低于一秒要求走满。",
        "## 新场景检验",
        "编号带 0 是未训练起点，A0、B0、C0 在两组完全相同，合列一次。每行 16 个场景各抽两次，末批一律用第 96 批。"
        "A 全局偏好，B 加阶段，C 再加固定节点，D 局部网络，E 完整图网络。备选干预依次为仅可加项、再加一维交互、错配路径和错配依赖。"
        "分位数按图，均值按请求数，时延和最大在途只用走满项。副本是每图副本总数均值，单份为仅一份副本的阶段数均值，跨半区为两半均部署的阶段数均值，均含停算图。",
        table("组别 策略 "+perf,[[k,t,*stats(ev[k,t])] for k in MODELS for t in EVAL
                              if t not in ("B0","C0") and (k==MODELS[0] or t!="A0")]),
        "## 配对差异",
        "差值取左减右，正数表示右侧用时更少。停算和严重分别列右侧新增/消除的次数。"
        "共同走满时按请求合并。胜/负/平是右侧每个场景合并两次的结果，仅计两次均配齐的场景。"
        "边界检查要求双方均走满且在途已历时间之和小于 7200 请求·秒。"
        "双方低于一秒时另列按请求合并的差、逐对差的中位数和按场景胜/负/平（场景至少一对符合即计入）。"
        "条件子集会随策略改变，不能代替全部样本。",
        table("组别 左 右 停算 严重 走满对数 差 场景胜/负/平 边界对数 差 低于一秒对数 差 中位差 场景胜/负/平",
              [contrast(k,a,b,ev) for k in MODELS for a,b in arms]),
        "## 补充敏感性检查",
        "以下为查看部分结果后增加的离线描述。固定同一组五种方法共同满足条件的样本，五列为按请求合并的分摊时延。"
        "每次删去一个入选场景的全部记录，报告第一列减第五列的差值范围。它体现单场景的影响，不是置信区间。"
        "两类五元组的顺序不同。",
        table("组别 条件 顺序 抽样数 场景数 一 二 三 四 五 删一最小差 删一最大差",common(ev)),
        "同一场景的两次独立抽样中有几次走满且低于一秒，列出相应场景数。仅对两次都符合的场景统计两次分摊时延绝对差。",
        table("组别 策略 两次 一次 零次 绝对差中位 最大绝对差",repeated(ev)),
        "## 分数分解及实际动作",
        "只在未改动的 E 路径上计量，父集合宽度 32 到 2。格数为有效阶段与子集合组合数，不重复计算两个混合分量。"
        "各分量在各层有效格分别去均值后合计平方和，各分量等权。残差是去掉阶段和子集合可加项留下的部分。"
        "首维解释率以残差为分母，剩余占比以去均值总平方和为分母，含补零格。最大绝对残差按原打分单位。此表不等同于动作概率或时延解释率。",
        table("组别 宽度 格数 总平方和 残差平方和 残差占比% 首维解释率% 剩余占比% 最大绝对残差",pulse),
        "与 E 对应的 32 张图相比。格差为部署矩阵中不同格数，数量差为逐阶段副本数差的绝对值之和。"
        "格差受联合抽样路径改变影响，不代表优化收益。",
        table("组别 条件 改图数 改数量向量图数 平均格差 平均数量差 最大格差",change),
        "## E 走满至少一秒、停算或任一冻结干预严重的样本",
        "此表按结果列举，不作总体比例估计。停指未走满。",
        table("组别 场景 抽样 A B C D E add rank1 topology chain",examples),
        "## 训练批次与反馈",
        "每行是截至该批的最近 24 批共 192 次实际抽样，策略和场景同时变化。E 的 96 批来自 REBUILD132。",
        table("组别 策略 截至批 "+perf,data),
        "前三个数字分别为停算、连续时延、低于一秒三项原始梯度范数超过 1e−12 的批数。接着是每 24 批中整批均走满且低于一秒的批数。"
        "严重占比指全部走满样本已发生时延中由严重样本贡献的比例，不代表梯度占比。"
        "末两项标量是首层第二分量加分及额外对数权重。五个逐层参数对 A–C 是直接偏好，对 D、E 是裁剪前对数缩放。",
        table("组别 策略 停算 时延 低于一秒 1–24 25–48 49–72 73–96 严重占比% 加分 权重 五层参数",feedback),
        "## 审计",
        f"共 {m['calls']} 次两小时推进（含提前停算），{m['forwards']} 次策略前向（含训练重算），"
        f"{m['updates']} 次策略更新，{m['value_steps']} 次价值更新。概率复算最大绝对误差 {error:.3g}。"
        f"运行 {m['seconds']:.1f} 秒，末次清单记录 {m['size']} 字节。引擎 SHA-256 `{m['software']['engine']}`。",
        f"上轮数据摘要 `{PRIOR}`。本轮 `runs/results/REBUILD133/` 内 {n} 个 JSON 和 PT 文件，"
        f"按相对路径排序，每行正斜杠相对路径、空格、文件 SHA-256、LF，合并 SHA-256 `{key}`。"
    ]
    (OUT/"EVIDENCE.md").write_text("\n\n".join(parts)+"\n",encoding="utf8")
    print(n,key)


if __name__=="__main__":
    main()
