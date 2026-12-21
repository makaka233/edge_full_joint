"""Offline paired analysis. Operates only on saved REBUILD134 records."""
from pathlib import Path
import sys
from math import comb, log2

import numpy as np
import torch

sys.path.insert(0,str(Path(__file__).resolve().parent))
from report_rebuild132 import matrix, d, severe, summarize, gap, digest, outcome
from report_rebuild133 import table
from agents.deployment.hierarchy import ROW, GROUPS, TYPES
from training import placement_location as mod
from training.placement_location import (ROOT, OLD, PRIOR, TEST, FIRST, MODELS, ARMS, EVAL,
                                          match, read, sha, software, weights)

OUT = Path("research/REBUILD134")
PAIRS = [("base","full"),("zero","full"),("node","full"),("rank","full"),
         ("cross","full"),("topology","full"),("chain","full"),
         ("zero","node"),("zero","rank"),("zero","cross"),("node","rank"),
         ("base","node"),("base","rank"),("base","cross"),("base","zero")]


def reference(r):
    return np.unpackbits(np.frombuffer(bytes.fromhex(r["base"]),np.uint8)).reshape(22,32)


def score(r):
    return 0. if r["f"] else 1000/(1000+d(r))


def check(r):
    z = outcome(r["steps"],1)
    assert (z.status,z.failure,z.arrivals,z.pending,z.area,z.delay)==(
        r["status"],r["f"],r["n"],r["pending"],r["area"],r["delay"])
    assert np.isfinite(r["steps"][0]["lp"])
    x,b = matrix(r),reference(r)
    k = b.sum(1)
    assert (k>0).all() and np.array_equal(x.sum(1),k)
    if "options" in r:
        n = np.asarray(r["options"])
        assert (n>=k).all() and (n<=32).all() and r["error"]<1e-8
        assert np.isfinite(r["rms"]) and r["interaction"]<=r["rms"]+1e-8
    else:
        assert np.array_equal(x,b)


def load():
    m = read(ROOT/"manifest.json")
    assert m["done"] and m["entry"]==sha(Path(mod.__file__)) and m["software"]==software()
    assert m["prior"]==PRIOR==digest(OLD,[*OLD.rglob("*.json"),*OLD.rglob("*.pt")])
    assert (m["calls"],m["forwards"])==(7972,14916)
    assert m["size"]<1_000_000_000 and m["seconds"]<6900 and len(m["progress"])==395
    assert len(set(map(tuple,m["initial"].values())))==1
    ev,train,seen = {},{},{}
    updates,errors,base = 0,[],[]
    for i,k in enumerate(MODELS):
        prior = read(OLD/str(k)/"eval-A.json")
        assert m["checks"][i]==[g[0] for g in prior["groups"]]
        base += read(ROOT/str(k)/"eval-base.json")["rows"]
    base.sort(key=lambda r:r["seed"])
    assert [r["seed"] for r in base]==TEST
    for r in base:
        check(r)
    for k in MODELS:
        folder = ROOT/str(k)
        ev[k,"base"] = base
        for t in EVAL:
            obj = read(folder/f"eval-{t}.json")
            rows = obj["rows"]
            if t=="cross":
                assert obj["calls"]==3986 and obj["forwards"]==7458
            if t in ("topology","chain"):
                assert sorted(obj["order"])==list(range(32 if t=="topology" else 22))
            assert [(r["seed"],r["rep"]) for r in rows]==[(s,j) for s in TEST for j in range(4)]
            for j in range(4):
                match(base,rows[j::4])
            for r in rows:
                check(r)
                errors.append(r["error"])
            ev[k,t] = rows
        for t in ARMS:
            batches = []
            for j in range(1,97):
                obj = read(folder/f"{t}-{j:03}.json")
                rows = obj["rows"]
                assert [(r["seed"],r["rep"]) for r in rows]==[
                    (s,a) for s in range(FIRST+(j-1)*4,FIRST+j*4) for a in (0,1)]
                match(rows[::2],rows[1::2])
                match(seen.setdefault(j,rows),rows)
                if j==1:
                    assert rows==seen[1]
                np.testing.assert_allclose(weights(rows,t),obj["weights"],rtol=1e-12,atol=1e-12)
                assert np.isfinite(obj["norm"]) and obj["updated"]==(obj["norm"]>0)
                updates += int(obj["updated"])
                errors.append(obj["error"])
                for r in rows:
                    check(r)
                    errors.append(r["error"])
                batches.append(obj)
                if j%24==0:
                    snap = torch.load(folder/f"{t}-{j:03}.pt",map_location="cpu",weights_only=True)
                    assert (snap["batch"],snap["source"],snap["model"],snap["arm"])==(j,m["sha"],k,t)
                    h = mod.sha256()
                    for name,v in snap["state"].items():
                        h.update(name.encode())
                        h.update(v.numpy().tobytes())
                    assert snap["digest"]==h.hexdigest()
            train[k,t] = batches
    assert ev[MODELS[0],"zero"]==ev[MODELS[1],"zero"]
    assert m["updates"]==updates and max(errors)<1e-8
    files = [*ROOT.rglob("*.json"),*ROOT.rglob("*.pt")]
    return m,ev,train,max(errors),len(files),digest(ROOT,files)


def align(a,b):
    if len(a)!=len(b):
        assert len(a)*4==len(b)
        a = [v for v in a for _ in range(4)]
    match(a,b)
    return list(zip(a,b))


def contrast(a,b):
    pairs = align(a,b)
    sub = [(x,y) for x,y in pairs if not x["f"] and not y["f"] and max(d(x),d(y))<1000]
    full = [(x,y) for x,y in pairs if not x["f"] and not y["f"]]
    assert all(x["n"]==y["n"] for x,y in full)
    ids = sorted(set(x["seed"] for x,y in pairs))
    dif = np.asarray([np.mean([score(y)-score(x) for x,y in pairs if x["seed"]==i]) for i in ids])
    drop = (dif.sum()-dif)/(len(ids)-1)
    win,loss,tie = [int(sum(np.sign(dif)==s)) for s in (1,-1,0)]
    dr,db = (sum(int(fn(y))-int(fn(x)) for x,y in pairs) for fn in (lambda r:r["f"],severe))
    delta = gap(sub)
    passed = bool(dif.mean()>0 and win>loss and dr<=0 and db<=0 and delta is not None and delta>0)
    return [f"{dif.mean():.5f}",f"{win}/{loss}/{tie}",f"{min(drop):.5f}",f"{max(drop):.5f}",dr,db,
            len(full),gap(full),len(sub),delta,"是" if passed else "否"]


def summary(rows):
    s = summarize(rows)
    pending = [r["pending"] for r in rows if not r["f"]]
    return [len(rows),s["risk"],s["severe"],s["good"],f"{np.mean(list(map(score,rows))):.5f}",
            s["median"],s["q1"],s["q3"],s["mean"],s["completed"],
            np.median(pending) if pending else None,max(pending,default=None)]


def flexibility(rows):
    x = np.stack([matrix(r) for r in rows])
    b = np.stack([reference(r) for r in rows])
    k = b.sum(2).astype(int)
    options = np.asarray([r["options"] for r in rows])
    changed = (x!=b).any(2)
    total = sum(r["rms"]**2 for r in rows)
    inter = sum(r["interaction"]**2 for r in rows)
    return [k.sum(1).mean(),(options>k).sum(1).mean(),(options-k).mean(),
            changed.sum(1).mean(),(x!=b).sum((1,2)).mean()/2,
            np.mean([r["rms"] for r in rows]),100*inter/total if total else None]


def spread(rows):
    groups = [rows[i:i+4] for i in range(0,len(rows),4)]
    diff,sd,good = [],[],[]
    for g in groups:
        sd.append(np.std([score(r) for r in g]))
        good.append(sum(not r["f"] and d(r)<1000 for r in g))
        if good[-1]==4:
            diff.append(np.ptp([d(r) for r in g]))
    return [np.mean(sd),good.count(4),good.count(0),len(groups)-good.count(0)-good.count(4),
            np.median(diff) if diff else None,max(diff,default=None)]


def freedom(rows):
    """Count pairwise witnesses only. Never construct or execute extra actions."""
    total = np.zeros((22,6))
    for r in rows:
        x = reference(r).astype(bool)
        y = matrix(r).astype(bool)
        for i in np.random.default_rng([1341,r["seed"]]).permutation(22):
            n,k = r["options"][i],int(x[i].sum())
            assert n>=k and (n!=k or np.array_equal(x[i],y[i]))
            group = x[list(GROUPS[ROW[i]])]
            # Two same-demand rows with exclusive positions in both directions
            # can exchange one such pair without changing either node's occupancy.
            witness = bool(((group & ~x[i]).any(1) & (~group & x[i]).any(1)).any())
            total[i] += [1,n>k,not np.array_equal(x[i],y[i]),n==k and witness,
                         log2(comb(n,k)),np.count_nonzero(x[i]!=y[i])/2]
            x[i] = y[i]
    return total


def restrictions(ev,keys):
    rows,detail = [],[]
    for k,t in keys:
        counts = freedom(ev[k,t])
        total,free,changed,pairs,bits,moved = counts.sum(0)
        small = counts[ROW==0].sum(0)
        rows.append([k,t,int(total-free),int(pairs),100*pairs/(total-free),
                     100*small[4]/bits,100*small[5]/moved,bits/len(ev[k,t])])
        if t in ("zero","full"):
            for need,g in zip(TYPES,GROUPS):
                a,b,c,d1,e,f = counts[list(g)].sum(0)
                detail.append([k,t,*need,int(a),int(b),int(c),int(d1),e/a,f/a])
    return rows,detail


def drift(rows,zero):
    vals,edits = [],[]
    for x,y in align(zero,rows):
        k = reference(y).sum(1)
        # Evaluate uniform sampling on the actual prefix of y, not that of x.
        bits = sum(log2(comb(n,int(s))) for n,s in zip(y["options"],k))
        vals.append(y["steps"][0]["lp"]/np.log(2)+bits)
        edits.append(np.count_nonzero(matrix(x)!=matrix(y))/2)
    return [sum(e==0 for e in edits),np.mean(edits),f"{np.mean(vals):.6f}",
            f"{np.mean(np.abs(vals)):.6f}",f"{np.max(np.abs(vals)):.6f}"]


def signal(k,t,batches):
    values,counts = [],[]
    for j in range(0,96,24):
        part = batches[j:j+24]
        y = np.array([[r["rms"] for r in b["rows"]] for b in part])
        z = np.array([[r["interaction"] for r in b["rows"]] for b in part])
        means = y.mean(1)
        values.append([k,t,j+24,f"{means.mean():.5f}",f"{means.max():.5f}",
                       f"{z.mean():.5f}",f"{np.median([b['norm'] for b in part]):.5f}"])
    mass = np.zeros(3)
    number = np.zeros(3,int)
    for b in batches:
        for x,y in zip(b["rows"][::2],b["rows"][1::2]):
            low = sum(not r["f"] and d(r)<1000 for r in (x,y))
            number[low] += 1
            mass[low] += abs(score(x)-score(y))
    assert sum(number)==384
    counts = [k,t,*number[::-1],*(100*mass[::-1]/mass.sum())]
    return values,counts

def details(k,ev):
    out = []
    for i,s in enumerate(TEST):
        line = [s]
        for t in ("base",*EVAL):
            part = ev[k,t][i:i+1] if t=="base" else ev[k,t][4*i:4*i+4]
            line.append(" / ".join("停" if r["f"] else str(round(d(r))) for r in part))
        out.append(line)
    return table("场景 起图 等概率 公共 一维 完整 跨状态 路径错配 依赖错配",out)


def main():
    from plot_rebuild134 import plot
    m,ev,train,err,n,h = load()
    plot(ROOT,ev)
    keys = [(k,t) for k in MODELS for t in EVAL if k==MODELS[0] or t!="zero"]
    limits,detail = restrictions(ev,keys)
    pairs = [[k,a,b,*contrast(ev[k,a],ev[k,b])] for k in MODELS for a,b in PAIRS]
    segments,learning,timing,pairdata = [],[],[],[]
    for (k,t),batches in train.items():
        trajectory,pairline = signal(k,t,batches)
        timing.extend(trajectory)
        pairdata.append(pairline)
        for a in range(0,96,24):
            rows = sum([b["rows"] for b in batches[a:a+24]],[])
            segments.append([k,t,a+24,*summary(rows)])
        rms = [float(np.sqrt(np.mean(np.square([weights(b["rows"],arm) for b in batches]))))
               for arm in ("full","cross")]
        learning.append([k,t,sum(b["updated"] for b in batches),sum(b["norm"]>1 for b in batches),
                         *[f"{v:.5f}" for v in rms]])
    headline = "张数 停算 严重 低于一秒 回报 中位数 Q1 Q3 分摊均值 完成均值 在途中位 在途最大"
    items = [
        "# REBUILD134　逐阶段固定数量后的选址证据",
        f"运行提交 `{m['sha']}`。[事前协议](PROTOCOL.md)与[核验程序](../../tests/report_rebuild134.py)。"
        "base 为七参数起图，zero 为逐行等概率抽样，node 为公共节点打分，rank 允许一维交互，full 为完整交互，"
        "cross 与 full 同结构但基线来自其他状态，topology 和 chain 分别打乱 full 所见路径与前后继。",
        "## 32 个新场景",
        "起图每处一张，其他条件各四张。等概率两份记录逐项相同，合列一次。时延单位毫秒。分摊时延为已完成时延加在途请求已历时间之和除以到达数。"
        "走满回报为 1/(1＋分摊秒数)，停算回报为零。严重含停算或走满且分摊至少十秒。低于一秒要求走满。"
        "分位数按图计算，两类时延均值按到达数或完成数分别合并。时延和期末在途只含走满样本。",
        table("组别 策略 "+headline,[["共用","base",*summary(ev[MODELS[0],"base"])]]+
              [[k,t,*summary(ev[k,t])] for k,t in keys]),
        "## 预定对照",
        "右侧相对左侧的回报增量按场景先平均，胜负平各计场景数。每次删掉一个场景取增量最小、最大值。"
        "停算及严重差是右侧减左侧次数，起图按每场景四次对齐，没有追加独立重复。"
        "时延差取左减右，正数表示右侧更快。共同走满和双方低于一秒的配对都按请求数合并。"
        "通过要求回报增量为正、胜多于负、停算与严重次数均不增加、双方低于一秒时合并时延下降。跨初始化判断需要两组都通过。",
        table("组别 左 右 回报增量 胜/负/平 删一最小 删一最大 停算差 严重差 走满对数 时延差 低于一秒对数 时延差 通过",pairs),
        "## 可选位置与动作变化",
        "以每张图为单位取均值。可动阶段数指处理该行时合法节点数多于所需数量的行数。余选数为平均每行合法节点数减去所需数量。"
        "换行数指实际位置改变的阶段数，移动份数为不同格数的一半。每一行的数量变化均为零。"
        "打分取逐行去均值的均方根。交互百分比为再减公共节点均值后全部残差平方和占去行均值后平方和的比例。",
        table("组别 策略 副本总数 可动阶段数 余选数 换行数 移动份数 打分 交互%",[[k,t,*flexibility(ev[k,t])] for k,t in keys]),
        "补充检查训练后策略与等概率抽样相差多少。前两列是在同一随机数起点下与等概率组生成相同图的次数及平均移位份数。"
        "另在训练后实际抽到的每张图上，根据它自己的逐行可选数，重算等概率策略抽中这张图的概率。"
        "列出实际策略概率除以等概率策略概率后以 2 为底的对数，汇总均值、绝对值均值和最大绝对值。"
        "样本均值可能为负，不等于精确的分布距离。共用随机数时相同图的比例也不等于独立抽样相同的概率。",
        table("组别 策略 相同图数 平均移位 对数比均值 绝对值均值 最大绝对值",
              [[k,t,*drift(ev[k,t],ev[k,"zero"])] for k,t in keys]),
        "同场景四次抽样的回报标准差先逐场景计算，再取平均。下三列为四次、零次、部分走满且低于一秒的场景数。"
        "时延极差仅在四次都低于一秒的场景内计算，不是实际选择最优动作的收益。",
        table("组别 策略 回报波动 四次 零次 部分 极差中位 极差最大",[[k,t,*spread(ev[k,t])] for k,t in keys]),
        "## 补充检查　逐行抽样的限制",
        "观察等概率组后追加的离线统计。按已记录的顺序重建每行选择之前的部分部署。"
        "当另一行资源需求相同，且两行各有对方没有的位置时，同时交换一对独占位置即可保持两行数量及两个节点的资源占用。"
        "统计当前行无单行选择却有此类双行交换的次数。只算存在性，不生成或仿真任何新图。"
        "比例以所有无选择行次为分母，属于存在其他合法位置的下界。"
        "每一步的组合数取合法节点数中选定量的二项式系数，以 2 为底取对数，沿实测顺序求和。"
        "这是沿当前抽样路径的局部选择量，不能当作完整可达矩阵总数的对数。小阶段为需求（2，4）的六行。",
        table("组别 策略 无选择行次 有双行交换 占比% 小阶段选择量占比% 小阶段移动份数占比% 每图选择量",limits),
        table("组别 策略 RAM SSD 行次 有选择 实际换址 无选择但可双行交换 每行选择量 每行移动份数",detail),
        "## 训练过程",
        "每行含截至该批最近 24 批共 192 次训练抽样，场景随批次变化。",
        table("组别 策略 截至批 "+headline,segments),
        "同一批已存回报分别减同状态另一样本或另外三个状态六个样本的均值，列出两种差值的均方根。"
        "这些量不能直接解释成策略梯度的方差。裁剪计原始梯度范数大于 1 的批数。",
        table("组别 策略 更新批数 裁剪批数 同状态 跨状态",learning),
        "## 补充检查　训练中打分和反馈的变化",
        "查看公共与一维组后补充。每张图取逐行去均值后打分的均方根，及再去掉公共节点项后交互打分的均方根。"
        "每批先对八张图取平均，下表每行列最近 24 批的均值与最高批均值。梯度列是裁剪前范数的中位数。"
        "场景随批变化，没有用中途权重在检验集选优。",
        table("组别 策略 截至批 打分均值 打分最高 交互均值 梯度中位",timing),
        "每组 384 对同状态样本按低于一秒的张数分类，分别统计对数及其对绝对回报差之和的贡献。"
        "前三种策略直接用该差给动作分配更新权重。cross 的同状态差仅供描述，不是该组的实际权重。"
        "贡献占比不是梯度向量或更新量的占比。",
        table("组别 策略 两张 一张 零张 两张占比% 一张占比% 零张占比%",pairdata),
        "## 各场景分摊时延",
        "逐次列出，单位毫秒，四舍五入。停代表提前停算。两个初始化重复引用相同起图和等概率记录。",
        *[f"### {k}\n\n"+details(k,ev) for k in MODELS],
        "## 审计",
        f"推进 {m['calls']} 次，含提前停算。策略前向 {m['forwards']} 次，含起图和训练重算。实际更新 {m['updates']} 次。"
        f"本轮位置联合对数概率最大偏差 {err:.3g}。运行 {m['seconds']:.1f} 秒。末次清单记录 {m['size']} 字节。",
        f"引擎 SHA-256 `{m['software']['engine']}`。133 数据摘要 `{PRIOR}`。本轮 `runs/results/REBUILD134/` 内 {n} 份 JSON 和 PT 文件"
        f"按路径排序，每行正斜杠相对路径、空格、文件 SHA-256、LF，合并 SHA-256 `{h}`。"
    ]
    (OUT/"EVIDENCE.md").write_text("\n\n".join(items)+"\n",encoding="utf8")
    print(n,h)


if __name__=="__main__":
    main()
