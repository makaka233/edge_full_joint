"""Read-only verification and report for REBUILD136. No policy or engine calls."""
from pathlib import Path
from hashlib import sha256
import sys

import numpy as np
import torch

sys.path.insert(0,str(Path(__file__).resolve().parent))
from report_rebuild132 import matrix,d,severe,summarize,gap,digest,outcome
from report_rebuild133 import table
from training import placement_credit as mod
from training.placement_credit import (ROOT,OLD,PRIOR,ARMS,MODELS,TEST,FIRST,RANK,NEED,sha,read,
                                       software,match,unpack,schedule,multiplier,reward)

OUT = Path("research/REBUILD136")
TAGS = ("zero",*ARMS)
PAIRS = [(a,t) for a in ("base","zero") for t in ARMS] + [
    ("node","eight"),("node_cf","one_cf"),("node_cf","eight_cf"),
    ("one_cf","eight_cf"),("node","node_cf"),("eight","eight_cf"),("base","zero")]


def flatten(groups):
    return [r for g in groups for r in g["rows"]]


def verify_groups(g,kind,training=False):
    rows = g["rows"]
    seed = g["seed"]
    assert len(rows)==(2 if training else 5 if kind=="probe" else 4)
    for j,r in enumerate(rows):
        assert (r["seed"],r["rep"])==(seed,j)
        match([rows[0]],[r])
        z = outcome(r["steps"],1)
        assert (r["f"],r["n"],r["area"],r["pending"],r["status"])==(
            z.failure,z.arrivals,z.area,z.pending,z.status)
        assert r["trace"][-1]==r["steps"][0]["packed"] and r["lp"]==r["steps"][0]["lp"]
        b = unpack(r["base"])
        assert b.any(1).all() and np.array_equal(matrix(r).sum(1),b.sum(1))
        if kind=="probe":
            x = matrix(r)
            assert np.array_equal(x.sum(0),b.sum(0)) and np.array_equal(x.T@NEED,b.T@NEED)
            assert (x!=b).sum()==(4 if j else 0)
            continue
        assert np.isfinite(r["lp"]) and r["lp"]<=1e-8 and r["error"]<1e-8
        x = b
        plan = schedule(seed,0 if training else j)[:5]
        assert len(r["trace"])==5
        for layer,cols in zip(r["trace"],plan):
            y = unpack(layer)
            u,v = zip(*cols)
            assert np.array_equal(x[:,u]+x[:,v],y[:,u]+y[:,v])
            x = y
    if kind=="probe":
        assert len(set(r["trace"][0] for r in rows))==5
        return
    diag = g["diag"]
    rank = 0 if kind=="zero" else RANK[kind.split("_")[0]]
    assert np.isfinite(diag["rms"]) and diag["singular"][rank]<1e-8
    if not training:
        if kind!="zero":
            m = np.array(diag["margins"])
            assert m.shape==(4,2) and np.isfinite(m).all()
            if rank==0:
                assert np.max(abs(m))<1e-9
        return
    a,b = rows
    assert abs(g["coefficient"]-multiplier(a)*(reward(a)-reward(b))/2)<1e-10
    if kind.endswith("_cf"):
        t,j,n,i,p,mass = a["focus"]
        assert a["trace"][:t]==b["trace"][:t] and a["focus"][:3]==b["focus"][:3]
        if n:
            assert i!=b["focus"][3] and abs(p+mass-1)<1e-10 and mass>0
            diff = unpack(a["trace"][t])!=unpack(b["trace"][t])
            assert np.where(diff.any(0))[0].tolist()==list(plan[t][j])
        else:
            assert a["trace"]==b["trace"]
    else:
        assert a["focus"] is b["focus"] is None


def load():
    m = read(ROOT/"manifest.json")
    assert m["done"] and m["prior"]==PRIOR==digest(OLD,OLD.rglob("*.json"))
    assert m["entry"]==sha(Path(mod.__file__)) and m["software"]==software()
    assert (m["calls"],m["allowance"],m["forwards"])==(9380,19008,10176)
    assert m["seconds"]<7800 and m["size"]<1_000_000_000 and len(m["progress"])==490
    assert len(set(map(tuple,m["initial"].values())))==1
    old = read(OLD/"5.json")
    probe = []
    for i,k in enumerate(MODELS):
        assert m["checks"][i]==[old[4*j] for j in (i,i+2)]
        probe.extend(read(ROOT/str(k)/"eval-probe.json"))
    probe.sort(key=lambda g:g["seed"])
    assert [g["seed"] for g in probe]==TEST
    for g in probe:
        verify_groups(g,"probe")
    ev,groups,training = {},{},{}
    checks,first = {},None
    updates,errors = 0,[]
    for k in MODELS:
        folder = ROOT/str(k)
        ev[k,"base"] = [g["rows"][0] for g in probe]
        for tag in TAGS:
            val = groups[k,tag] = read(folder/f"eval-{tag}.json")
            assert [g["seed"] for g in val]==TEST
            for g in val:
                verify_groups(g,tag)
            rows = ev[k,tag] = flatten(val)
            for j in range(4):
                match(ev[k,"base"],rows[j::4])
            errors.extend(r["error"] for r in rows)
        for tag in ARMS:
            batches = training[k,tag] = []
            for j in range(1,97):
                obj = read(folder/f"{tag}-{j:03}.json")
                part = obj["groups"]
                assert [g["seed"] for g in part]==list(range(FIRST+4*(j-1),FIRST+4*j))
                for g in part:
                    verify_groups(g,tag,True)
                rows = flatten(part)
                match(checks.setdefault(j,rows),rows)
                if j==1:
                    ref = [r["trace"] for r in rows[::2]]
                    if first is None:
                        first = ref
                    assert ref==first
                assert obj["updated"]==(obj["norm"]>0) and np.isfinite(obj["norm"])
                updates += int(obj["updated"])
                errors.append(obj["error"])
                errors.extend(r["error"] for r in rows)
                batches.append(obj)
                if not j%24:
                    snap = torch.load(folder/f"{tag}-{j:03}.pt",map_location="cpu",weights_only=True)
                    assert (snap["model"],snap["source"],snap["arm"],snap["batch"])==(k,m["sha"],tag,j)
                    h = sha256()
                    for name,p in snap["state"].items():
                        h.update(name.encode())
                        h.update(p.numpy().tobytes())
                    assert h.hexdigest()==snap["digest"]
    assert groups[MODELS[0],"zero"]==groups[MODELS[1],"zero"]
    assert updates==m["updates"] and max(errors)<1e-8
    files = [*ROOT.rglob("*.json"),*ROOT.rglob("*.pt")]
    return m,ev,groups,training,probe,max(errors),len(files),digest(ROOT,files)


def low(r):
    return not r["f"] and d(r)<1000


def stats(rows):
    a = summarize(rows)
    ok = [r for r in rows if not r["f"]]
    return [len(rows),a["risk"],a["severe"],a["good"],a["completed"],a["mean"],a["median"],
            a["q3"],max((r["pending"] for r in ok),default=None),
            max((r["steps"][0]["report"]["age"] for r in ok),default=None),
            f"{np.mean(list(map(reward,rows))):.5f}"]


def completed(rows):
    reports = [r["steps"][0]["report"] for r in rows]
    return 1000*sum(r["delay"] for r in reports)/sum(r["completed"] for r in reports)


def cg(pairs):
    x,y = zip(*pairs)
    return completed(x)-completed(y)


def votes(pairs):
    by = {x["seed"] for x,y in pairs}
    vals = [gap([(a,b) for a,b in pairs if a["seed"]==s]) for s in by]
    return [sum(int(np.sign(v))==i for v in vals) for i in (1,-1,0)]


def comparison(a,b):
    if len(a)!=len(b):
        assert len(a)*4==len(b)
        a = [r for r in a for _ in range(4)]
    match(a,b)
    full = [(x,y) for x,y in zip(a,b) if not x["f"] and not y["f"]]
    assert all(x["n"]==y["n"] for x,y in full)
    sub = [(x,y) for x,y in full if low(x) and low(y)]
    dr,db = (sum(int(fn(y))-int(fn(x)) for x,y in zip(a,b)) for fn in (lambda r:r["f"],severe))
    allvotes,subvotes = votes(full),votes(sub)
    diff,fd,sd = cg(full),gap(full),gap(sub)
    passed = (dr<=0 and db<=0 and diff>0 and fd>0 and sd is not None and sd>0 and
              subvotes[0]>subvotes[1] and allvotes[0]>allvotes[1])
    vals = []
    for i in TEST:
        v = [(x,y) for x,y in full if x["seed"]!=i]
        s = [(x,y) for x,y in sub if x["seed"]!=i]
        if v and s:
            vals.append([cg(v),gap(v),gap(s)])
    extremes = np.asarray(vals)
    return ([dr,db,len(full),diff,fd,"/".join(map(str,allvotes)),len(sub),sd,
             "/".join(map(str,subvotes)),"是" if passed else "否"],
            [v for col in extremes.T for v in (col.min(),col.max())])

def scene_votes(a):
    vals = [sum(v[2] for v in a if v[0]==s) for s in TEST if any(v[0]==s for v in a)]
    return "/".join(str(sum(np.sign(v)==i for v in vals)) for i in [1,-1,0])


def ranking(probe,groups,scope):
    results = []
    for g,z in zip(probe,groups):
        assert z["seed"]==g["seed"]
        base = g["rows"][0]
        for alt,(f,r) in zip(g["rows"][1:],z["diag"]["margins"]):
            if base["f"] or alt["f"] or d(base)==d(alt):
                continue
            if scope=="low" and not (low(base) and low(alt)):
                continue
            delta = d(base)-d(alt)
            left,right = [int(np.sign(delta)*np.sign(v)) if abs(v)>1e-9 else 0 for v in (f,r)]
            results.append((g["seed"],delta,left,right))
    n = len(results)
    c,w,t = [sum(q[2]==i for q in results) for i in (1,-1,0)]
    consistent = sum(q[2]==q[3]!=0 for q in results)
    both = sum(q[2]==q[3]==1 for q in results)
    weight = 100*sum(abs(q[1]) for q in results if q[2]==1)/sum(abs(q[1]) for q in results)
    sensitivity = [100*sum(q[2]==1 for q in results if q[0]!=s)/sum(q[0]!=s for q in results)
                   for s in TEST]
    return [n,c,w,t,100*c/n,weight,consistent,both,scene_votes(results),min(sensitivity),max(sensitivity)]


def preference(probe,groups):
    """Exploratory, conditional odds only. Never uses a sample to select deployment."""
    diff,logits = [],[]
    for g,z in zip(probe,groups):
        x = g["rows"][0]
        for y,(f,_) in zip(g["rows"][1:],z["diag"]["margins"]):
            if low(x) and low(y) and d(x)!=d(y):
                diff.append(d(x)-d(y))
                logits.append(f)
    diff,logits = np.array(diff),np.array(logits)
    probs = 1/(1+np.exp(-logits))
    higher = np.where(diff>0,probs,1-probs)
    sums = []
    for sign in (1,-1):
        ok = np.sign(diff)==sign
        sums.extend([int(ok.sum()),int(((sign*logits>1e-9)&ok).sum())])
    v = (probs-.5)*diff
    return [*sums,f"{100*higher.mean():.5f}",f"{100*np.abs(probs-.5).mean():.5f}",
            f"{v.mean():.6f}",f"{np.mean(np.abs(diff))/2:.5f}"]


def credit(batches):
    pairs = [g for b in batches for g in b["groups"]]
    bylayer,train = [],[]
    for t in range(-1,5):
        groups = [g for g in pairs if (g["rows"][0]["focus"] or [-1])[0]==t]
        if not groups:
            continue
        rows = [g["rows"] for g in groups]
        kept = [x["trace"][-1]!=y["trace"][-1] for x,y in rows]
        delta = [abs(d(x)-d(y)) for x,y in rows if low(x) and low(y)]
        bylayer.append([t+1 or "整图",len(rows),sum(kept),
                        np.mean([(matrix(x)!=matrix(y)).sum()/2 for x,y in rows]),
                        sum(severe(x)!=severe(y) for x,y in rows),len(delta),np.median(delta) if delta else None])
    for j in range(0,96,24):
        block = batches[j:j+24]
        p = [g for b in block for g in b["groups"]]
        # The forced alternative is not an on-policy sample.
        rows = [g["rows"][0] for g in p]
        s = summarize(rows)
        grad = np.median([b["norm"] for b in block])
        train.append([j+24,s["risk"],s["severe"],s["good"],s["median"],s["completed"],
                      f"{np.mean([g['diag']['rms'] for g in p]):.5f}",
                      f"{np.mean([g['diag']['interaction'] for g in p]):.5f}",f"{grad:.5f}",
                      sum(b["norm"]>1 for b in block),sum(b["updated"] for b in block)])
    contributions = [abs(g["coefficient"]) for g in pairs]
    sub = [sum(low(r) for r in g["rows"]) for g in pairs]
    exposure = [sub.count(j) for j in (2,1,0)]
    mass = [100*sum(v for n,v in zip(sub,contributions) if n==j)/sum(contributions) for j in (2,1,0)]
    return bylayer,train,[*exposure,*mass]


def structure(tag,groups,ev):
    rows,zero = ev[tag],ev[tag[0],"zero"]
    sv = np.asarray([g["diag"]["singular"] for g in groups])
    score = np.array([g["diag"]["rms"] for g in groups])
    inter = np.array([g["diag"]["interaction"] for g in groups])
    frac = lambda a,b:100*float(np.square(a).sum()/np.square(b).sum()) if np.any(b) else None
    same = [(a["trace"][-1]==b["trace"][-1]) for a,b in zip(rows,zero)]
    moves = [(matrix(a)!=matrix(b)).sum()/2 for a,b in zip(rows,zero)]
    return [f"{np.mean(score):.6f}",f"{np.mean(inter):.6f}",frac(inter,score),
            frac(sv[:,0],sv) if tag[1].split("_")[0]!="node" else None,
            sum(same),np.mean(moves),sum(low(r) for r in rows)]


def exposure(batches):
    # Local changes versus the actual deployments sent to the engine.
    seen = []
    for b in batches:
        for g in b["groups"]:
            a,y = g["rows"]
            t,j,n,*_ = a["focus"]
            if not n:
                continue
            x,z = (unpack(r["trace"][t]) for r in (a,y))
            equal = np.array_equal(x.sum(0),z.sum(0))
            exact = equal and np.array_equal(x.T@NEED,z.T@NEED)
            final = matrix(a).astype(int)-matrix(y)
            same = np.array_equal(x.astype(int)-z,final)
            seen.append((equal,exact,same,not final.any(),abs(g["coefficient"]),
                         abs(d(a)-d(y)) if low(a) and low(y) else None))
    exact = [r for r in seen if r[1]]
    sub = [r[5] for r in exact if r[5] is not None]
    mass = 100*sum(r[4] for r in exact)/sum(r[4] for r in seen)
    return [len(seen),sum(r[0] for r in seen),len(exact),sum(r[2] for r in exact),
            sum(r[3] for r in exact),len(sub),np.median(sub) if sub else None,mass]


def tail(rows,origin,batches):
    new = sum(severe(y) and not severe(x) for x,y in zip(origin,rows))
    eliminated = sum(severe(x) and not severe(y) for x,y in zip(origin,rows))
    zeros = [b for b in batches if not b["updated"]]
    def tied(g):
        a,b = g["rows"]
        if not a["focus"]:
            return False
        t = a["focus"][0]
        return np.array_equal(unpack(a["trace"][t]).sum(0),unpack(b["trace"][t]).sum(0))
    return [summarize(rows)["share"],new,eliminated,len(zeros),
            sum(all(map(tied,b["groups"])) for b in zeros)]


def report():
    from plot_rebuild136 import plot
    m,ev,groups,train,probe,error,n,h = load()
    plot(ROOT/"credit.html",MODELS,ev,groups,probe,stats,matrix)
    keys = list(train)
    comps,drop,ranking_rows,credit_rows,times,coeff = [],[],[],[],[],[]
    for k in MODELS:
        for a,b in PAIRS:
            c,l = comparison(ev[k,a],ev[k,b])
            comps.append([k,a,b,*c])
            drop.append([k,a,b,*l])
    for k,t in keys:
        for scope in ["all","low"]:
            ranking_rows.append([k,t,scope,*ranking(probe,groups[k,t],scope)])
        c,u,v = credit(train[k,t])
        credit_rows.extend([[k,t,*r] for r in c])
        times.extend([[k,t,*r] for r in u])
        coeff.append([k,t,*v])
    control = [r for g in probe for r in g["rows"][1:]]
    diffs = [abs(d(r)-d(g["rows"][0])) for g in probe for r in g["rows"][1:]
             if low(r) and low(g["rows"][0])]
    details = []
    for k in MODELS:
        for i,seed in enumerate(TEST):
            values = []
            for t in ("base",*TAGS):
                a = ev[k,t][i:i+1] if t=="base" else ev[k,t][4*i:4*i+4]
                values.append(" / ".join("停" if r["f"] else f"{d(r):.1f}" for r in a))
            details.append([k,seed,*values])
    docs = [
        "# REBUILD136　按请求时延、交互排序与信用分配证据",
        f"执行提交 `{m['sha']}`。[事前协议](PROTOCOL.md)及[离线核验](../../tests/report_rebuild136.py)。"
        "base 为未改起图，swap 为等资源两行交换，zero 为五轮条件等概率。node 是公共节点项，one、eight 分别增加一维与八维交互。"
        "带 _cf 为反事实估计，其他训练组使用整图基线。所有时延均为毫秒。",
        "## 新场景全样本",
        "先把走满两小时的完成请求时延合计除以完成数，再另将其与在途已历时间合计除以到达数，分别列为完成、分摊。"
        "中位及上四分位按图的分摊计算。最大在途与最大已历时间总和（请求·秒）取走满项。"
        "停算单列且计入严重，走满分摊至少十秒也计严重。低于一秒要求走满。回报为训练使用的变换，仅供参考。"
        "32 个场景每处起图一次，其余四次。两组零初值逐项复现，仅列一次。",
        table("组别 策略 张数 停算 严重 低于一秒 完成 分摊 中位 Q3 最大在途 最大已历 回报",
              [["共用",t,*stats(ev[MODELS[0],t])] for t in ("base","zero")]+
              [["共用","swap",*stats(control)]]+[[k,t,*stats(ev[k,t])] for k,t in keys]),
        "补充核查严重样本占走满样本已发生总时延的比例，并按等概率组同一场景、同一抽样编号统计严重状态的新增和消除。"
        "末列为零梯度批中四个反事实替换全都维持各节点副本总数的批数。",
        table("组别 策略 严重占比% 新增 消除 零梯度批 其中四对均等份数",
              [[k,t,*tail(ev[k,t],ev[k,'zero'],train[k,t])] for k,t in keys]),
        "## 配对效果",
        "右侧相对左侧。停算与严重为右减左次数，起图仅为对齐重复引用，独立场景数仍为 32。"
        "时延取左减右，正数表示右侧更快。共同走满按各自完成数及到达数合并，场景内按到达数合并分摊，再统计场景胜负平。"
        "低于一秒须双方均符合。通过列对共同走满和普通子集均要求场景胜多于负，并按协议检查时延和风险。两组均通过再查删一场景。",
        table("组别 左 右 停算差 严重差 走满对数 完成差 分摊差 场景胜/负/平 低于一秒对数 分摊差 场景胜/负/平 通过",comps),
        "## 每次删去一个完整场景",
        "每一列均为相对于上表的 32 次删一复算范围。去掉整个场景及四次抽样，非置信区间。",
        table("组别 左 右 完成最小 完成最大 分摊最小 分摊最大 低于一秒最小 低于一秒最大",drop),
        "## 等数量、等资源交换的打分",
        f"原图和替换都低于一秒的 {len(diffs)} 对，时延绝对差中位数 {np.median(diffs):.2f}，最大 {max(diffs):.2f}。"
        "所有替换固定两端每项资源占用、每个节点副本数、每个阶段数量。比较在起图上下文中对两种分配的总分与实际分摊时延的排序，"
        "all 取双方走满且实测不同，low 另要求均低于一秒。打分差绝对值不超过 1e−9 计平。"
        "加权正确率按绝对时延差加权作为补充，易受极值影响。双向同序要求反向输入也给出相同非平排序。"
        "场景胜负平以场景内正确减错误判定，删一范围为正确百分比。重复抽样不当作独立场景。",
        table("组别 策略 范围 对数 正确 错误 打平 正确% 加权正确% 双向同序 双向正确 场景胜/负/平 删一最低% 删一最高%",ranking_rows),
        "## 补充分析　打分能把抽样概率改变多少",
        "在看到整图组排序后增加。限双方低于一秒且时延不同的交换，按起图输入计算。"
        "如果同一节点对的选择局限于这两个配置，换后概率为得分差的 sigmoid。"
        "列出两种实际快慢方向中各自判对数，选中较快者的平均条件概率、换后概率偏离 50% 的平均绝对百分点数。"
        "条件节省为相对二选一等概率的期望分摊差，在每对上先用两次实测差乘换后概率减 0.5 的结果，再按对平均。"
        "上限为每对总能选中更快者的节省。它不包括其他配置、配对顺序与后续动作，不能当作真实策略性能。",
        table("组别 策略 换后快 判对 起图快 判对 较快概率% 偏离百分点 条件节省ms 上限ms",
              [[k,t,*preference(probe,groups[k,t])] for k,t in keys]),
        "例举双方低于一秒子集中绝对时延差最大的一对，场景 136791004 的第二次交换。两列分数均为交换减起图，"
        "条件概率只针对起图输入下局部二选一。负分差代表倾向原位置。",
        table("组别 策略 起图ms 交换ms 起图输入分差 换后输入分差 选择起图%",
              [[k,t,d(probe[3]["rows"][0]),d(probe[3]["rows"][2]),f"{f:.6f}",f"{r:.6f}",f"{100/(1+np.exp(f)):.4f}"]
               for k,t in keys for f,r in [groups[k,t][3]["diag"]["margins"][1]]]),
        "## 交互与行为",
        "打分取矩阵均方根后在检验场景平均。交互为减公共节点均值后的部分，份额为平方和占比。"
        "第一方向按最大奇异值平方占交互平方和比例计算。末图与等概率条件共用随机数，列相同图数和平均移动副本数。",
        table("组别 策略 打分 交互 交互份额% 第一方向% 相同图数 移动副本 低于一秒",
              [[k,t,*structure((k,t),groups[k,t],ev)] for k,t in keys]),
        "## 训练对照",
        "反事实组按被替换的轮次分层。末图不同统计早期改变在五轮后是否仍有影响。整图两条路径各自独立。"
        "严重不同统计一条严重、另一条不严重。仅在两图均低于一秒时取绝对差中位数。",
        table("组别 策略 替换轮 对数 末图不同 平均移动份数 严重不同 双方低于一秒 绝对差中位",credit_rows),
        "按每对有几张低于一秒统计，列出对应的绝对更新系数占比，含局部抽样校正。不能解释成梯度贡献。",
        table("组别 策略 两张 一张 零张 两张占比% 一张占比% 零张占比%",coeff),
        "## 补充检查　反事实训练中直接遇到多少等资源比较",
        "在查看一维排序后补充。统计有替换的对数，其中多少保持两个节点各自副本总数，再检查 RAM 和 SSD 是否同时不变。"
        "后五列仅对三项都不变的局部交换计数。原差异保留要求终图之差完全等于替换轮的矩阵差。"
        "消失指两个终图相同。双方低于一秒时列分摊绝对差中位数。末列为该类局部交换占全部绝对更新系数的比例。"
        "局部交换条件比测试所用的特定两行交换宽，后续决策也可能改变其他位置。",
        table("组别 策略 有替换 等份数 三项均等 原差异保留 消失 双方低于一秒 绝对差中位 系数占比%",
              [[k,t,*exposure(train[k,t])] for k,t in keys if t.endswith("_cf")]),
        "每 24 批 96 个状态只取第一条原策略轨迹，避免将强制不同的备选当作原策略样本。"
        "中位按图，完成按完成数合并，梯度范数列为裁剪前中位数。末两列是范数超过 1 和实际更新的批数。",
        table("组别 策略 截至批 停算 严重 低于一秒 中位 完成 打分 交互 梯度 裁剪 更新",times),
        "## 逐场景分摊时延",
        table("组别 场景 base zero node eight node_cf one_cf eight_cf",details),
        "## 运行审计",
        f"推进 {m['calls']} 次，实际网络前向 {m['forwards']} 次，按路径单计 {m['allowance']} 次，更新 {m['updates']} 次。"
        f"对数概率最大误差 {error:.3g}，小例校正梯度最大误差 {m['expectation_error']:.3g}。用时 {m['seconds']:.1f} 秒，末次清单记录 {m['size']} 字节。",
        f"引擎 SHA-256 `{m['software']['engine']}`。135 归档 `{PRIOR}`，133 归档 `{mod.PRIOR133}`。"
        f"本轮 `runs/results/REBUILD136/` 共 {n} 份 JSON、PT 文件，按路径排序，每行正斜杠相对路径、空格、文件 SHA-256、LF，合并 SHA-256 `{h}`。"
    ]
    (OUT/"EVIDENCE.md").write_text("\n\n".join(docs)+"\n",encoding="utf8")
    print(n,h)


if __name__=="__main__":
    report()
