"""Recheck REBUILD137 from saved measurements and forward outputs only."""
from pathlib import Path
from types import SimpleNamespace as NS
import sys

import numpy as np
import torch

sys.path.insert(0,str(Path(__file__).resolve().parent))
from report_rebuild132 import matrix,severe,digest
from report_rebuild133 import table
from training import placement_terminal as mod
from training.placement_terminal import (ROOT,TEST,TRAIN,PRIOR,MODELS,ARMS,OLD,PREVIOUS,read,
                                         outcome,validate_pair,check,match,sha,software,choices,
                                         alternatives,reward,packed)

OUT = Path("research/REBUILD137")


def scene(seed):
    obj = read(ROOT/f"{seed}.json")
    rows = obj["rows"]
    caps = np.array(obj["caps"])
    assert obj["seed"]==seed and len(rows)==5
    b = matrix(rows[0])
    check(b,b,caps)
    expected = [b,*alternatives(b,caps,seed)]
    data = []
    for j,r in enumerate(rows):
        step = r["steps"][0]
        assert r["seed"]==seed and r["base"]==packed(b) and step["exogenous"]==obj["stamp"]
        assert len(r["steps"])==1 and step["packed"]==packed(expected[j])
        if j:
            validate_pair(b,matrix(r),caps)
        match([rows[0]],[r])
        z = outcome(r["steps"],1)
        assert (r["f"],r["n"],r["area"],r["pending"],r["status"])==(
            z.failure,z.arrivals,z.area,z.pending,z.status)
        rep = step["report"]
        data.append([r["f"],int(severe(r)),rep["completed"],rep["delay"]*1000,
                     r["n"],r["area"]*1000,r["pending"],reward(r)])
    return [[data[0],v] for v in data[1:]]


def samples(seeds):
    values = np.array([scene(s) for s in seeds],float)
    stop,bad,done,delay,n,area,pending,ret = np.moveaxis(values,-1,0)
    full = ~stop.any(-1)
    assert (n[...,0][full]==n[...,1][full]).all()
    ms = area/n
    low = full & (ms<1000).all(-1)
    gap = ms[...,0]-ms[...,1]
    refs,u = map(np.array,zip(*(choices(s) for s in seeds)))
    return NS(**{k:v for k,v in locals().items() if k!="values"})


def stored(model,arm,epoch,t,train=False):
    path = ROOT/f"{model}-{arm}"
    rows = read(path/f"eval-{epoch}.json")
    assert [r["seed"] for r in rows]==TEST+(TRAIN[:96] if epoch==4 else [])
    rows = rows[len(TEST):] if train else rows[:len(TEST)]
    assert [r["seed"] for r in rows]==t.seeds
    get = lambda key: np.array([r[key] for r in rows])
    z,p = [get(s).transpose(0,2,1) for s in ("z","p")]
    assert np.isfinite(z).all() and p.shape==(len(t.seeds),4,2)
    np.testing.assert_allclose(1/(1+np.exp(-z)),p,rtol=1e-12,atol=1e-14)
    assert (get("ref")==t.refs).all() and (get("u")==t.u).all()
    selected = get("selected")
    assert (selected==(t.u<np.where(t.refs,p[...,1],p[...,0]))).all()
    if not epoch:
        assert not z.any() and (p==.5).all()
    return NS(p=p,z=z,expected=p.mean(-1),draw=selected)


def mix(x,p):
    return x[...,0]*(1-p)+x[...,1]*p


def ratio(x,y):
    return float(x/y) if y else float("nan")


def pool(t,p,mask):
    def avg(a,b):
        return ratio(mix(a,p)[mask].sum(),mix(b,p)[mask].sum())
    return avg(t.delay,t.done),avg(t.area,t.n)


def perf(t,p):
    return (mix(t.stop,p).sum(),mix(t.bad,p).sum(),*pool(t,p,t.full),
            pool(t,p,t.low)[1],mix(t.pending,p)[t.full].mean())


def by_scene(t,p,q,mask):
    delta = np.where(mask,t.n[...,0]*t.gap*(p-q),0).sum(1)
    n = np.where(mask,t.n[...,0],0).sum(1)
    keep = n>0
    g = delta[keep]/n[keep]
    loo = (delta.sum()-delta)/(n.sum()-n)
    return NS(wins="/".join(map(str,[(g>1e-9).sum(),(g< -1e-9).sum(),(np.abs(g)<=1e-9).sum()])),
              lo=loo.min(),hi=loo.max(),gain=delta.sum()/n.sum())


def rank(t,a,mask):
    valid = mask & (t.gap!=0)
    g = t.gap[valid]
    p = a.p[valid]
    s = a.z[valid]
    sign = np.where(np.abs(s)>1e-9,np.sign(s),0.)
    correct = (sign*g[:,None])>0
    hit = correct.mean(1)
    balanced = (hit[g<0].mean()+hit[g>0].mean())/2
    fast = np.where(g[:,None]>0,p,1-p)
    return [len(g),int((g<0).sum()),*correct.sum(0),int((sign==0).sum()),
            int((sign.prod(1)>0).sum()),hit.mean()*100,balanced*100,
            fast.mean()*100,fast[g<0].mean()*100,fast[g>0].mean()*100]


def leave_rank(t,a,mask):
    use = mask & (t.gap!=0)
    g = t.gap[...,None]
    correct = ((a.z*g>0)&(abs(a.z)>1e-9)).mean(-1)
    pp = np.where(t.gap>0,a.expected,1-a.expected)
    def loo(x,f):
        num = (x*f).sum(1)
        den = f.sum(1)
        return (num.sum()-num)/(den.sum()-den)*100
    bal = (loo(correct,use&(t.gap<0))+loo(correct,use&(t.gap>0)))/2
    prob = loo(pp,use)
    return [bal.min(),bal.max(),prob.min(),prob.max()]


def check_run():
    m = read(ROOT/"manifest.json")
    assert m["done"] and m["software"]==software() and m["prior"]==PRIOR
    assert m["calls"]==2410 and m["forwards"]==64994 and m["updates"]<=2304
    assert m["entry"]==sha(Path(mod.__file__)) and m["seconds"]<3600
    assert digest(OLD,[*OLD.rglob("*.pt"),*OLD.rglob("*.json")])==PRIOR
    if "measurements" in m:
        assert digest(ROOT,ROOT.glob("1*.json"))==m["measurements"]
    refs = {g["seed"]:g["rows"] for k in MODELS for g in read(OLD/str(k)/"eval-probe.json")}
    for seed in PREVIOUS[:2]:
        scene(seed)
        for r,v in zip(read(ROOT/f"{seed}.json")["rows"],refs[seed]):
            assert all(v[k]==x for k,x in r.items())
    updates = 0
    for k in MODELS:
        for arm in ARMS:
            path = ROOT/f"{k}-{arm}"
            hist = np.array(read(path/"learning.json"))
            assert hist.shape==(384,4) and np.isfinite(hist).all()
            updates += (hist[:,2]>0).sum()
            for e in range(1,5):
                obj = torch.load(path/f"policy-{e}.pt",map_location="cpu",weights_only=True)
                assert (obj["model"],obj["arm"],obj["epoch"],obj["source"])==(k,arm,e,m["sha"])
                assert all(torch.isfinite(v).all() for v in obj["state"].values())
    assert updates==m["updates"]
    return m

def precision(x):
    return f"{x:.5f}"


def comparison(t,p,q):
    full = by_scene(t,p,q,t.full)
    low = by_scene(t,p,q,t.low)
    f,g = perf(t,p),perf(t,q)
    assert abs((g[3]-f[3])-full.gain)<1e-6
    assert abs((g[4]-f[4])-low.gain)<1e-6
    keep = t.full
    def loo(x):
        num = (mix(t.delay,x)*keep).sum(1)
        den = (mix(t.done,x)*keep).sum(1)
        return (num.sum()-num)/(den.sum()-den)
    c = loo(q)-loo(p)
    return [precision(f[0]-g[0]),precision(f[1]-g[1]),precision(g[2]-f[2]),precision(full.gain),
            full.wins,precision(c.min()),precision(c.max()),precision(full.lo),precision(full.hi),
            precision(low.gain),low.wins,precision(low.lo),precision(low.hi)]


def describe(t,label):
    ret = np.abs(t.ret[...,1]-t.ret[...,0])
    lines = []
    for title,part in (("全",t.full),("低",t.low),("其余走满",t.full&~t.low)):
        if not part.any():
            continue
        x = t.gap[part]
        lines.append([label,title,int(part.any(1).sum()),len(x),(x<0).sum(),(x>0).sum(),
                      *np.percentile(np.abs(x),[50,90,100]),
                      precision(100*ratio(ret[part].sum(),ret.sum())),
                      precision(by_scene(t,(t.gap>0).astype(float),.5,part).gain)])
    return lines


def gain_groups(t,a):
    good = t.low & (t.gap!=0)
    ordered = np.flatnonzero(good)
    ordered = ordered[np.argsort(np.abs(t.gap).ravel()[ordered],kind="stable")]
    for j,subset in enumerate(np.array_split(ordered,4),1):
        gap = t.gap.ravel()[subset]
        prob = np.where(gap>0,a.expected.ravel()[subset],1-a.expected.ravel()[subset])
        n = t.n[...,0].ravel()[subset]
        yield [j,len(gap),abs(gap).min(),abs(gap).max(),100*prob.mean(),
               precision(np.average((prob-.5)*abs(gap),weights=n))]


def sensitivity(t,a,mask):
    """Scene-level delete-one standard errors, conditional on fixed trained weights."""
    valid = mask & (t.gap!=0)
    better = np.where(t.gap>0,a.expected,1-a.expected)
    hit = ((np.abs(a.z)>1e-9)&(a.z*t.gap[...,None]>0)).mean(-1)
    def stat(x,y):
        xx,yy = x.sum(1),y.sum(1)
        omit = (xx.sum()-xx)/(yy.sum()-yy)
        se = np.sqrt((len(omit)-1)*np.mean((omit-omit.mean())**2))
        return xx.sum()/yy.sum(),se
    win,sw = stat(valid*better,valid)
    acc,sa = stat(valid*hit,valid)
    n = mask*t.n[...,0]
    gain,sg = stat(n*(a.expected-.5)*t.gap,n)
    cap = np.sum(n*abs(t.gap)*.5)/n.sum()
    bias = np.mean((a.p[...,1]-a.p[...,0])[valid])
    return [100*acc,100*sa,100*win,100*sw,precision(gain),precision(sg),
            precision(100*gain/cap),precision(100*bias)]


def main():
    m = check_run()
    t,train = samples(TEST),samples(TRAIN)
    tr = samples(TRAIN[:96])
    heads = ["# REBUILD137　终图换址实测与逐场景复核",
             f"测量提交 `{m.get('measurement_sha',m['sha'])}`。训练提交 `{m['sha']}`。"
             "[事前协议](PROTOCOL.md)与[复算程序](../../tests/report_rebuild137.py)。"
             "A 为起图，B 为其中一次独立交换。每处的四对共享 A。one、eight 为一维、八维原回报差，"
             "eight_sign 为八维回报差符号。时延均为毫秒，正的节省表示模型更快。"
             "全指两图都走满，低还要求双方分摊低于一秒。所有检验只用末批，另列训练过程。",
             "## 可供学习的时延差",
             "绝对分摊差按对统计，回报占比为绝对回报差之和占全部训练或检验配对之比。"
             "上限为每对事后总选较快方相对等概率可节省的按到达数合并分摊均值，仅刻画机会。",
             table("集合 部分 场景 对 A快 B快 中位 P90 最大 回报占比% 上限",
                   describe(train,"训练")+describe(t,"检验"))]
    ranks,loo,absolute,delta,learning,bands,sens = [],[],[],[],[],[],[]
    models = {}
    zero = (t.u<.5).astype(float)
    for name,p in (("A",0.),("B",1.),("等概率",.5),("等概率抽样",zero)):
        absolute.append(["共用",name,"固定",*map(precision,perf(t,p))])
    for k in MODELS:
        for arm in ARMS:
            for e in range(5):
                a = stored(k,arm,e,t)
                rr = rank(t,a,t.low)
                learning.append([k,arm,96*e,*rr[6:9],
                                 precision(by_scene(t,a.expected,.5,t.low).gain),
                                 precision(by_scene(t,a.expected,.5,t.full).gain),
                                 precision(mix(t.bad,a.expected).sum())])
                if e==4:
                    models[k,arm] = a
            ref = stored(k,arm,4,tr,True)
            for name,x,b,mask in (("训练前96低",tr,ref,tr.low),("检验全",t,a,t.full),("检验低",t,a,t.low)):
                ranks.append([k,arm,name,*rank(x,b,mask)])
                if x is t:
                    loo.append([k,arm,name,*leave_rank(t,b,mask)])
                    sens.append([k,arm,name,*sensitivity(t,b,mask)])
            for mode,p,q in (("期望",a.expected,.5),("抽样",a.draw,zero)):
                absolute.append([k,arm,mode,*map(precision,perf(t,p))])
                delta.append([k,arm,mode,"等概率",*comparison(t,p,q)])
                delta.append([k,arm,mode,"A",*comparison(t,p,0.)])
            for row in gain_groups(t,a):
                bands.append([k,arm,*row])
    heads.extend(["## 排序与选择概率",
                  "排除实测为平局的配对。A入、B入为分别用 A、B 作网络参考时的严格判对数。"
                  "分差不超过 1e−9 计平，平分列按两种输入合计，同序要求两种输入给出相同非平排序。"
                  "总体判对率按两种输入平均。均衡判对率先分 A 快和 B 快算判对率，再等权平均。"
                  "后三列为两种输入各半时选中更快者的条件概率。训练只复查事前指定的前 96 处。",
                  table("组 策略 范围 对 A快 A入 B入 平分 同序 判对% 均衡% 选快% A快时% B快时%",ranks),
                  "每次删掉一个完整场景，复算均衡判对率和平均选快概率。范围并非置信区间。",
                  table("组 策略 范围 均衡最低% 均衡最高% 选快最低% 选快最高%",loo),
                  "## 补充诊断　场景间不确定性与可节省的比例",
                  "固定训练权重，按 96 个完整场景逐个删除。标准误为删除后估计值的总体标准差乘以 95 的平方根。"
                  "前两项标准误单位为百分点，第三项为毫秒。仅描述场景变化，不涵盖训练随机性或多重比较。"
                  "节省比例为期望分摊节省除以每对必选较快方的节省上限。参考效应为从输入 A 换成输入 B 时"
                  "选 B 概率平均变化的百分点，限定实测非平局。",
                  table("组 策略 范围 判对% 标准误 选快% 标准误 分摊省 标准误 节省比例% 参考效应",sens),
                  "## 按请求合并的独立检验结果",
                  "期望先将两种输入方向各半，再对实测分子、分母分别按动作概率加权后相除。"
                  "抽样为事前固定的每对一次随机输入和一次随机选择。严重包含停算或分摊至少十秒。"
                  "停算和严重按全部 384 对计次数，期望可以是小数。完成、分摊和平均在途只合并两图走满的对。"
                  "低分摊限低于一秒子集。A 总选起图，按四次引用，未重复运行。",
                  table("组 策略 方式 停算 严重 完成 分摊 低分摊 平均期末在途",absolute),
                  "## 相对等概率及总选起图的差",
                  "前两列增量越低越好，时延节省越高越好。期望与期望比较，抽样用同一随机数与等概率抽样比较。"
                  "按场景合并分摊后计胜负平。上下界为逐次删除一个场景的最小和最大节省。",
                  table("组 策略 方式 对照 停算增 严重增 完成省 分摊省 胜负平 完成下 完成上 分摊下 分摊上 低分摊省 低胜负平 低下 低上",delta),
                  "## 学习过程",
                  "前三列百分数只看低于一秒非平局对子。后面列相对等概率的期望节省和全部对子期望严重次数。",
                  table("组 策略 批次 判对% 均衡% 选快% 低分摊省 全分摊省 严重",learning),
                  "## 补充诊断　按可改善幅度分组",
                  "低于一秒非平局对子按实测绝对差由小到大等分四组，仅用于解释末批。节省按组内到达数合并。",
                  table("组 策略 四分组 对 最小差 最大差 选快% 期望分摊省",bands)])
    detail = []
    for i,s in enumerate(TEST):
        row = [s,int(t.full[i].sum()),int(t.low[i].sum()),int((t.full[i]&(t.gap[i]>0)).sum())]
        for k in MODELS:
            for arm in ARMS:
                v = t.full[i]
                x = models[k,arm].expected[i]
                row.append(precision(np.average((t.gap[i]*(x-.5))[v],weights=t.n[i,v,0])) if v.any() else None)
        detail.append(row)
    heads.extend(["## 逐场景分摊节省",
                  "相对等概率，两种输入方向各半。列按训练编号及策略排列。",
                  table("场景 走满对 低对 B快 "+" ".join(f"{k}-{a}" for k in MODELS for a in ARMS),detail)])
    special = []
    for label,mask in (("低内最大差",t.low),("严重不同",t.bad[...,0]!=t.bad[...,1])):
        indices = np.argwhere(mask)
        if label=="低内最大差":
            indices = [np.unravel_index((abs(t.gap)*mask).argmax(),mask.shape)]
        for i,j in indices:
            rows = read(ROOT/f"{TEST[i]}.json")["rows"]
            diff = matrix(rows[j+1]).astype(int)-matrix(rows[0])
            changes = []
            for r in np.where(diff.any(1))[0]:
                changes.append(f"{r+1}行 {diff[r].argmin()+1}→{diff[r].argmax()+1}")
            special.append([label,TEST[i],j+1,"、".join(changes),*t.ms[i,j],
                            *[100*models[k,a].expected[i,j] for k in MODELS for a in ARMS]])
    heads.extend(["## 补充诊断　哪些具体位置存在分歧",
                  "列双方低于一秒中绝对差最大的一对和严重状态不同的所有对。矩阵行号和节点号从 1 起。"
                  "末六列为两种输入方向各半后选 B 的概率，单位为百分比。次数按物理配对统计。",
                  table("范围 场景 交换 A到B A分摊 B分摊 "+" ".join(f"{k}-{a}" for k in MODELS for a in ARMS),special)])
    linked = []
    for name,obj in (("训练",train),("检验",t)):
        mixed = (obj.gap.min(1)<0)&(obj.gap.max(1)>0)&obj.full.all(1)
        crossed = obj.bad[...,0]!=obj.bad[...,1]
        linked.append([name,len(obj.seeds),int(obj.stop[:,0,0].sum()+obj.stop[...,1].sum()),
                       int(mixed.sum()),int(obj.bad.all((1,2)).sum()),int(crossed.sum()),
                       int(crossed.any(1).sum())])
    details = []
    at = TEST.index(137791076)
    keep = t.full.copy()
    keep[at,:] = False
    for (k,arm),a in models.items():
        versus = by_scene(t,a.expected,models[k,"one"].expected,t.low)
        single = (a.expected[at,1]-.5)*t.gap[at,1]*t.n[at,1,0]/t.n[...,0][t.full].sum()
        details.append([k,arm,int((a.draw!=zero).sum()),precision(versus.gain),versus.wins,
                        precision(versus.lo),precision(versus.hi),precision(single),
                        precision(by_scene(t,a.expected,.5,keep).gain)])
    heads.extend(["## 补充诊断　同一起图的不同去向",
                  "有快有慢要求四次交换中至少一次优于 A 且至少一次劣于 A。跨严重指两图严重状态相反。",
                  table("集合 场景 停算图 有快有慢场景 五图均严重场景 跨严重对 跨严重场景",linked),
                  "抽样改变为与同随机数等概率抽样不同的动作次数。低子集按同一初始化对比一维原回报的期望分摊节省。"
                  "最后两列为事后定位，分别是 137791076 的第 2 对对全体节省的贡献，以及去掉整个场景后余下的节省，"
                  "均对比等概率期望，保留所有原检验结果。",
                  table("组 策略 抽样改变 低对一维省 低胜负平 低下 低上 指定对贡献 删场景后全体省",details)])
    files = [*ROOT.rglob("*.json"),*ROOT.rglob("*.pt")]
    heads.extend(["## 执行核验",
                  f"推进 {m['calls']} 次，网络前向 {m['forwards']} 次，实际更新 {m['updates']} 次。"
                  f"用时 {m['seconds']:.1f} 秒，记录 {m['size']} 字节。两动作导数核查最大误差 {m['error']:.3g}。",
                  f"本地 {len(files)} 个 JSON 和 PT 文件，逐行按相对路径排序，正斜杠路径、空格、"
                  f"文件 SHA-256 与 LF 合并计算 SHA-256 为 `{digest(ROOT,files)}`。旧记录摘要 `{PRIOR}`。"])
    (OUT/"EVIDENCE.md").write_text("\n\n".join(heads)+"\n",encoding="utf8")
    from plot_rebuild137 import plot
    plot(ROOT/"terminal.html",t,models,learning)


if __name__=="__main__":
    main()
