"""Offline audit of REBUILD143, no model calls or simulator runs."""
from pathlib import Path
from collections import defaultdict
import sys

import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from training.placement_acceptance import (ROOT,TRAIN,DEV,TEST,ARMS,SEEDS,STEPS,REJECTED,
    ORDER,old,prev,joint,archive,count_draws,check,paired,compare,fork)
from training.placement_pairs import pair_space,redirect,NEED,unpack,packed
from report_rebuild141 import (dataset,bootstrap,change,metrics,entropy,check_row,load_counts,
    verify_counts,table,fixed_path,PERIODS)

OUT = Path("research/REBUILD143")
LABELS = dict(base="142原策略",whole="整图",branch="反事实",ref="140原方案")
CONTRAST = [("whole","base"),("branch","base"),("branch","whole"),
            ("whole","ref"),("branch","ref"),("base","ref")]


def replay(info,r,t,rep,flip,kind,training=False):
    if kind=="ref":
        return 2*fixed_path(info,r["base"],t,rep)[0],[0]*8
    assert rep==t["rep"] and flip==t["invert"] and len(t["steps"])==112
    pairs,u = joint.draws(r["seed"],rep)
    nodes,w = count_draws(r["seed"],rep)
    x = unpack(r["base"])
    caps = np.asarray(info["caps"])
    check(x,x,caps)
    f,lp = 0,0.
    stats = np.zeros(8)
    shared = flip>=0 and kind in ("branch","other")
    cut = ORDER.index(("count",flip)) if shared else -1
    if cut>=0 and t["steps"][cut][0]==1:
        cut = len(ORDER)
    for h,((what,k),s) in enumerate(zip(ORDER,t["steps"])):
        n,marker = s[:2]
        if what=="position":
            a,b = pairs[k]
            ix,opts,count = pair_space(x,caps,a,b)
            assert not marker and n==count
            if n>1:
                _,_,p,act = s
                assert act==int(u[k,1]<p)
                lp -= np.log(n-1)
                if act:
                    candidates = opts[(opts!=x[ix,a]).any(1)]
                    pick = candidates[int(len(candidates)*u[k,0])]
                    redirect(x,a,b,ix,pick)
        else:
            a = nodes[k]
            room = caps[a]-x[:,a]@NEED
            ids = np.flatnonzero(((x[:,a]==1)&(x.sum(1)>1))|
                                 ((x[:,a]==0)&(NEED<=room).all(1)))
            assert n-1==len(ids)
            if n>1:
                _,_,p,act,law,p0,natural = s
                law = np.asarray(law)
                assert law.shape==ids.shape and (law>0).all() and abs(law.sum()-1)<1e-12
                j = np.searchsorted(np.cumsum(law),w[k,0],side="right")
                stage = ids[j]
                assert marker==(stage+1)*(-1 if x[stage,a] else 1)
                assert natural==int(w[k,1]<p) and act==(natural^int(k==flip))
                assert 0<p0<1
                if kind in ("base","other","count","flow"):
                    assert p0==p
                lp += np.log(law[j])
                if h>cut:
                    f += 2+int(kind!="count")+int(training)+2*int(kind in ("base","other"))
                stats += [marker>0,marker<0,act and marker>0,act and marker<0,
                          p,entropy(p),max(p,1-p)>=.99,1]
                if act:
                    x[stage,a] ^= 1
        if n==1:
            assert s==[1,0]
        else:
            assert 0<p<1
            f += 2*int(h>cut)
            lp += np.log(p) if act else np.log1p(-p)
            if act:
                check(x,x,caps)
        if what=="position" and k%16==15:
            assert packed(x)==t["layers"][k//16]
    assert abs(lp-t["lp"])<1e-8
    return f,stats


def earlier():
    records = prev.read(ROOT/"replay.json")
    counts = load_counts(ROOT/"replay.npz")
    result = []
    assert len(records)==len(REJECTED)
    for i,(v,(no,arm,step)) in enumerate(zip(records,REJECTED)):
        c,a,b = v["info"],v["base"],v["after"]
        assert c["seed"]==142792000+no and v["arm"]==arm and v["step"]==step
        d = prev.read(old.ROOT/f"test/{((no-1)//8)*8:03}.json")
        assert d["rows"][arm][(no-1)%8]==a
        prev.match([a],[b])
        k = ORDER[step][1]
        assert paired(v["original"],v["changed"],k)
        for r,t,inv in ((a,v["original"],-1),(b,v["changed"],k)):
            replay(c,r,t,2,inv,arm.split("-")[1])
            check_row(c,r,r["base"],t["layers"][-1])
        verify_counts(counts,b,i)
        s = v["original"]["steps"][step]
        assert s[1]==14 and s[3]==0
        x,y = [unpack(r["steps"][0]["packed"]) for r in (a,b)]
        result.append([c["seed"],arm,step,count_draws(c["seed"],2)[0][k],100*s[2],
                       1000*a["area"]/a["n"],1000*b["area"]/b["n"],(x!=y).sum(),
                       x[13].sum(),y[13].sum(),a["pending"],b["pending"]])
    return result


def training(limit):
    updates,f = 0,0
    log = defaultdict(list)
    for k in range(1,limit+1):
        file = ROOT/f"train/{k:03}.json"
        d = prev.read(file)
        counts = load_counts(file)
        assert [c["seed"] for c in d["inputs"]]==TRAIN[8*(k-1):8*k]
        for i,name in enumerate(ARMS):
            kind = name.split("-")[1]
            branch = kind=="branch"
            run = d["runs"][name]
            rows,paths = run["rows"],run["paths"]
            assert len(rows)==len(paths)==16
            prev.match(rows[::2],rows[1::2])
            prev.match(d["runs"][ARMS[0]]["rows"],rows)
            ret,ops,dist = [],[],[]
            for j,(r,t) in enumerate(zip(rows,paths)):
                c = d["inputs"][j//2]
                inv = fork(r["seed"]) if branch and j%2 else -1
                cost,v = replay(c,r,t,0 if branch else j%2,inv,kind,True)
                f += cost
                ret.append(check_row(c,r,r["base"],t["layers"][-1])[-1])
                verify_counts(counts,r,16*i+j)
                if not j%2:
                    ops.append(v)
                else:
                    if branch:
                        paired(paths[j-1],t,inv)
                    dist.append((unpack(t["layers"][-1])!=unpack(paths[j-1]["layers"][-1])).sum())
            gap = abs(np.diff(np.reshape(ret,(-1,2)),axis=1)).flatten()
            s = run["learning"]
            np.testing.assert_allclose([np.mean(ret[::2]),gap.mean()],[s["reward"],s["gap"]])
            assert np.isfinite([s["loss"],s["grad"]]).all() and s["updated"]==(s["grad"]>0)
            updates += int(s["updated"])
            if k in STEPS:
                assert s["digest"]==prev.read(ROOT/f"dev/probe-{k:03}.json")[name]["digest"]
            v = np.sum(ops,0)
            log[name].append([s["reward"],gap.mean(),np.median(gap),np.mean(gap==0),
                             np.mean(np.asarray(dist)==0),np.mean(dist),s["grad"],v[5]/v[7],v[6]/v[7]])
    return f,updates,log


def load(file,seeds,reps,store,steps=None):
    d = prev.read(file)
    counts = load_counts(file)
    assert d["reps"]==reps and [c["seed"] for c in d["inputs"]]==seeds
    index = {tuple(v):i for i,v in enumerate(d["unique"])}
    f,used = 0,set()
    for name,rows in d["rows"].items():
        m,kind = name.split("-")
        assert len(rows)==len(seeds)
        ref = d["rows"][ARMS[0]]
        compare(ref,rows)
        if kind!="ref":
            prev.match(ref,rows)
        for i,(r,t) in enumerate(zip(rows,d["paths"][name],strict=True)):
            c = d["inputs"][i]
            inv = fork(r["seed"]) if kind=="other" else -1
            cost,v = replay(c,r,t,reps[i],inv,kind)
            f += cost
            key = (r["seed"],t["layers"][-1])
            used.add(key)
            verify_counts(counts,r,index[key])
            obs = check_row(c,r,r["base"],key[1])
            store[name].append((obs,unpack(key[1]),v))
            if kind=="other":
                a = d["paths"][m+"-base"][i]
                valid = paired(a,t,inv)
                org = d["rows"][m+"-base"][i]
                probs = [d["diagnostic"][m+"-"+tag][i] for tag in ("whole","branch")]
                assert all((p is None)==(not valid) for p in probs)
                if not valid:
                    continue
                s = a["steps"][ORDER.index(("count",inv))]
                yes,no = (org,r) if s[3] else (r,org)
                assert all(0<p<1 for p in probs)
                steps[int(m)].append(dict(seed=r["seed"],k=inv,marker=s[1],act=s[3],
                    p=[s[2],*probs],yes=yes,no=no,delta=joint.reward(yes)-joint.reward(no)))
    assert used==set(index) and len(index)==len(d["unique"])==len(counts["arrivals"])
    return f,len(index)

def probe(name,steps):
    with np.load(ROOT/f"dev/{name}.npz") as z:
        origin = 1/(1+np.exp(-z["b"]))
        features = z["z"]
    result = {}
    prev_p = origin
    for k in steps:
        rec = prev.read(ROOT/f"dev/probe-{k:03}.json")[name]
        assert rec["file"]==prev.sha(ROOT/f"models/{name}-{k:03}.pt")
        p = np.asarray(rec["p"])
        if not k:
            np.testing.assert_allclose(p,origin,atol=1e-13,rtol=0)
        assert len(p)==len(origin) and ((p>0)&(p<1)).all()
        result[k] = [len(p),entropy(p).mean(),100*(abs(p-.5)>=.49).mean(),
                     100*(abs(p-.5)>=.499).mean(),100*abs(p-origin).mean(),
                     100*abs(p-prev_p).mean(),100*((p-.5)*(prev_p-.5)<0).mean(),
                     100*p[features[:,1]>0].mean(),100*p[features[:,1]<0].mean(),
                     100*p[features[:,0]<.5].mean(),100*(p>.5).mean()]
        prev_p = p
    return result


def verify(limit=96,final=True):
    archive()
    meta = prev.read(ROOT/"manifest.json")
    assert meta["verified"] and meta["source"]==prev.sha(Path("training/placement_acceptance.py"))
    assert meta["parent"]==prev.sha(Path(old.__file__)) and meta["engine"]==prev.sha(prev.LIB)
    if final:
        assert limit==96 and meta["done"] and meta["digest"]==old.digest(ROOT)
    assert prev.read(ROOT/"replay.json")==prev.read(ROOT.parent/"replay.json")
    old_records = earlier()
    f,updates,logs = training(limit)
    initial = next(s for s in meta["progress"] if s[0]=="verified")
    assert initial[1]==134 and initial[2]==0
    f += initial[3]+8*limit+len(DEV)
    calls = initial[1]+64*limit
    steps = [k for k in STEPS if k<=limit]
    probes = {a:probe(a,steps) for a in ARMS}
    dev = {}
    for k in steps:
        store = defaultdict(list)
        for j in (0,8):
            file = ROOT/f"dev/{k:03}-{j}.json"
            if not k:
                assert prev.read(file)==prev.read(ROOT.parent/"dev"/file.name)
            a,b = load(file,[s for s in DEV[j:j+8] for _ in range(2)],[2,3]*8,store)
            f += a
            calls += b
        for arm in ARMS:
            dev[arm,k] = dataset(store[arm])
            f += probes[arm][k][0]
            if not k:
                assert dev[arm,k].ops[:,-1].sum()==probes[arm][k][0]
    stage = f"dev-{limit}" if limit in STEPS else f"train-{limit:03}"
    end = next(x for x in meta["progress"] if x[0]==stage)
    assert end[1:4]==[calls,updates,f],(end,calls,updates,f)
    tests,diag = {},defaultdict(list)
    if final:
        store = defaultdict(list)
        for j in range(0,len(TEST),8):
            a,b = load(ROOT/f"test/{j:03}.json",TEST[j:j+8],[2]*8,store,diag)
            f += a+16
            calls += b
        tests = {a:dataset(v) for a,v in store.items()}
        assert calls==meta["calls"]<=9000 and updates==meta["updates"]<=384
        assert f==meta["forwards"]<=3500000,(f,meta["forwards"])
        assert meta["size"]<1e9 and meta["seconds"]<8700
    return meta,old_records,logs,probes,dev,tests,diag


def resample(n):
    return np.random.default_rng(143).multinomial(n,np.ones(n)/n,size=10000).astype(float)


def controls(test):
    absolute,contrast,intervals,detail = [],[],[],[]
    draws = resample(len(TEST))
    for kind,label in LABELS.items():
        for m in SEEDS:
            t = test[f"{m}-{kind}"]
            absolute.append([label,m,*metrics(t)])
    for a,b in CONTRAST:
        pairs = []
        for m in SEEDS:
            x,y = test[f"{m}-{a}"],test[f"{m}-{b}"]
            pairs.append((x,y))
            contrast.append([LABELS[a],LABELS[b],m,*change(x,y)])
        intervals.append([LABELS[a],LABELS[b],*bootstrap(pairs,draws)])
    for i,s in enumerate(TEST):
        for m in SEEDS:
            items = [test[f"{m}-{tag}"] for tag in LABELS]
            detail.append([s,m,*["停算" if t.f[i] else t.ms[i] for t in items]])
    return absolute,contrast,intervals,detail

def diagnostics(diag):
    summaries,details,changes = [],[],[]
    # Compare probabilities on the exact same states, with the original continuation.
    draws = resample(len(TEST))
    stats = np.zeros((len(TEST),3,4))
    for m in SEEDS:
        cases = diag[m]
        prob = np.array([c["p"] for c in cases])
        gap = np.array([c["delta"] for c in cases])
        delay = lambda r: 1000*r["area"]/r["n"] if not r["f"] else "停算"
        for i,c in enumerate(cases):
            a,b = c["yes"],c["no"]
            details.append([c["seed"],m,c["k"],c["marker"],c["act"],
                            *list(100*prob[i]),delay(a),delay(b),f"{gap[i]:.7f}"])
            v = stats[c["seed"]-TEST[0]]
            valid = gap[i]!=0 and not (a["f"] or b["f"])
            v[:,0] += (prob[i] if gap[i]>0 else 1-prob[i])*valid
            v[:,1] += int(valid)
            v[:,2] += prob[i]*gap[i]
            v[:,3] += 1
        for direction in (0,1,-1):
            use = np.array([direction*c["marker"]>0 if direction else True for c in cases])
            stopped = np.array([bool(c["yes"]["f"] or c["no"]["f"]) for c in cases])
            valid = use&~stopped&(gap!=0)
            for col,tag in enumerate(("base","whole","branch")):
                p = prob[:,col]
                fast = np.where(gap>0,p,1-p)
                gain = (p-prob[:,0])*gap
                summaries.append([m,["全部","增","减"][direction],LABELS[tag],int(use.sum()),
                    int((use&stopped).sum()),int((use&~stopped&(gap==0)).sum()),
                    int((valid&(gap>0)).sum()),int((valid&(gap<0)).sum()),
                    100*fast[valid].mean(),100*(fast[valid]>.5).mean(),f"{gain[use].mean():.7f}"])
    for a,b in ((1,0),(2,0),(2,1)):
        line = [list(LABELS.values())[a],list(LABELS.values())[b]]
        for j,scale in ((0,100),(2,1)):
            diff = stats[:,a,j]-stats[:,b,j]
            weight = stats[:,a,j+1]
            samples = (draws@diff)/(draws@weight)*scale
            lo,hi = np.quantile(samples,[.025,.975])
            line.extend([f"{scale*diff.sum()/weight.sum():.7f}",f"[{lo:+.7f}, {hi:+.7f}]"])
        changes.append(line)
    return summaries,details,changes


def signal():
    """Check how often the two measured paths disagree on severe outcome."""
    items = defaultdict(list)
    for k in range(1,97):
        d = prev.read(ROOT/f"train/{k:03}.json")
        for name,run in d["runs"].items():
            for x,y in zip(run["rows"][::2],run["rows"][1::2]):
                bad = [bool(r["f"] or r["area"]>=10*r["n"]) for r in (x,y)]
                items[name].append((abs(joint.reward(x)-joint.reward(y)),bad[0]!=bad[1],
                                    all(bad),int(x["f"])+int(y["f"])))
    rows = []
    for name in ARMS:
        gap,split,both,stop = np.array(items[name]).T
        rows.append([name,len(gap),int(stop.sum()),int(split.sum()),int(both.sum()),
                     f"{np.median(gap):.6f}",100*gap[split>0].sum()/gap.sum(),
                     100*np.sort(gap)[-39:].sum()/gap.sum()])
    return rows


def main():
    meta,history,logs,probes,dev,tests,diag = verify()
    absolute,contrast,intervals,detail = controls(tests)
    single,diagnosis,confidence = diagnostics(diag)
    rows,values,changes,periods,tr = [],[],[],[],[]
    draws = resample(len(DEV))
    for name in ARMS:
        for k in STEPS:
            t = dev[name,k]
            rows.append([name,k,*metrics(t),np.mean((t.x[::2]!=t.x[1::2]).sum((1,2)))])
            values.append([name,k,*probes[name][k]])
        for start,end in PERIODS:
            changes.append([name,f"{start}→{end}",*change(dev[name,end],dev[name,start])])
        for i in range(0,96,16):
            avg = np.mean(logs[name][i:i+16],axis=0)
            tr.append([name,f"{i+1}–{i+16}",*[f"{v:.6f}" for v in avg]])
    for tag in ("whole","branch"):
        for start,end in PERIODS:
            pairs = [(dev[f"{m}-{tag}",end],dev[f"{m}-{tag}",start]) for m in SEEDS]
            periods.append([tag,f"{start}→{end}",*bootstrap(pairs,draws)])
    head = "停算 严重 低 完成 分摊 中位 在途 总副本 单份行 提议增 提议减 采纳增 采纳减"
    pair_head = "停算增 严重新增 严重消除 走满 胜负平 完成省 分摊省 普通 普通省 同图 数量差 单元差"
    ci_head = "分摊省 区间 普通省 区间 严重减少 区间"
    lines = [
        "# REBUILD143　增减采纳与终图时延复核",
        "whole 为整图组，branch 为反事实组。142 原策略采用对应流量提议和原始采纳分数。140 使用七参数起图。"
        "时延以毫秒计。严重含停算或分摊至少十秒，低指走满且分摊低于一秒。完成、分摊分别按完成与到达数加权。"
        "两种均值、分摊中位数和期末在途均值仅统计走满。副本数、单份阶段数、增减提议和采纳数按全部终图平均。",
        "## 旧案例",
        "每次强制采纳一个原被拒绝的阶段 13 增配。总步骤和节点、阶段从 0 开始编号。"
        "列出原采纳概率、两侧分摊、终图相异单元数、该阶段终图副本数及在途。只有两个场景，不能当作七个独立样本。",
        table("场景 模型 总步骤 节点 原概率% 原图 改后 单元差 原份数 新份数 原在途 新在途",history),
        "## 独立检验",
        table("方案 编号 "+head,absolute),
        "## 配对比较",
        "时延节省为右减左。严重统计全部场景，胜负平按双方走满的分摊。普通指双方走满且分摊均低于一秒。"
        "数量差为逐行副本数差绝对值之和。单元差为终图不同单元数。两者按图平均。",
        table("方案 对照 编号 "+pair_head,contrast),
        "按场景重抽 10000 次，保留两个编号与重复抽样，给出逐项 95% 区间，不含重训方差。严重减少为百分点。",
        table("方案 对照 "+ci_head,intervals),
        "## 独立单步比较",
        "每编号 128 个新场景，每处预抽一个数量步骤，原策略访问该步时无合法选项则不计入有效数。"
        "采纳与拒绝各生成一次后续路径，共用后续随机数，后续按 142 原策略生成。停算指任一侧停算。"
        "排除停算及平局，选快为分给较快侧的平均概率，偏快为该侧概率超过一半的比例。"
        "回报增益是采纳概率变化乘以采纳与拒绝的回报差，按有选项的场景取平均，含平局和停算。"
        "每一步只有一次后续抽样，结果有噪声。此处只替换当前一步的概率，完整新策略另见独立检验。",
        table("编号 方向 模型 有效 停算 平局 采纳快 拒绝快 选快% 偏快% 回报增益",single),
        table("方案 对照 选快增加百分点 区间 回报增益 区间",confidence),
        "## 开发集曲线",
        "固定 16 个开发场景，每处独立抽两次。抽样差为同状态两条自然路径终图的单元差。",
        table("模型 批 "+head+" 抽样差",rows),
        "## 第 0 批固定输入上的采纳概率",
        "选择熵为给定提议的二元熵，比特。高确定性比例按采纳和拒绝概率中较大值统计。"
        "起点差、相邻差为平均绝对概率变化，单位百分点。翻转按相邻检查点是否跨过 50% 计算。",
        "补充统计增、减、为单副本阶段增配的平均采纳概率，末列为采纳概率高于一半的步骤占比。",
        table("模型 批 步数 熵 99% 99.9% 起点差 相邻差 翻转% 增% 减% 单份增% 偏采纳%",values),
        "## 开发集配对",
        "后期相对前期，正节省表示后期更快。",
        table("模型 批段 "+pair_head,changes),
        table("组别 批段 "+ci_head,periods),
        "## 每十六批训练",
        "回报与条件熵取各对第一条自然轨迹。回报差为绝对值。中位差先按批取中位数再平均。零差、同图和高确定性为比例。"
        "整图两条独立抽样，反事实只翻转一个选择，两组单元差不代表相同的探索指标。梯度为裁剪前范数。",
        table("模型 批段 回报 回报差 中位差 零差 同图 单元差 梯度 熵 高确定性",tr),
        "## 训练反馈分布补充检查",
        "每个场景一对。停算列计轨迹，单严重和双严重列计只有一条或两条严重的场景数。"
        "最后两列为只有一侧严重的配对与回报绝对差最大的 39 对各自占全部绝对差的比例。"
        "这是反馈集中程度，不是参数梯度贡献。整图组改变整条抽样路径，反事实组只翻转一步后重算。",
        table("模型 配对 停算 单严重 双严重 绝对差中位 单严重占比% 前39占比%",signal()),
        "## 运行记录",
        f"修订提交 `{meta['sha']}`。计入首次停止后共 {meta['calls']} 次推进，{meta['updates']} 次更新，"
        f"前向按上限记账 {meta['forwards']} 张图。计入中间诊断和等待 {meta['seconds']:.2f} 秒。"
        f"修订目录内清单以外 JSON、NPZ、PT 摘要为 `{meta['digest']}`。",
        "## 各场景分摊时延",
        table("场景 编号 "+" ".join(LABELS.values()),detail),
        "## 单步逐项记录",
        "数量步从 0 开始，动作正号为增配，负号为删减，绝对值为阶段编号加一。原选 1 为采纳。概率以百分比计。"
        "末列为采纳回报减拒绝回报，时延按毫秒显示到小数点后两位，排序使用完整精度。",
        table("场景 编号 数量步 动作 原选 原概率 整图概率 反事实概率 采纳时延 拒绝时延 回报差",diagnosis)]
    (OUT/"EVIDENCE.md").write_text("\n\n".join(lines)+"\n",encoding="utf8")


if __name__=="__main__":
    main()
