"""REBUILD140 paired audit. Read-only inputs, no model calls or simulation."""
from pathlib import Path
from types import SimpleNamespace as NS
import sys

import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from training.placement_joint import (ROOT,TRAIN,TEST,SEEDS,ARCHIVE,check_archive,prev,unpack,
    packed,draws,check,pair_space,redirect,reward,proposal)
from report_rebuild133 import table

OUT = Path("research/REBUILD140")
LABELS = dict(base="起图",random="随机",first="流量一轮",flow="流量五轮",trained="续训五轮")
LABELS["return"] = "仅回报"
PAIRS = [("flow","base"),("flow","random"),("flow","return"),("flow","first"),
         ("first","base"),("trained","base"),("trained","flow"),("return","base"),
         ("random","base")]
TYPES = list(LABELS)


def key(model,arm):
    if arm in ("base","random"):
        return arm
    return f"{model}-"+("flow-first" if arm=="first" else arm)


def path(info,base,tr,expected,random=False):
    seed = info["seed"]
    assert tr["rep"]==expected and len(tr["layers"])==5 and len(tr["steps"])==80
    plans,u = draws(seed,expected)
    x = unpack(base)
    b = x.copy()
    cap = np.asarray(info["caps"])
    check(x,b,cap)
    logp = 0.
    valid,swaps,multi,count = 0,0,0,0
    for t,((i,j),step) in enumerate(zip(plans,tr["steps"])):
        ids,options,n = pair_space(x,cap,i,j)
        assert n==step[0]
        if n>1:
            valid += 1
            _,p,a = step
            assert 0<p<1 and a==int(u[t,1]<p) and (not random or p==.5)
            logp += np.log(p if a else 1-p)-np.log(n-1)
            count += n
            if a:
                swaps += 1
                # Independently remove the original assignment before indexing.
                choices = options[np.any(options!=x[ids,i],axis=1)]
                assert len(choices)==n-1
                pick = choices[int(u[t,0]*len(choices))]
                multi += int(np.count_nonzero(pick!=x[ids,i])>1)
                redirect(x,i,j,ids,pick)
                check(x,b,cap)
        else:
            assert len(step)==1
        if t%16==15:
            assert packed(x)==tr["layers"][t//16]
    np.testing.assert_allclose(tr["lp"],logp,atol=1e-9,rtol=0)
    changed = x!=b
    first = unpack(tr["layers"][0])!=b
    return [valid,swaps,multi,count,changed.any(1).sum(),changed.sum()//2,
            first.sum(),(first&changed).sum()]


def check_row(info,r,base,end):
    step, = r["steps"]
    assert info["seed"]==r["seed"] and r["base"]==base and step["packed"]==end
    assert step["exogenous"]==info["stamp"]
    z = prev.outcome(r["steps"],1)
    assert (z.failure,z.arrivals,z.area,z.pending)==(r["f"],r["n"],r["area"],r["pending"])
    q = step["report"]
    assert q["completed"]+z.pending==z.arrivals
    if not r["f"]:
        assert q["time"]==7200
    return [int(r["f"]),int(r["f"] or r["area"]>=10*r["n"]),q["completed"],
            1000*q["delay"],r["n"],1000*r["area"],r["pending"],reward(r)]


def training(limit=32):
    rows = []
    counter = 0
    last = {}
    for k in range(1,limit+1):
        data = prev.read(ROOT/f"train-{k:02}.json")
        assert [i["seed"] for i in data["inputs"]]==TRAIN[8*(k-1):8*k]
        with np.load(ROOT/f"train-{k:02}.npz") as saved:
            ref = data["runs"][str(SEEDS[0])]["rows"]
            for s in SEEDS:
                a = data["runs"][str(s)]
                v,traces = a["rows"],a["paths"]
                prev.match(ref,v)
                prev.match(v[::2],v[1::2])
                assert len(traces)==len(v)==16
                stats = []
                measured = saved[f"{s}-dispatch"]
                hops = saved[f"{s}-hops"]
                assert measured.shape==(16,22,32) and hops.shape==(16,22,104)
                assert measured.min()>=0 and hops.min()>=0
                for j,(tr,r) in enumerate(zip(traces,v)):
                    info = data["inputs"][j//2]
                    counter += path(info,r["base"],tr,j%2)[0]
                    end = tr["layers"][-1]
                    stats.append(check_row(info,r,r["base"],end))
                    assert not measured[j][unpack(end)==0].any()
                z = np.array(stats)
                log = a["learning"]
                mean = z[:,7].mean()
                delta = np.abs(z[::2,7]-z[1::2,7]).mean()
                np.testing.assert_allclose([mean,delta],[log["reward"],log["adv"]],rtol=1e-10)
                last[str(s)] = log["digest"]
                rows.append([s,k,z[:,0].sum(),z[:,1].sum(),mean,delta,log["flow"],*log["norms"]])
    return np.array(rows),counter,last


def audit():
    check_archive()
    meta = prev.read(ROOT/"manifest.json")
    assert meta["done"] and meta["reproduced"] and meta["prior"]==ARCHIVE
    assert meta["engine"]==prev.sha(prev.LIB) and meta["seconds"]<6000
    assert meta["entry"]==prev.sha(Path("training/placement_joint.py"))
    files = [p for p in ROOT.rglob("*") if p.suffix in (".json",".npz",".pt") and p.name!="manifest.json"]
    assert prev.digest(ROOT,files)==meta["digest"]
    hist,train_steps,last = training()
    for m in SEEDS:
        assert meta["weights"][str(m)]==[last[str(m)],prev.sha(ROOT/f"{m}-trained.pt")]
    calls = 15+1536
    forwards = 243+len(TRAIN)+len(TEST)+4*train_steps+1536-int(hist[:,2].sum())
    values,locations,phys = [],[],[]
    for seed in TEST:
        d = prev.read(ROOT/f"test/{seed}.json")
        info,rows,paths = d["info"],d["rows"],d["paths"]
        base = rows["base"]["base"]
        assert info["seed"]==seed and len(rows)==14 and len(paths)==10
        stats,place,parts = {},{},{}
        with np.load(ROOT/f"test/{seed}.npz") as f:
            arr = {k:f[k] for k in f.files}
        actions = arr["actions"].tolist()
        assert set(actions)=={r["steps"][0]["packed"] for r in rows.values()}
        calls += len(actions)
        for name,tr in paths.items():
            loc = path(info,base,tr,2,name=="random")
            place[name] = loc
            if name!="random":
                forwards += 2*loc[0]
        for name,r in rows.items():
            prev.match([rows["base"]],[r])
            if name=="base":
                end = base
            elif name.endswith("-first"):
                end = paths[name[:-6]]["layers"][0]
            else:
                end = paths[name]["layers"][-1]
            stats[name] = check_row(info,r,base,end)
            j = actions.index(end)
            assert not arr["dispatch"][j][unpack(end)==0].any()
            assert arr["arrivals"][j].sum()==r["n"]
            busy = arr["busy"][j]
            extra = arr["residence"][j]-busy
            assert (extra>=-1e-6).all() and (busy+1e-6>=arr["shared"][j]).all()
            part = np.array([busy[:32].sum(),extra[:32].sum(),busy[32:].sum(),
                             extra[32:].sum(),arr["radio"][j]])*1000
            np.testing.assert_allclose(part.sum(),r["area"]*1000,rtol=1e-8,atol=.1)
            parts[name] = part
        values.append(stats)
        locations.append(place)
        phys.append(parts)
    assert calls==meta["calls"]<=4400 and forwards==meta["forwards"]<=1_000_000
    assert meta["updates"]==int((hist[:,2]<16).sum())<=96
    arms = {}
    for arm in TYPES:
        def stack(items):
            return np.array([[e[key(m,arm)] for m in SEEDS] for e in items],float)
        f,bad,done,delay,n,area,pending,ret = np.moveaxis(stack(values),-1,0)
        arms[arm] = NS(f=f,bad=bad,done=done,delay=delay,n=n,area=area,pending=pending,ret=ret,
                       ms=area/n,phys=stack(phys),loc=stack(locations) if arm not in ("base","first") else None)
    return arms,hist,meta

def pool(x,mask):
    n = x.n[mask].sum()
    return x.delay[mask].sum()/x.done[mask].sum(),x.area[mask].sum()/n


def comparison(x,y,mask,draws):
    # A draw selects whole scenes, retaining all initializations and numerator/denominator pairs.
    assert np.array_equal(x.n[mask],y.n[mask])
    gain = ((y.area-x.area)*mask).sum(1)
    w = (x.n*mask).sum(1)
    keep = w>0
    point = gain.sum()/w.sum()
    complete = pool(y,mask)[0]-pool(x,mask)[0]
    leave = (gain.sum()-gain)/(w.sum()-w)
    denom = draws@w
    dist = (draws@gain)[denom>0]/denom[denom>0]
    def resample(a):
        return (draws@((a.delay*mask).sum(1)))/(draws@((a.done*mask).sum(1)))
    c = resample(y)-resample(x)
    def interval(v):
        return "["+", ".join(f"{a:+.3f}" for a in np.quantile(v,[.025,.975]))+"]"
    wins = "/".join(str(int(v.sum())) for v in
                    (gain>1e-6,gain< -1e-6,keep&(abs(gain)<=1e-6)))
    return [int(mask.sum()),int(keep.sum()),wins,complete,interval(c),point,interval(dist),
            float(leave.min()),float(leave.max())]


def breakdown(x,y,mask):
    den = x.n[mask].sum()
    low = (x.ms<1000)&(y.ms<1000)
    both = (x.bad+y.bad)==2
    cross = x.bad!=y.bad
    bins = (low,~(low|both|cross),both,cross)
    values = [(y.area-x.area)[mask&g].sum()/den for g in bins]
    parts = (y.phys-x.phys)[mask].sum(0)/den
    np.testing.assert_allclose(sum(values),parts.sum(),atol=1e-4)
    return [*(int((mask&g).sum()) for g in bins),*values,*parts]


def summarize(arms):
    draws = np.random.default_rng(140).multinomial(len(TEST),np.ones(len(TEST))/len(TEST),
                                                  size=10000).astype(float)
    absolute,loc,relative,intervals,parts,steps,cases = [],[],[],[],[],[],[]
    for arm,x in arms.items():
        for i,name in enumerate(SEEDS):
            if arm in ("base","random") and i:
                continue
            use = x.f[:,i]==0
            sel = np.zeros_like(x.f,dtype=bool)
            sel[:,i] = use
            q = x.ms[sel]
            label = [LABELS[arm],name if arm not in ("base","random") else "共用"]
            absolute.append([*label,int(x.f[:,i].sum()),int(x.bad[:,i].sum()),int((q<1000).sum()),
                             *pool(x,sel),*np.quantile(q,[.5,.9,.99]),x.pending[sel].mean(),
                             int(x.pending[sel].max())])
            if x.loc is not None:
                v = x.loc[:,i].mean(0)
                loc.append([*label,*v[:3],v[3]/v[0],v[4],v[5],v[6]/2,100*v[7]/v[6]])
    for a,b in PAIRS:
        x,y = arms[a],arms[b]
        full = (x.f+y.f)==0
        low = full&(x.ms<1000)&(y.ms<1000)
        label = [LABELS[a],LABELS[b]]
        for i,name in enumerate(SEEDS):
            if a=="random" and i:
                continue
            use = np.zeros_like(full)
            use[:,i] = True
            change = (x.bad-y.bad)[use]
            complete,g = np.subtract(pool(y,full&use),pool(x,full&use))
            w = (y.area-x.area)[full&use]
            relative.append([*label,name if a!="random" else "共用",int((x.f-y.f)[use].sum()),
                int((change>0).sum()),int((change<0).sum()),int(w.size),
                f"{(w>0).sum()}/{(w<0).sum()}/{(w==0).sum()}",complete,g,int((low&use).sum()),
                pool(y,low&use)[1]-pool(x,low&use)[1]])
        for desc,mask in (("走满",full),("普通",low)):
            intervals.append([*label,desc,*comparison(x,y,mask,draws)])
        parts.append([*label,*breakdown(x,y,full)])
    b,u,v = [arms[key] for key in ("base","first","flow")]
    both = b.f+u.f+v.f==0
    for desc,mask in (("走满",both),("普通",both&(b.ms<1000)&(u.ms<1000)&(v.ms<1000))):
        for i,name in enumerate(SEEDS):
            use = np.zeros_like(mask)
            use[:,i] = mask[:,i]
            start,early,end = [pool(w,use)[1] for w in (b,u,v)]
            steps.append([desc,name,int(use.sum()),start,early,end,start-early,early-end,start-end,
                          int((use&(u.ms<b.ms)&(v.ms>=b.ms)).sum()),
                          int((use&(u.ms>=b.ms)&(v.ms<b.ms)).sum())])
    for i,s in enumerate(TEST):
        for j,m in enumerate(SEEDS):
            def val(x):
                return "停算" if x.f[i,j] else f"{x.ms[i,j]:.3f}"
            cases.append([s,m,*[val(arms[a]) for a in ("base","random","return","first","flow","trained")]])
    return absolute,loc,relative,intervals,parts,steps,cases


def drift():
    result = []
    for model in SEEDS:
        outcomes,changes,divergence,shared = [],[],[],[]
        for seed in TEST:
            paths = prev.read(ROOT/f"test/{seed}.json")["paths"]
            l,r = (paths[key(model,k)] for k in ("flow","trained"))
            end = [unpack(t["layers"][-1]) for t in (l,r)]
            same = np.array_equal(*end)
            outcomes.append(same)
            if not same:
                changes.append(np.count_nonzero(end[0]!=end[1])//2)
            for j,(a,b) in enumerate(zip(l["steps"],r["steps"])):
                assert a[0]==b[0]
                if a[0]>1:
                    shared.append(abs(a[1]-b[1]))
                    if a[2]!=b[2]:
                        divergence.append(j//16)
                        break
            else:
                assert same
        result.append([model,int(sum(outcomes)),len(changes),*np.bincount(divergence,minlength=5),
                       len(shared),f"{100*np.mean(shared):.4f}",np.mean(changes) if changes else None])
    return result


def ordinary(arms):
    a,b = arms["flow"],arms["base"]
    u = arms["first"]
    low = (a.f+b.f==0)&(a.ms<1000)&(b.ms<1000)
    rows = []
    for name,mask in [("配对普通",low),("三组共同普通",np.broadcast_to(low.all(1)[:,None],low.shape))]:
        assert not u.f[mask].any()
        start,first,end = [pool(x,mask)[1] for x in (b,u,a)]
        rows.append([name,mask.any(1).sum(),mask.sum(),start,first,end,100*(start-end)/start,
                     *breakdown(a,b,mask)[-5:]])
    return rows


def severe_paths():
    rows,decisions = [],[]
    for s in TEST:
        d = prev.read(ROOT/f"test/{s}.json")
        for m in SEEDS:
            name = key(m,"flow")
            r = d["rows"][name]
            if r["area"]<10*r["n"] or r["f"]:
                continue
            with np.load(ROOT/f"test/{s}.npz") as f:
                idx = list(f["actions"]).index(r["steps"][0]["packed"])
                k = int(f["residence"][idx].argmax())
                # This specific post-hoc finding is verified on the entire observed set.
                assert k<32
                node,work = map(np.asarray,d["info"]["visible"][:2])
                load = work[:,0]*f["dispatch"][idx,:,k]/(node[k,0]*30*7200)
                h = int(load.argmax())
                assert unpack(r["base"])[h].sum()==1
                rows.append([s,m,1000*r["area"]/r["n"],k+1,h+1,node[k,0]*30,
                             f"{load.sum():.5f}",
                             f"{load[h]:.5f}",1000*f["residence"][idx,k]/r["n"]])
            x = unpack(r["base"])
            pairs,uniform = draws(s,2)
            for t,step in enumerate(d["paths"][name]["steps"]):
                count,y = proposal(x,np.array(d["info"]["caps"]),pairs[t],uniform[t,0])
                if count>1:
                    _,p,take = step
                    if (x[h]!=y[h]).any():
                        decisions.append([s,m,t+1,h+1,x[h].argmax()+1,y[h].argmax()+1,
                                          (x!=y).any(1).sum(),f"{100*p:.6f}",take])
                    if take:
                        x = y
            assert packed(x)==r["steps"][0]["packed"]
    return rows,decisions


def main():
    arms,hist,meta = audit()
    absolute,loc,rel,intervals,parts,steps,cases = summarize(arms)
    failures,decisions = severe_paths()
    learning = []
    for m in SEEDS:
        for i in range(0,32,8):
            k = hist[(hist[:,0]==m)&(hist[:,1]>i)&(hist[:,1]<=i+8)]
            assert len(k)==8
            learning.append([m,f"{i+1}–{i+8}",*k[:,2:4].sum(0).astype(int),
                             *[f"{v:.6f}" for v in k[:,4:].mean(0)]])
    lines = [
        "# REBUILD140 整图生成与独立场景证据",
        "192 个新场景，各方法在每个场景按预定随机数生成一次。起图及随机对照由三组共享。"
        "流量与仅回报均为 139 冻结权重，续训为流量组以整图反馈继续更新后的末轮。时延单位为毫秒。",
        "## 独立结果",
        "严重含风险停算或走满分摊至少十秒。低指走满且分摊低于一秒。"
        "完成以走满的完成数为权重，分摊以走满的到达数为权重。分位数和期末在途按走满部署计。"
        "若两行停算不同，应用下面的共同走满配对比较。",
        table("方案 编号 停算 严重 低 完成 分摊 P50 P90 P99 平均在途 最大在途",absolute),
        "## 各初始化配对",
        "左与右比较。风险增与严重新增、消除覆盖所有场景。时延节省为右减左，正值有利于左。"
        "胜负平按双方走满对的分摊时延计。普通要求双方均走满且均低于一秒。",
        table("方案 对照 编号 风险增 严重新增 严重消除 走满对 胜负平 完成省 分摊省 普通对 普通分摊省",rel),
        "## 按完整场景重抽",
        "各初始化的分子分母合并，同一场景的所有路径一起重抽 10000 次。单项 95% 区间不包含重训不确定性。"
        "共用对照在合并时按每个初始化配一次。有效对数含初始化维度，独立场景另计。"
        "场景胜负平按场景内配对的累计请求时延差判定。末两列为每次删除一个场景时分摊节省的最小与最大值。",
        table("方案 对照 范围 对 场景 胜负平 完成省 区间 分摊省 区间 最小 最大",intervals),
        "## 逐轮核算",
        "在三方共同走满且到达数相同的样本上计算。普通还要求三者均低于一秒。"
        "失去指首轮严格快于起图而五轮未能保持这个优势，转优指首轮未胜而五轮胜。",
        table("范围 编号 场景 起图 首轮 五轮 首轮省 后四轮省 合计省 失去 转优",steps),
        "## 五轮实际改动",
        "每条路径共 80 个节点对。可选为具备替代分配的对数，采纳为实际选择替代的次数，多行指同时移动多个阶段。"
        "候选均数只含有替代机会的节点对。末图变动行数和移动副本数均相对起图。"
        "首轮改变保留率为首轮发生变化且末轮仍与起图不同的矩阵单元数除以首轮变化单元数。中间允许改回。",
        table("方案 编号 可选 采纳 多行 候选均数 变动行 移动副本 首轮移动 保留率%",loc),
        "## 补充诊断　继续训练实际改变了多少选择",
        "固定检验场景和随机数。统计两条路径的终图是否相同，以及第一次做出不同选择所在的轮次。"
        "在第一次不同选择之前及该步，两侧候选相同，仅对有选择的这些步骤统计提议被采纳概率的平均绝对差，单位为百分点。"
        "分叉后可能再次得到相同终图。末列只对不同终图统计其相差的副本数。",
        table("编号 同图 异图 轮1 轮2 轮3 轮4 轮5 可比步 概率差 相差副本",drift()),
        "## 整体分摊节省的两种分解",
        "均为双方走满对。先列普通、其他非严重、双方严重和仅一方严重的对数与节省贡献。后列物理驻留构成。"
        "额外指驻留请求秒减忙碌秒。两种分解各自相加均等于同一项总节省，不可重复相加。",
        table("方案 对照 普通 其他 双严重 单严重 普通省 其他省 双严重省 单严重省 CPU忙 CPU额外 链路忙 链路额外 无线",parts),
        "## 补充诊断　普通配对的实际节省",
        "普通按起图、冻结流量五轮都低于一秒定义。第二行要求三组初始化同时符合条件。首轮随同报告，不参与筛选。"
        "物理分解取起图减第五轮，按相同分母合并。",
        table("范围 场景 对 起图 第一轮 第五轮 降幅% CPU忙 CPU额外 链路忙 链路额外 无线",ordinary(arms)),
        "## 补充诊断　冻结流量五轮全部严重样本",
        "按实测驻留积分取最大资源，本样本均为 CPU。列出在该节点派发计算工作量最大的阶段。"
        "算力单位为每秒十亿周期，负载按 7200 秒送入工作量除以该期容量，驻留为该 CPU 驻留积分除以总到达数，以毫秒计。",
        table("场景 初始化 分摊 CPU 阶段 算力 总负载 该阶段负载 驻留",failures),
        "重建全部涉及该阶段位置改变的提议。步从 1 开始。概率属于整项联合替代，涉及行数可能大于一。"
        "未选图没有实测时延，不能据此计算单步反事实。",
        table("场景 初始化 步 阶段 从 到 涉及行 接受概率% 采纳",decisions),
        "## 训练分段",
        "每八批共 128 条轨迹。其余列是批均值，差为同场景两条回报差的绝对值，"
        "误差是辅助监督加权均方误差，最后四列为各组参数裁剪前梯度范数。各段场景不同。",
        table("编号 批 停算 严重 回报 差 误差 接入 注意力 共享 评分",learning),
        "## 文件复核",
        f"代码 `{meta['sha']}`。实际推进 {meta['calls']}，更新 {meta['updates']}，前向 {meta['forwards']}，"
        f"主实验用时 {meta['seconds']:.2f} 秒。除清单外所有 JSON、NPZ 和 PT 按正斜杠相对路径排序，"
        f"每行拼接相对路径、空格、文件 SHA-256、LF 后的 SHA-256 为 `{meta['digest']}`。",
        "## 逐场景分摊时延",
        table("场景 初始化 起图 随机 仅回报 流量一轮 流量五轮 续训五轮",cases)]
    (OUT/"EVIDENCE.md").write_text("\n\n".join(lines)+"\n",encoding="utf8")


if __name__=="__main__":
    main()
