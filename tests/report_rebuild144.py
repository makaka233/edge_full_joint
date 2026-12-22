"""Offline audit and matched inference for REBUILD144. No graph or engine calls."""
from pathlib import Path
from collections import defaultdict
import sys
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from training.placement_direct import (TRAIN,DEV,TEST,ARMS,STEPS,SEEDS,ROOT,DIM,RADIUS,last,
    old,prev,joint,count_draws,ORDER,archive,check,compare,packed,unpack,NEED,pair_space)
from report_rebuild141 import (verify_counts,load_counts,check_row,table,dataset,metrics,change,
                               bootstrap,PERIODS,fixed_path)
from report_rebuild142 import replay as replay_142

OUT = Path("research/REBUILD144")
TAGS = {"equal-init":"等分起点","equal":"等分末轮","equal-142":"142流量",
        "learned-init":"七参数起点","learned":"七参数末轮","learned-140":"140原方案"}
PAIRS = [("equal","equal-init"),("learned","learned-init"),("equal","equal-142"),
         ("learned","learned-140"),("equal-init","equal-142"),("learned-init","learned-140"),
         ("equal","learned-140"),("learned","equal"),("equal-142","learned-140")]


def replay(info,base,t,rep,tag):
    if tag=="learned-140":
        return 2*fixed_path(info,base,t,rep)[0],[0.]*9
    if tag=="equal-142":
        cost,stats = replay_142(info,base,t,rep,"flow")
        return cost,[0,0,stats[2],stats[3],*([0.]*5)]
    assert len(t["steps"])==len(ORDER) and rep==t["rep"]
    pairs,u = joint.draws(info["seed"],rep)
    nodes,w = count_draws(info["seed"],rep)
    x = unpack(base)
    caps = np.array(info["caps"])
    check(x,x,caps)
    lp,cost = 0.,0
    added,removed,relocated = 0,0,0
    available,selected = np.zeros(2),np.zeros(2)
    for (what,k),(pos,law) in zip(ORDER,t["steps"]):
        p = np.asarray(law)
        assert (p>0).all() and abs(p.sum()-1)<1e-12
        if what=="count":
            a = nodes[k]
            valid = np.flatnonzero(((x[:,a]==1)&(x.sum(1)>1))|
                                    ((x[:,a]==0)&(NEED<=caps[a]-x[:,a]@NEED).all(1)))
            assert len(valid)+1==len(p)
            coin = w[k,0]
            if pos:
                row = valid[pos-1]
                added += int(not x[row,a])
                removed += int(x[row,a])
                x[row,a] ^= 1
        else:
            a,b = pairs[k]
            ix,opts,n = pair_space(x,caps,a,b)
            assert len(p)==n
            coin = u[k,0]
            if pos:
                other = opts[(opts!=x[ix,a]).any(1)][pos-1]
                relocated += int((other!=x[ix,a]).sum())
                x[ix,a] = other
                x[ix,b] = 1-other
        assert pos==np.searchsorted(p.cumsum(),coin*p.cumsum()[-1],side="right")
        lp += np.log(p[pos])
        if pos:
            check(x,x,caps)
        if len(p)>1:
            cost += len(p)
            a = int(what=="position")
            available[a] += 1
            selected[a] += int(pos!=0)
        if what=="position" and k%16==15:
            assert packed(x)==t["layers"][k//16]
    assert abs(lp-t["lp"])<1e-9 and int(x.sum())==int(unpack(base).sum())+added-removed
    return cost,[0,0,added,removed,relocated,*available,*selected]


def training(limit):
    logs = defaultdict(list)
    f,updates = 0,0
    for k in range(1,limit+1):
        file = ROOT/f"train/{k:03}.json"
        d = prev.read(file)
        counts = load_counts(file)
        assert [c["seed"] for c in d["inputs"]]==TRAIN[4*(k-1):4*k]
        for i,name in enumerate(ARMS):
            rec = d["runs"][name]
            rows,paths = rec["rows"],rec["paths"]
            tag = name.split("-")[1]
            prev.match(rows,d["runs"][f"12401-{tag}"]["rows"])
            compare(rows,d["runs"][ARMS[0]]["rows"])
            for j in (1,2,3):
                prev.match(rows[::4],rows[j::4])
            assert len(rows)==len(paths)==16
            ret,stats,layouts,risks = [],[],[],[]
            for j,(r,t) in enumerate(zip(rows,paths)):
                c = d["inputs"][j//4]
                cost,ops = replay(c,r["base"],t,j%4,tag)
                f += cost
                z = check_row(c,r,r["base"],t["layers"][-1])
                ret.append(z[-1])
                risks.append(z[:2])
                stats.append(ops)
                layouts.append(t["layers"][-1])
                verify_counts(counts,r,16*i+j)
            x = rec["learning"]
            assert 0<=x["kl"]<=RADIUS and 0<x["scale"]<=1 and x["grad"]>=0
            assert np.isfinite(x["weights"]).all() and len(x["weights"])==DIM
            if k in STEPS:
                with np.load(ROOT/f"models/{name}-{k:03}.npz") as saved:
                    np.testing.assert_array_equal(saved["weights"],x["weights"])
            updates += int(x["grad"]>0)
            r = np.array(ret).reshape(4,4)
            adv = np.abs((r-r.mean(1,keepdims=True))*4/3)
            np.testing.assert_allclose([r.mean(),adv.mean()],[x["reward"],x["adv"]])
            unique = np.mean([len(set(layouts[j:j+4])) for j in range(0,16,4)])
            logs[name].append([r.mean(),adv.mean(),x["grad"],x["kl"],float(x["scale"]<1),
                               unique,*np.mean(stats,0)[2:5],*np.sum(risks,0)])
    return f,updates,logs


def load(file,seeds,reps,store):
    d = prev.read(file)
    counts = load_counts(file)
    assert [c["seed"] for c in d["inputs"]]==seeds and d["reps"]==reps
    ix = {tuple(v):i for i,v in enumerate(d["unique"])}
    used = set()
    f = 0
    for name,rows in d["rows"].items():
        tag = name.split("-",1)[1]
        assert len(rows)==len(seeds)
        compare(d["rows"][ARMS[0]],rows)
        prev.match(d["rows"]["12401-"+tag.split("-")[0]],rows)
        for i,(r,t) in enumerate(zip(rows,d["paths"][name],strict=True)):
            c = d["inputs"][i]
            cost,v = replay(c,r["base"],t,reps[i],tag)
            f += cost
            key = (r["seed"],t["layers"][-1])
            used.add(key)
            verify_counts(counts,r,ix[key])
            obs = check_row(c,r,r["base"],key[1])
            store[name].append((obs,unpack(key[1]),v))
    assert used==set(ix) and len(ix)==len(d["unique"])==len(counts["arrivals"])
    return f,len(ix)

def probes(name,steps):
    with np.load(ROOT/f"dev/{name}.npz") as ref:
        starts,base,phi = ref["starts"],ref["base"],ref["phi"]
    sizes = np.diff(np.r_[starts,len(base)])
    qty = phi[starts+1,-2]>0
    assert np.array_equal(~qty,phi[starts+1,-1]>0)
    assert (sizes>1).all()
    out = {}
    initial = before = None
    for k in steps:
        with np.load(ROOT/f"models/{name}-{k:03}.npz") as a:
            weights,p = a["weights"],a["p"]
        if not k:
            assert not weights.any()
            initial = before = p
        logits = base+phi@weights
        logz = np.logaddexp.reduceat(logits,starts)
        np.testing.assert_allclose(np.exp(logits-np.repeat(logz,sizes)),p,atol=1e-12,rtol=1e-10)
        peak = np.maximum.reduceat(p,starts)
        h = -np.add.reduceat(p*np.log(p),starts)/np.log(sizes)
        tv = lambda x: .5*np.add.reduceat(abs(p-x),starts)
        for idx,tag in ((qty,"数量"),(~qty,"位置")):
            out[k,tag] = [idx.sum(),sizes[idx].mean(),h[idx].mean(),
                          100*peak[idx].mean(),100*(peak[idx]>=.99).mean(),
                          100*p[starts[idx]].mean(),100*tv(initial)[idx].mean(),
                          100*tv(before)[idx].mean()]
        before = p
    return out,len(base)


def verify(limit=96,final=True):
    archive()
    meta = prev.read(ROOT/"manifest.json")
    assert meta["source"]==prev.sha(Path("training/placement_direct.py"))
    assert meta["parent"]==prev.sha(Path(last.__file__)) and meta["engine"]==prev.sha(prev.LIB)
    assert meta["reproduced_failures"] and meta["joint_replay"] and meta["reproduced"]
    if final:
        assert limit==96 and meta["done"] and meta["digest"]==old.digest(ROOT)
    f,updates,logs = training(limit)
    initial = meta["progress"][1]
    assert initial[:3]==["verified",29,0]
    f += initial[3]+2*len(DEV)+8*limit
    calls = 29+64*limit
    steps = [k for k in STEPS if k<=limit]
    pr = {}
    cached = 0
    for a in ARMS:
        pr[a],n = probes(a,steps)
        cached += len(steps)*n
        for k in steps:
            name = f"{a}-{k:03}.npz"
            assert prev.sha(ROOT/f"models/{name}")==meta["files"][name]
    dev = {}
    for k in steps:
        store = defaultdict(list)
        for j in (0,8):
            a,b = load(ROOT/f"dev/{k:03}-{j}.json",[s for s in DEV[j:j+8] for _ in range(2)],
                       [4,5]*8,store)
            f += a
            calls += b
        for a in ARMS:
            dev[a,k] = dataset(store[a])
            if not k:
                assert dev[a,k].ops[:,5].sum()==pr[a][0,"数量"][0]
                assert dev[a,k].ops[:,6].sum()==pr[a][0,"位置"][0]
    label = f"dev-{limit}" if limit in STEPS else f"train-{limit:03}"
    end = next(s for s in meta["progress"] if s[0]==label)
    assert [calls,updates,f+cached]==end[1:4],(calls,updates,f+cached,end)
    test,prior = {},{}
    if final:
        store = defaultdict(list)
        a,b = load(ROOT/"old.json",[142792072,142792114],[2]*2,store)
        prior = {n:dataset(v) for n,v in store.items()}
        calls += b
        f += a+4
        store = defaultdict(list)
        for j in range(0,len(TEST),8):
            a,b = load(ROOT/f"test/{j:03}.json",TEST[j:j+8],[4]*8,store)
            f += a+16
            calls += b
        test = {n:dataset(v) for n,v in store.items()}
        assert calls==meta["calls"]<=9000 and updates==meta["updates"]<=384
        assert f==meta["forwards"] and cached==meta["cached_scores"] and f+cached<=12000000
        assert meta["seconds"]<12600 and meta["size"]<1.5e9
    return meta,logs,pr,dev,test,prior


def resample(n):
    return np.random.default_rng(144).multinomial(n,np.ones(n)/n,size=10000).astype(float)


def performance(t):
    vals = metrics(t)
    return [*vals[:9],*vals[-2:]]


def controls(test):
    absolute,contrast,intervals,detail,common = [],[],[],[],[]
    draws = resample(len(TEST))
    low = np.logical_and.reduce([(v.f==0)&(v.ms<1000) for v in test.values()])
    for tag,label in TAGS.items():
        for m in SEEDS:
            t = test[f"{m}-{tag}"]
            absolute.append([label,m,*performance(t)])
            common.append([label,m,low.sum(),t.area[low].sum()/t.n[low].sum()])
    for a,b in PAIRS:
        pairs = []
        for m in SEEDS:
            x,y = test[f"{m}-{a}"],test[f"{m}-{b}"]
            pairs.append((x,y))
            contrast.append([TAGS[a],TAGS[b],m,*change(x,y)])
        intervals.append([TAGS[a],TAGS[b],*bootstrap(pairs,draws)])
    for i,s in enumerate(TEST):
        for m in SEEDS:
            items = [test[f"{m}-{tag}"] for tag in TAGS]
            detail.append([s,m,*["停算" if t.f[i] else t.ms[i] for t in items]])
    return absolute,contrast,intervals,detail,common

def failure_cases():
    out = []
    for j in range(0,len(TEST),8):
        file = ROOT/f"test/{j:03}.json"
        d = prev.read(file)
        obs = load_counts(file)
        ix = {tuple(v):i for i,v in enumerate(d["unique"])}
        for name,rows in d["rows"].items():
            for i,r in enumerate(rows):
                if not r["f"] and r["area"]<10*r["n"]:
                    continue
                end = r["steps"][0]["packed"]
                h = ix[r["seed"],end]
                stay = obs["residence"][h]
                k = int(np.argmax(stay))
                delay = "停算" if r["f"] else 1000*r["area"]/r["n"]
                line = [r["seed"],name,delay,r["pending"],"CPU "+str(k) if k<32 else "链路 "+str(k-32),
                        100*stay[k]/r["area"]]
                if k<32:
                    node,work = map(np.asarray,d["inputs"][i]["visible"][:2])
                    elapsed = r["steps"][0]["report"]["time"]
                    load = work[:,0]*obs["dispatch"][h,:,k]/(node[k,0]*30*elapsed)
                    a = int(load.argmax())
                    line.extend([load.sum(),a,load[a],unpack(r["base"])[a].sum(),unpack(end)[a].sum()])
                else:
                    line.extend(["—"]*5)
                out.append(line)
    return out


def trajectory():
    rows = []
    for k in STEPS:
        file = ROOT/f"dev/{k:03}-0.json"
        d = prev.read(file)
        obs = load_counts(file)
        i = 14
        r = d["rows"]["12402-learned"][i]
        assert r["seed"]==144791008 and d["reps"][i]==4
        g = r["steps"][0]["packed"]
        j = d["unique"].index([r["seed"],g])
        x = unpack(g)
        node,work = map(np.array,d["inputs"][i]["visible"][:2])
        cpu = work[:,:1]*obs["dispatch"][j]/(node[:,0]*30*7200)
        host, = np.flatnonzero(x[7])
        rows.append([k,host,100*cpu[7,host],100*cpu[:,host].sum(),100*cpu[:,2].sum(),
                     r["pending"],1000*r["area"]/r["n"]])
    return rows


def main():
    meta,logs,pr,dev,test,prior = verify()
    absolute,contrast,intervals,detail,common = controls(test)
    rows,values,changes,periods,tr,earlier = [],[],[],[],[],[]
    draws = resample(len(DEV))
    for name in ARMS:
        for k in STEPS:
            t = dev[name,k]
            rows.append([name,k,*performance(t),np.mean((t.x[::2]!=t.x[1::2]).sum((1,2)))])
            for tag in ("数量","位置"):
                values.append([name,k,tag,*pr[name][k,tag]])
        for start,end in PERIODS:
            changes.append([name,f"{start}→{end}",*change(dev[name,end],dev[name,start])])
        for i in range(0,96,16):
            batch = np.asarray(logs[name][i:i+16])
            avg = batch[:,:-2].mean(0)
            tr.append([name,f"{i+1}–{i+16}",*[f"{v:.5f}" for v in avg],*batch[:,-2:].sum(0).astype(int)])
        for i,seed in enumerate([142792072,142792114]):
            a,b = prior[name+"-init"],prior[name]
            earlier.append([seed,name,"停算" if a.f[i] else a.ms[i],"停算" if b.f[i] else b.ms[i],
                            a.copies[i,13],b.copies[i,13],a.pending[i],b.pending[i]])
    for tag in ("equal","learned"):
        for start,end in PERIODS:
            pairs = [(dev[f"{m}-{tag}",end],dev[f"{m}-{tag}",start]) for m in SEEDS]
            periods.append([tag,f"{start}→{end}",*bootstrap(pairs,draws)])
    head = "停算 严重 低 完成 分摊 中位 在途 总副本 单份行 增 减"
    pair_head = "停算增 严重新增 严重消除 走满 胜负平 完成省 分摊省 普通 普通省 同图 数量差 单元差"
    ci_head = "分摊省 区间 普通省 区间 严重减少 区间"
    lines = [
        "# REBUILD144　直接联合抽样的独立复核",
        "equal 为等分数起图，learned 为 133 七参数起图。起点和末轮均使用直接选择，分别为第 0、96 批。"
        "所有时延为毫秒。严重含停算或分摊至少十秒。低指走满且分摊低于一秒。完成与分摊分别按完成与到达数加权，"
        "两项均值、分摊中位数及在途均值只计走满。单份行为终图只有一份副本的阶段数。"
        "总副本和增减数量按所有图平均，增减统计路径上实际执行次数。",
        "## 独立检验",
        table("方案 编号 "+head,absolute),
        "## 逐项配对",
        "正的时延节省有利于左侧。严重与停算统计全部，胜负平按双方走满的分摊。普通指双方都走满且分摊均低于一秒。"
        "数量差为每图逐行副本数量差绝对值之和的均值，单元差为每图不同矩阵单元数的均值。",
        table("方案 对照 编号 "+pair_head,contrast),
        "按完整场景重抽 10000 次，保留重复抽样和两编号相关性。逐项 95% 区间不含重训方差。严重减少按百分点计算。",
        table("方案 对照 "+ci_head,intervals),
        "## 所有方案及编号共同低于一秒",
        "事后按结果筛选，同一子集只作辅助解释。",
        table("方案 编号 场景 分摊均值",common),
        "## 旧失败场景的单次复核",
        "每个模型每处一次，原编号和随机数安排。候选集合及抽样含义已改变。列出阶段 13 的终图副本数，编号从 0 开始。",
        table("场景 模型 初始分摊 末轮分摊 初始份数 末轮份数 初始在途 末轮在途",earlier),
        "## 开发集",
        "固定 16 个场景各两次。抽样差为同场景两张终图不同矩阵单元数的均值。",
        table("模型 批 "+head+" 抽样差",rows),
        "## 事后追查反复失败的开发轨迹",
        "144791008，抽样 4，12402 七参数起图。零起编号的阶段 7 始终只有一份。"
        "负载指当期送入计算工作量除以对应节点当期容量，节点 2 列固定跟踪第 0 批最大驻留 CPU。",
        table("批 节点 阶段7负载% 对应节点总负载% 节点2总负载% 在途 分摊",trajectory()),
        "## 固定开发输入的探索",
        "固定第 0 批实际遇到至少两个合法选项的步骤。归一化熵为选择熵除以同一步均匀分布的熵。"
        "最大概率取各步最大值再平均。99% 列是最大概率至少 99% 的比例。原图列是当前内部不修改的概率。"
        "起点差和相邻差是相同选项上总变差距离的均值乘以 100。",
        table("模型 批 类别 步数 平均选项数 归一化熵 最大概率% 99% 原图% 起点差 相邻差",values),
        "## 开发集配对",
        "后期相对前期，正节省表示后期更快。不同时段的普通子集可以不同。",
        table("模型 批段 "+pair_head,changes),
        table("组别 批段 "+ci_head,periods),
        "## 每十六批训练",
        "梯度为自然梯度预处理前的范数。KL 为每条路径各条件分布散度之和再平均。缩步为触发减半的批次占比。"
        "不同图为每场景四张终图中不同矩阵数的平均值。迁移包含之后改回的副本。最后两列为本段轨迹数。",
        table("模型 批段 回报 绝对优势 梯度 KL 缩步 不同图 增 减 迁移 停算 严重",tr),
        "## 独立检验全部严重失败",
        "事后选择驻留时间积分最大的资源，列出其占所有请求已耗时间的比例。若为 CPU，取送入工作量最大的阶段。"
        "负载按送入工作量除以当期容量计算，节点、链路和阶段从 0 编号。这里只用于定位，不能单独证明原因。",
        table("场景 模型 分摊 在途 资源 驻留占比% 负载 阶段 阶段负载 起图份数 终图份数",failure_cases()),
        "## 记录",
        f"实测提交 `{meta['sha']}`。推进 {meta['calls']} 次，更新 {meta['updates']} 次，"
        f"前向 {meta['forwards']} 张图，另计 {meta['cached_scores']} 张固定输入的线性重算，主实验 {meta['seconds']:.2f} 秒。"
        f"清单之外 JSON、NPZ、PT 合并 SHA-256 为 `{meta['digest']}`。",
        "## 逐场景分摊时延",
        table("场景 编号 "+" ".join(TAGS.values()),detail)]
    (OUT/"EVIDENCE.md").write_text("\n\n".join(lines)+"\n",encoding="utf8")


if __name__=="__main__":
    main()
