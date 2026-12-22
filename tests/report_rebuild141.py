"""Offline replay, fixed-state learning curves and independent evaluation."""
from collections import defaultdict
from pathlib import Path
from types import SimpleNamespace as NS
import sys

import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from training.placement_quantity import (ROOT, DEV, TRAIN, TEST, SEEDS, ARMS, STEPS, ORDER, archive,
    packed,unpack,prev,joint,check,count_draws,NEED)
from training.placement_pairs import pair_space,redirect
from training.agent_d_run import compare
from report_rebuild140 import path as fixed_path,check_row,table

OUT = Path("research/REBUILD141")
LABELS = {"base":"等分起图","prior":"七参数起图","zero":"随机联合",
          "transfer":"继承初始","fixed":"继承初始仅换址","cold":"随机起步末轮",
          "warm":"继承末轮","cold-fixed":"随机起步末轮仅换址","warm-fixed":"继承末轮仅换址"}
CONTRAST = [("cold","zero"),("warm","transfer"),("cold","cold-fixed"),("warm","warm-fixed"),
            ("transfer","fixed"),("cold","base"),("warm","base"),("cold","warm"),
            ("cold","ref"),("warm","ref"),("transfer","ref"),("ref","prior")]
LABELS["ref"] = "140原方案"
PERIODS = [(0,16),(16,48),(48,96),(72,96),(0,96)]


def entropy(p):
    return -(p*np.log2(p)+(1-p)*np.log2(1-p))


def audit_path(info,base,tr,rep):
    seed = info["seed"]
    if len(tr["steps"])==80:
        v = fixed_path(info,base,tr,rep)
        return v[0],[0]*6
    assert rep==tr["rep"] and len(tr["steps"])==112
    plans,u = joint.draws(seed,rep)
    nodes,w = count_draws(seed,rep)
    x = unpack(base)
    caps = np.asarray(info["caps"])
    check(x,x,caps)
    start = int(x.sum())
    initial_single = x.sum(1)==1
    feasible,proposed,accepted = np.zeros((3,22),dtype=bool)
    lp = 0.
    add,drop,offered_plus,offered_minus,total,moved = 0,0,0,0,0,0
    for (kind,k),entry in zip(ORDER,tr["steps"],strict=True):
        n,marker = entry[:2]
        if kind=="count":
            i = nodes[k]
            room = caps[i]-x[:,i]@NEED
            rows = np.flatnonzero(((x.sum(1)>1)&(x[:,i]==1))|
                                  ((x[:,i]==0)&np.all(NEED<=room,axis=1)))
            feasible[rows[x[rows,i]==0]] = True
            assert n==1+len(rows)
            if n>1:
                row = rows[int(w[k,0]*(n-1))]
                assert marker==(row+1)*(1 if x[row,i]==0 else -1)
                offered_plus += int(marker>0)
                offered_minus += int(marker<0)
                if marker>0:
                    proposed[row] = True
            coin = w[k,1]
        else:
            i,j = plans[k]
            ids,opts,expected = pair_space(x,caps,i,j)
            assert expected==n and not marker
            coin = u[k,1]
        if n>1:
            total += 1
            _,_,p,a = entry
            assert 0<p<1 and a==int(coin<p)
            lp += np.log(p if a else 1-p)-np.log(n-1)
            if a:
                if marker:
                    x[row,i] ^= 1
                    add += int(marker>0)
                    drop += int(marker<0)
                    if marker>0:
                        accepted[row] = True
                else:
                    options = opts[np.any(opts!=x[ids,i],1)]
                    assert len(options)==n-1
                    new = options[int(u[k,0]*(n-1))]
                    moved += int((new!=x[ids,i]).sum())
                    redirect(x,i,j,ids,new)
                check(x,x,caps)
        else:
            assert entry==[1,0]
        if kind=="position" and k%16==15:
            assert packed(x)==tr["layers"][k//16]
    assert start+add-drop==x.sum()
    np.testing.assert_allclose(lp,tr["lp"],rtol=0,atol=1e-9)
    final_single = x.sum(1)==1
    assert np.all(accepted<=proposed) and np.all(proposed<=feasible)
    assert not (initial_single&~final_single&~accepted).any()
    funnel = [initial_single.sum(),(initial_single&feasible).sum(),(initial_single&proposed).sum(),
              (initial_single&accepted).sum(),(initial_single&~final_single).sum(),
              (~initial_single&final_single).sum()]
    return total,[offered_plus,offered_minus,add,drop,moved,start,*funnel]


def verify_counts(c,r,j):
    x = unpack(r["steps"][0]["packed"])
    assert c["arrivals"][j].sum()==r["n"]
    assert not c["dispatch"][j][x==0].any() and c["hops"][j].min()>=0
    assert np.all(c["shared"][j]<=c["busy"][j]+1e-6)
    assert np.all(c["busy"][j]<=c["residence"][j]+1e-6)
    np.testing.assert_allclose(c["residence"][j].sum()+c["radio"][j],r["area"],rtol=1e-8,atol=1e-4)


def load_counts(file):
    with np.load(file.with_suffix(".npz")) as f:
        return {k:f[k] for k in f.files}


def check_training(limit=96):
    forwards = 0
    updates = 0
    logs = defaultdict(list)
    for k in range(1,limit+1):
        file = ROOT/f"train/{k:03}.json"
        data = prev.read(file)
        counts = load_counts(file)
        assert [c["seed"] for c in data["inputs"]]==TRAIN[8*(k-1):8*k]
        for i,arm in enumerate(ARMS):
            run = data["runs"][arm]
            rows = run["rows"]
            prev.match(rows[::2],rows[1::2])
            prev.match(data["runs"][ARMS[0]]["rows"],rows)
            assert len(rows)==16
            returns,stats,dist,ps = [],[],[],[]
            for j,(r,tr) in enumerate(zip(rows,run["paths"],strict=True)):
                info = data["inputs"][j//2]
                n,v = audit_path(info,r["base"],tr,j%2)
                stats.append(v)
                returns.append(check_row(info,r,r["base"],tr["layers"][-1])[-1])
                verify_counts(counts,r,16*i+j)
                forwards += 4*n+int(not r["f"])
                if j%2:
                    prev_end = run["paths"][j-1]["layers"][-1]
                    dist.append((unpack(prev_end)!=unpack(tr["layers"][-1])).sum())
                ps.extend([item[2] for item in tr["steps"] if item[0]>1])
            stat = run["learning"]
            assert np.isfinite(stat["norms"]).all()
            delta = abs(np.diff(np.reshape(returns,(-1,2)),axis=1)).mean()
            np.testing.assert_allclose([np.mean(returns),delta],[stat["reward"],stat["adv"]])
            updates += int(run["updated"])
            logs[arm].append([stat["reward"],delta,stat["flow"],*stat["norms"],
                              np.mean(dist),entropy(np.array(ps)).mean(),*np.mean(stats,0)[:6]])
            if k in STEPS:
                assert stat["digest"]==prev.read(ROOT/f"dev/probe-{k:03}.json")[arm]["digest"]
    return forwards,updates,logs


def load_eval(file,seeds,reps,store):
    data = prev.read(file)
    counts = load_counts(file)
    assert data["reps"]==reps and [c["seed"] for c in data["inputs"]]==seeds
    index = {tuple(k):j for j,k in enumerate(data["unique"])}
    used,reference = set(),{}
    forwards = 0
    for arm,rows in data["rows"].items():
        for j,r in enumerate(rows):
            info = data["inputs"][j]
            tr = data["paths"][arm][j] if arm in data["paths"] else None
            if tr:
                length,v = audit_path(info,r["base"],tr,reps[j])
                forwards += 2*length
                end = tr["layers"][-1]
            else:
                assert arm in ("base","prior")
                v = [0]*6
                end = r["base"]
            ref = reference.setdefault(r["seed"],r)
            compare([ref],[r])
            base_arm = "prior" if arm.endswith("prior") else "base"
            if base_arm in data["rows"]:
                assert data["rows"][base_arm][j]["base"]==r["base"]
            else:
                prev.match([ref],[r])
            x = unpack(end)
            check(x,x,np.array(info["caps"]))
            key = (r["seed"],end)
            used.add(key)
            verify_counts(counts,r,index[key])
            store[arm].append((check_row(info,r,r["base"],end),x,v))
    assert used==set(index) and len(index)==len(data["unique"])==len(counts["arrivals"])
    return forwards,len(index)


def dataset(entries):
    stats,x,action = zip(*entries)
    f,bad,done,delay,n,area,pending,ret = np.array(stats).T
    mat = np.stack(x)
    copies = mat.sum(-1).astype(int)
    return NS(f=f,bad=bad,done=done,delay=delay,n=n,area=area,pending=pending,ret=ret,
              ms=area/n,x=mat,copies=copies,ops=np.array(action))


def probes():
    refs = prev.read(ROOT/"dev/probes.json")
    path = refs["paths"]
    dev = [info for j in (0,8) for info in prev.read(ROOT/f"dev/000-{j}.json")["inputs"][::2]]
    roots = [r["base"] for j in (0,8) for r in prev.read(ROOT/f"dev/000-{j}.json")["rows"][ARMS[0]][::2]]
    for c,b,t in zip(dev,roots,path,strict=True):
        audit_path(c,b,t,2)
    types,idx = [],[]
    for j,(kind,_) in enumerate(ORDER):
        ids = [i for i,t in enumerate(path) if t["steps"][j][0]>1]
        if ids:
            idx.append(ids)
            types.extend([kind]*len(ids))
    assert idx==refs["indices"]
    pr = {}
    for k in STEPS:
        records = prev.read(ROOT/f"dev/probe-{k:03}.json")
        for arm,d in records.items():
            assert d["file"]==prev.sha(ROOT/f"models/{arm}-{k:03}.pt")
            v = np.array(d["p"])
            assert len(v)==len(types) and ((v>0)&(v<1)).all()
            if k==0 and "cold" in arm:
                assert (v==.5).all()
            pr[arm,k] = v
    return pr,np.array(types)

def pooled(t,mask):
    return t.delay[mask].sum()/t.done[mask].sum(),t.area[mask].sum()/t.n[mask].sum()


def metrics(t):
    full = t.f==0
    num = t.copies.sum(1)
    return [int(t.f.sum()),int(t.bad.sum()),int((full&(t.ms<1000)).sum()),*pooled(t,full),
            np.median(t.ms[full]),t.pending[full].mean(),num.mean(),(t.copies==1).sum(1).mean(),
            *t.ops.mean(0)[:4]]


def change(x,y):
    full = x.f+y.f==0
    assert np.array_equal(x.n[full],y.n[full])
    ordinary = full&(x.ms<1000)&(y.ms<1000)
    v = y.ms[full]-x.ms[full]
    benefit = np.subtract(pooled(y,full),pooled(x,full))
    d = np.abs(x.copies-y.copies)
    return [int((x.f-y.f).sum()),int(((x.bad==1)&(y.bad==0)).sum()),
            int(((x.bad==0)&(y.bad==1)).sum()),int(full.sum()),
            f"{(v>0).sum()}/{(v<0).sum()}/{(v==0).sum()}",*benefit,int(ordinary.sum()),
            pooled(y,ordinary)[1]-pooled(x,ordinary)[1],int((x.x==y.x).all((1,2)).sum()),
            d.sum(1).mean(),(x.x!=y.x).sum((1,2)).mean()]


def bootstrap(pairs,draws):
    # Accumulate scene totals before resampling. Paired contrasts, no pseudo-replication.
    cols = []
    for x,y in pairs:
        full = x.f+y.f==0
        equal = full&(x.ms<1000)&(y.ms<1000)
        a = np.stack([full*(y.area-x.area),full*x.n,equal*(y.area-x.area),equal*x.n,
                      y.bad-x.bad,np.ones_like(x.f)],1)
        cols.append(a.reshape(draws.shape[1],-1,6).sum(1))
    by_scene = sum(cols)
    total = by_scene.sum(0)
    reps = draws@by_scene
    result = []
    for i,scale in ((0,1),(2,1),(4,100)):
        good = reps[:,i+1]>0
        lo,hi = np.quantile(reps[good,i]/reps[good,i+1]*scale,[.025,.975])
        result.extend([total[i]/total[i+1]*scale,f"[{lo:+.3f}, {hi:+.3f}]"])
    return result


def curves(dev,pr,types):
    rows,values,changes,intervals = [],[],[],[]
    draws = np.random.default_rng(141).multinomial(len(DEV),np.ones(len(DEV))/len(DEV),size=10000).astype(float)
    for arm in ARMS:
        for i,k in enumerate(STEPS):
            t = dev[arm,k]
            ref = STEPS[max(0,i-1)]
            rows.append([arm,k,*metrics(t),np.mean((t.x[::2]!=t.x[1::2]).sum((1,2)))])
            for kind in ("count","position"):
                p = pr[arm,k][types==kind]
                before = pr[arm,ref][types==kind]
                values.append([arm,k,kind,len(p),f"{entropy(p).mean():.4f}",
                  100*(abs(p-.5)>=.49).mean(),100*(abs(p-.5)>=.499).mean(),
                  100*abs(p-before).mean(),100*abs(p-pr[arm,0][types==kind]).mean(),
                  100*((p-.5)*(before-.5)<0).mean()])
        for start,end in PERIODS:
            changes.append([arm,f"{start}→{end}",*change(dev[arm,end],dev[arm,start])])
    for tag in ("cold","warm"):
        for start,end in PERIODS:
            pairs = [(dev[f"{m}-{tag}",end],dev[f"{m}-{tag}",start]) for m in SEEDS]
            intervals.append([tag,f"{start}→{end}",*bootstrap(pairs,draws)])
    return rows,values,changes,intervals


def controls(test):
    def get(m,a):
        return test[a] if a in ("prior","base","zero") else test[f"{m}-{'prior' if a=='ref' else a}"]
    absolute,contrast,intervals,detail = [],[],[],[]
    draws = np.random.default_rng(141).multinomial(len(TEST),np.ones(len(TEST))/len(TEST),size=10000).astype(float)
    for a in LABELS:
        for m in SEEDS:
            if a in ("prior","base","zero") and m!=SEEDS[0]:
                continue
            absolute.append([LABELS[a],"共用" if a in ("prior","base","zero") else m,*metrics(get(m,a))])
    for a,b in CONTRAST:
        pairs = []
        for m in SEEDS:
            x,y = get(m,a),get(m,b)
            pairs.append((x,y))
            contrast.append([LABELS[a],LABELS[b],m,*change(x,y)])
        intervals.append([LABELS[a],LABELS[b],*bootstrap(pairs,draws)])
    for i,s in enumerate(TEST):
        for m in SEEDS:
            items = [get(m,a) for a in LABELS]
            detail.append([s,m,*["停算" if t.f[i] else t.ms[i] for t in items]])
    return absolute,contrast,intervals,detail


def verify_all():
    archive()
    meta = prev.read(ROOT/"manifest.json")
    assert meta["done"] and meta["joint_replay"] and meta["reproduced"]
    assert meta["source"]==prev.sha(Path("training/placement_quantity.py"))
    assert meta["parent"]==prev.sha(Path(joint.__file__)) and meta["engine"]==prev.sha(prev.LIB)
    files = [p for p in ROOT.rglob("*") if p.suffix in (".json",".pt",".npz") and p.name!="manifest.json"]
    assert prev.digest(ROOT,files)==meta["digest"]
    f,updates,logs = check_training()
    train_forwards = f
    # Verify 139: 3 base draws + 2 networks x 40 graphs. Verify 140: 8 base
    # draws and two complete stored trajectories per scene with active steps only.
    f += 3+2*40+8
    for s in joint.TEST[:8]:
        d = prev.read(joint.ROOT/f"test/{s}.json")
        f += sum(2*sum(st[0]>1 for st in d["paths"][f"{m}-flow"]["steps"]) for m in SEEDS)
    assert f-train_forwards==meta["progress"][1][3]
    pr,types = probes()
    f += len(TRAIN)+len(DEV)+2*len(TEST)+2*len(types)*(len(pr)+1)
    calls = 15+len(TRAIN)*2*len(ARMS)
    dev = {}
    for k in STEPS:
        group = defaultdict(list)
        for j in (0,8):
            a,b = load_eval(ROOT/f"dev/{k:03}-{j}.json",[s for s in DEV[j:j+8] for _ in range(2)],
                            [2,3]*8,group)
            f += a
            calls += b
        for arm in ARMS:
            dev[arm,k] = dataset(group[arm])
    group = defaultdict(list)
    for i in range(0,len(TEST),8):
        a,b = load_eval(ROOT/f"test/{i:03}.json",TEST[i:i+8],[2]*8,group)
        f += a
        calls += b
    test = {k:dataset(v) for k,v in group.items()}
    assert calls==meta["calls"]<=9600 and updates==meta["updates"]<=384
    assert f==meta["forwards"]<=3800000,(f,meta["forwards"])
    assert meta["seconds"]<9000 and meta["size"]<1.5e9
    return meta,logs,pr,types,dev,test


def main():
    meta,logs,pr,types,dev,test = verify_all()
    rows,values,changes,periods = curves(dev,pr,types)
    absolute,contrast,intervals,detail = controls(test)
    exposure = []
    for key in ["zero","12401-transfer","12402-transfer",*ARMS]:
        t = test[key]
        a,b,c,d,e,g = t.ops[:,6:].sum(0)
        assert a-e+g==(t.copies==1).sum()
        exposure.append([key,a,b,c,d,e,g,100*c/a,100*d/c if c else None])
    tr = []
    for arm in ARMS:
        for k in range(0,96,16):
            avg = np.mean(logs[arm][k:k+16],axis=0)
            tr.append([arm,f"{k+1}–{k+16}",*[f"{v:.5f}" for v in avg]])
    head = "停算 严重 低 完成 分摊 中位 在途 总副本 单份行 可增 可减 增 减"
    compare_head = "停算增 严重新增 严重消除 走满 胜负平 完成省 分摊省 普通 普通省 同图 数量差 单元差"
    ci_head = "分摊省 区间 普通省 区间 严重减少 区间"
    lines = [
        "# REBUILD141　联合学习过程和独立配对",
        "cold 指模型随机初始化且打分层为零，warm 指继承已完成 960 次更新的 139 流量模型。"
        "两者使用等分数合法起图。140 原方案单用七参数起图和原冻结位置模型。所有时延均为毫秒。"
        "低指走满且分摊低于一秒。严重含停算或分摊至少十秒。完成、分摊按各自请求数汇总，仅统计走满。"
        "中位与期末在途均值限走满。副本数、只有一份副本的阶段数及数量操作按所有终图平均。"
        "可增和可减列分别统计抽到的增减提议次数，不是所有可行选项数。增、减为实际采纳数。",
        "## 独立检验",
        table("方案 编号 "+head,absolute),
        "## 独立对照",
        "左方案与右方案配对比较。正的时延节省有利于左。严重与停算统计全部样本。胜负平按双方走满的分摊时延。"
        "普通限定双方都走满且都低于一秒。数量差为 22 行副本数量差的绝对值之和，单元差为两矩阵不同单元数，均按图平均。",
        table("方案 对照 编号 "+compare_head,contrast),
        "按完整场景重抽 10000 次，每处保留所有编号的分子分母配对，95% 区间不涵盖重训方差。"
        "严重减少以百分点计，正值有利于左侧。区间为逐项描述。",
        table("方案 对照 "+ci_head,intervals),
        "## 补充诊断　初始单副本阶段实际获得多少增配机会",
        "事后对独立检验逐步重建。每个场景每个起图单副本阶段只计一次。可行指在某次数量步骤访问的节点上"
        "至少一次允许给该阶段增加副本。提议与采纳均按至少一次计，最终增配按终图数量超过一份计。"
        "新增单份指原有多份但终图仅一份。提议率以初始单份为分母，采纳率以获得提议者为分母。"
        "上述可行性限实际访问路径，不能代表全局可达性，也不能认定所有单份阶段都该增加副本。",
        table("模型 初始单份 可行 提议 采纳 最终增配 新增单份 提议率% 采纳率%",exposure),
        "## 开发场景曲线",
        "固定 16 个独立场景，每处两次，共 32 条。最后一列是同场景两条抽样路径终图不同单元数的均值。",
        table("模型 批 "+head+" 抽样差",rows),
        "## 相同图对上的概率",
        "在开发场景第一条随机路径的相同提议上比较。count 为增减，position 为位置。"
        "给定提议的选择熵用比特表示，99 和 99.9 列是较高一方概率达到相应百分比的步骤占比。"
        "相邻差与起点差均为采纳概率平均绝对偏移，单位为百分点。翻转为相邻检查点跨过 50% 的比例，初始持平不计。",
        table("模型 批 类型 步 熵 99% 99.9% 相邻差 起点差 翻转%",values),
        "## 开发集配对变化",
        "箭头后期减前期统计风险，时延按前期减后期计算，正值代表后期节省。重抽方法同独立对照。",
        table("模型 区间 "+compare_head,changes),
        table("组别 时段 "+ci_head,periods),
        "## 每十六批训练记录",
        "每段使用不同场景。差为两条路径回报差的绝对值。梯度四列为分组裁剪前范数。"
        "抽样差为不同矩阵单元数，移动为五轮实际位置迁移次数，含后来改回的副本。",
        table("模型 批 回报 差 监督误差 接入 注意力 共享 评分 抽样差 熵 可增 可减 增 减 移动 初始副本",tr),
        "## 存档",
        f"运行提交 `{meta['sha']}`。推进 {meta['calls']} 次、更新 {meta['updates']} 次、前向 {meta['forwards']} 张图，"
        f"用时 {meta['seconds']:.2f} 秒。清单之外 JSON、NPZ、PT 的合并 SHA-256 为 `{meta['digest']}`。",
        "## 各检验场景分摊时延",
        table("场景 编号 "+" ".join(LABELS.values()),detail)]
    (OUT/"EVIDENCE.md").write_text("\n\n".join(lines)+"\n",encoding="utf8")


if __name__=="__main__":
    main()
