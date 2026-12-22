"""Read-only audit of REBUILD145 records. No model, simulator or policy calls."""
from collections import defaultdict
from itertools import combinations
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from training.placement_headroom import (ROOT,TRAIN,TEST,ARMS,SEEDS,ORDER,prev,direct,
    comparisons,archive,compare,weights)
from report_rebuild144 import replay,verify_counts,load_counts,check_row,unpack

OUT = Path("research/REBUILD145")
DRAWS = np.random.default_rng(145).multinomial(64,np.full(64,1/64),10000)
TITLES = {"learned-base":"七参数起图","equal-base":"等分起图",
          "learned-uniform":"七参数均匀","equal-uniform":"等分均匀",
          "equal0":"等分冻结评分","equal96":"等分接七参数组96","own96":"等分接本组96",
          "features":"去原评分","linear":"原输出144","expanded":"扩展144",
          **{f"s{i}":f"七参数{i}" for i in (0,16,48,72,96)}}
CONTRAST = [
    ("s96","s0",2),("linear","s96",2),("expanded","s96",2),("expanded","linear",2),
    ("learned-base","equal-base",1),("learned-uniform","learned-base",1),
    ("equal-uniform","equal-base",1),("s0","learned-uniform",1),
    ("equal0","equal-uniform",1),("s0","learned-base",1),("equal0","equal-base",1),
    ("s0","equal0",1),("s96","equal96",1),("own96","equal0",1),("own96","equal96",1),
    ("s96","features",1),("s16","s0",1),("s48","s16",1),("s72","s48",1),
    ("s96","s72",1),("s96","s48",1),("s96","s0",1),
    ("expanded","s0",2),("linear","s0",2)]
# Observation columns. All times below are in milliseconds.
F,BAD,DONE,DELAY,N,AREA,PENDING,REWARD,MS,CPU,WIRE,CSH,WSH,RADIO,COPIES,SINGLE = range(16)


def bound(info,counts,radio,pending):
    """Relax service order, locality, RAM/SSD and wired costs. See PROTOCOL."""
    cpu = np.sort(np.asarray(info["visible"][0])[:,0]*30)[::-1]
    work = np.asarray(info["visible"][1])[:,0]
    jobs = np.add.reduceat(work,[0,2,5,8,11,14,17,20])
    assert (jobs>0).all() and (cpu>0).all() and len(work)==22
    late = jobs.max()/cpu.min()
    total = max(0.,counts@jobs-pending*jobs.max()-late*cpu.sum())
    # Conservative rounding allowance (one extra largest job).
    total = max(0.,total-jobs.max())
    room = 7200*cpu
    assert total<=room.sum()
    amount = np.clip(total-(room.cumsum()-room),0,room)
    np.testing.assert_allclose(amount.sum(),total)
    return np.array([radio,(amount/cpu).sum()])*1000/counts.sum()


def observation(info,base,r,t,rep,counts,j):
    if t is not None:
        cost,_ = replay(info,base,t,rep,"direct")
        end = t["layers"][-1]
    else:
        cost,end = 0,base
    values = check_row(info,r,base,end)
    verify_counts(counts,r,j)
    x = unpack(end)
    direct.check(x,x,np.asarray(info["caps"]))
    busy = counts["busy"][j]
    extra = counts["residence"][j]-busy
    parts = np.array([busy[:32].sum(),busy[32:].sum(),extra[:32].sum(),
                      extra[32:].sum(),counts["radio"][j]])*1000/r["n"]
    ms = values[AREA]/values[N]
    np.testing.assert_allclose(ms,parts.sum(),atol=1e-5,rtol=1e-8)
    return np.array([*values,ms,*parts,x.sum(),(x.sum(1)==1).sum()]),cost


def cosine(a,b):
    denom = np.linalg.norm(a)*np.linalg.norm(b)
    return float(a@b/denom) if denom else np.nan


def train_audit(k,log):
    file = ROOT/f"train/{k:03}.json"
    d,c = prev.read(file),load_counts(file)
    assert [i["seed"] for i in d["inputs"]]==TRAIN[(k-97)*4:(k-96)*4]
    assert set(d["runs"])==set(ARMS) and len(c["radio"])==64
    f,updates = 4,0
    for j,name in enumerate(ARMS):
        a = d["runs"][name]
        rows,paths = a["rows"],a["paths"]
        assert len(rows)==len(paths)==16
        reference = d["runs"][ARMS[0]]["rows"]
        compare(reference,rows)
        for n in (1,2,3):
            compare(rows[::4],rows[n::4])
        stats,ent,nochange,concentrated = [],[[],[]],[[],[]],[[],[]]
        for i,(r,t) in enumerate(zip(rows,paths)):
            assert r["base"]==reference[4*(i//4)]["base"]
            z,cost = observation(d["inputs"][i//4],r["base"],r,t,i%4,c,j*16+i)
            stats.append(z)
            f += cost
            for (kind,_),(_,law) in zip(ORDER,t["steps"]):
                if len(law)==1:
                    continue
                p = np.asarray(law)
                idx = int(kind=="position")
                ent[idx].append(-(p@np.log(p))/np.log(len(p)))
                nochange[idx].append(p[0])
                concentrated[idx].append(p.max()>=.99)
        a0 = d["runs"][name.split("-")[0]+"-linear"]
        if k==97:
            assert [v["layers"] for v in paths]==[v["layers"] for v in a0["paths"]]
        z = np.stack(stats)
        rew = z[:,REWARD].reshape(4,4)
        adv = (rew-rew.mean(1,keepdims=True))*4/3
        g = np.array(a["gradients"])
        v = a["learning"]
        assert 0<=v["kl"]<=.25 and 0<v["scale"]<=1 and np.isfinite(v["weights"]).all()
        assert g.shape==(4,len(v["weights"])) and len(v["weights"])==(96 if j%2 else 32)
        np.testing.assert_allclose([rew.mean(),np.abs(adv).mean(),np.linalg.norm(g.mean(0))],
                                   [v["reward"],v["adv"],v["grad"]],atol=1e-11,rtol=1e-9)
        updates += int(v["grad"]>0)
        if k==144:
            with np.load(ROOT/f"models/{name}.npz") as model:
                np.testing.assert_array_equal(model["weights"],v["weights"])
        agree = [cosine(x,y) for x,y in combinations(g,2)]
        halves = [cosine(g[0]+g[i],g[[j for j in range(1,4) if j!=i]].sum(0))
                  for i in range(1,4)]
        share = np.abs(adv).sum(1)
        diff = np.array([len({t["layers"][-1] for t in paths[i:i+4]}) for i in range(0,16,4)])
        log[name].append(dict(batch=k,grad=v["grad"],kl=v["kl"],step=v["scale"],
            reward=rew.mean(),adv=np.abs(adv).mean(),cos=np.nanmean(agree),half=np.nanmean(halves),
            opposed=np.mean(np.array(agree)<0),share=share.max()/max(1e-12,share.sum()),
            severe=z[:,BAD].sum(),stop=z[:,F].sum(),unique=diff.mean(),
            slow=((z[:,F]>0)|(z[:,MS]>=1000)).reshape(4,4).any(1).tolist(),
            failures=(z[:,BAD]>0).reshape(4,4).any(1).tolist(),
            Hq=np.mean(ent[0]),Hp=np.mean(ent[1]),stayQ=np.mean(nochange[0]),
            stayP=np.mean(nochange[1]),peakQ=np.mean(concentrated[0]),peakP=np.mean(concentrated[1]),
            gradients=g.tolist(),weights=v["weights"]))
    return f,updates


def test_audit(j,store,bounds,layouts,tail=None):
    file = ROOT/f"test/{j:03}.json"
    d,c = prev.read(file),load_counts(file)
    assert [i["seed"] for i in d["inputs"]]==TEST[j:j+4]
    planned = list(comparisons({k:None for k in ARMS}))
    assert set(d["rows"])=={p[0] for p in planned}
    ix = {tuple(key):i for i,key in enumerate(d["unique"])}
    used,refs,anchor = set(),{},{}
    f = 8
    for name,origin,_,mode,_,n in planned:
        rows = d["rows"][name]
        assert len(rows)==4*n
        paths = d["paths"].get(name,[None]*len(rows))
        for i,(r,t) in enumerate(zip(rows,paths,strict=True)):
            info = d["inputs"][i//n]
            s = info["seed"]
            base = d["rows"][origin+"-base"][i//n]["base"]
            compare([refs.setdefault(s,r)],[r])
            key = (s,r["steps"][0]["packed"])
            idx = ix[key]
            used.add(key)
            assert (t is None)==(mode=="base")
            z,cost = observation(info,base,r,t,4+i%n,c,idx)
            if tail is not None and name.endswith("-s96") and (z[F] or z[MS]>=1000):
                stay = c["residence"][idx]
                k = int(stay.argmax())
                tail.append([name,s,t["rep"],"停" if z[F] else z[MS],int(z[PENDING]),
                             f"CPU {k}" if k<32 else f"链路 {k-32}",100*stay[k]/r["area"]])
            if mode=="uniform":
                assert all(max(p)==min(p) for _,p in t["steps"])
            else:
                f += cost
            store[name].append(z)
            layouts[name].append(key[1])
            if not r["f"]:
                counts = c["arrivals"][idx]
                radio = c["radio"][idx]
                if s in anchor:
                    np.testing.assert_array_equal(counts,anchor[s][0])
                    np.testing.assert_allclose(radio,anchor[s][1],rtol=1e-8,atol=1e-5)
                    compare([anchor[s][3]],[r])
                if s not in anchor or r["pending"]<anchor[s][2]:
                    anchor[s] = counts,radio,r["pending"],r
    assert used==set(ix) and len(ix)==len(d["unique"])==len(c["radio"])
    for info in d["inputs"]:
        a = anchor[info["seed"]]
        bounds.append(bound(info,*a[:3]))
    return len(ix),f


def verify(limit=144,blocks=16):
    archive()
    meta = prev.read(ROOT/"manifest.json")
    assert meta["source"]==prev.sha(Path(direct.__file__).with_name("placement_headroom.py"))
    assert meta["engine"]==prev.sha(prev.LIB) and meta["reproduced"]
    old = prev.read(direct.ROOT/"test/000.json")
    assert prev.read(ROOT/"replay.json")=={f"{m}-learned":old["rows"][f"{m}-learned"] for m in SEEDS}
    steps = {p[0]:p[1:4] for p in meta["progress"]}
    calls,updates,f = steps["verified"]
    assert [calls,updates]==[16,0] and f==8+sum(len(p) for m in SEEDS
        for t in old["paths"][f"{m}-learned"] for _,p in t["steps"] if len(p)>1)
    log,store,bounds,layouts = defaultdict(list),defaultdict(list),[],defaultdict(list)
    for k in range(97,limit+1):
        cnt,u = train_audit(k,log)
        calls += 64
        updates += u
        f += cnt
        assert [calls,updates,f]==steps[f"train-{k}"]
    tail = []
    for j in range(0,blocks*4,4):
        n,cnt = test_audit(j,store,bounds,layouts,tail)
        calls += n
        f += cnt
        assert [calls,updates,f]==steps[f"test-{j+4}"]
    if blocks==16:
        assert meta["done"] and meta["digest"]==direct.old.digest(ROOT)
        assert calls==meta["calls"]<=7200 and f==meta["forwards"]<=9_000_000
        assert updates==meta["updates"]<=192 and meta["seconds"]<8100 and meta["size"]<1.2e9
        for name in ARMS:
            assert prev.sha(ROOT/f"models/{name}.npz")==meta["files"][name]
    data = {name:np.array(rows).reshape(4*blocks,-1,16) for name,rows in store.items()}
    low = np.array(bounds)
    for z in data.values():
        assert ((z[:,:,MS]+1e-4>=low.sum(1)[:,None])|(z[:,:,F]>0)).all()
    return meta,log,data,low,layouts,tail

def weighted(z,mask,column=MS):
    total = z[...,N][mask].sum()
    return (z[...,column]*z[...,N])[mask].sum()/total if total else np.nan


def stats(z):
    full = z[...,F]==0
    normal = full&(z[...,MS]<1000)
    total = z[...,DONE][full].sum()
    return [full.size,int((~full).sum()),int(z[...,BAD].sum()),int(normal.sum()),
            z[...,DELAY][full].sum()/total if total else np.nan,weighted(z,full),
            np.median(z[...,MS][full]) if full.any() else np.nan,weighted(z,normal),
            z[...,PENDING][full].mean() if full.any() else np.nan,
            z[...,COPIES].mean(),z[...,SINGLE].mean()]


def interval(a,b):
    x,y = DRAWS@a,DRAWS@b
    mask = y>0
    if not mask.any():
        return [np.nan,"—"]
    lo,hi = np.quantile(x[mask]/y[mask],[.025,.975])
    return [a.sum()/b.sum(),f"[{lo:+.3f}, {hi:+.3f}]"]


def diff(x,y):
    # Input shape (scenario, model x repeat, field).
    full = x[...,F]+y[...,F]==0
    ok = full&(x[...,MS]<1000)&(y[...,MS]<1000)
    np.testing.assert_array_equal(x[...,N][full],y[...,N][full])
    delta = y[...,AREA]-x[...,AREA]
    def paired(mask):
        return interval((mask*delta).sum(1),(mask*x[...,N]).sum(1))
    v = delta[full]
    return [int(x[...,F].sum()-y[...,F].sum()),int(((x[...,BAD]>0)&(y[...,BAD]==0)).sum()),
            int(((x[...,BAD]==0)&(y[...,BAD]>0)).sum()),int(full.sum()),
            f"{(v>0).sum()}/{(v<0).sum()}/{(v==0).sum()}",*paired(full),int(ok.sum()),*paired(ok)]


def fstr(x):
    if isinstance(x,(float,np.floating)):
        return f"{x:.3f}" if np.isfinite(x) else "—"
    return str(x)


def md(head,rows):
    return "\n".join("|"+"|".join(map(fstr,row))+"|" for row in
                     [head.split(),["---"]*len(head.split()),*rows])


def arm(data,name,m,n):
    return data[name if name in data else f"{m}-{name}"][:,:n]


def comparisons_report(data):
    metric,contrasts,combined = [],[],[]
    for tag,label in TITLES.items():
        for m in (["共用"] if tag in data else SEEDS):
            z = arm(data,tag,m,None)
            metric.append([label,m,*stats(z)])
    for tag,ref,n in CONTRAST:
        xs,ys = [],[]
        for m in (["共用"] if tag in data and ref in data else SEEDS):
            x,y = arm(data,tag,m,n),arm(data,ref,m,n)
            xs.append(x)
            ys.append(y)
            contrasts.append([TITLES[tag],TITLES[ref],n,m,*diff(x,y)])
        row = diff(np.concatenate(xs,axis=1),np.concatenate(ys,axis=1))
        combined.append([TITLES[tag],TITLES[ref],n,*row])
    head = "停算增 严重新增 严重消除 走满 胜负平 节省 区间 普通 普通省 区间"
    return [
        "## 新场景全部样本",
        "七参数或等分指起图来源。0、16、48、72、96 是 144 保存的批次，原输出144及扩展144 是本轮继续训练到第 144 批。去原评分保留图预测特征与第 96 批修正。均匀组在每一步从合法候选中等概率抽样。单份行是只有一份副本的阶段数。时延按请求加权，中位数按走满轨迹计算。",
        md("策略 编号 条数 停算 严重 低于一秒 完成 分摊 中位 低于一秒均值 在途 副本 单份行",metric),
        "## 完整场景配对",
        "正节省表示左侧较快。每处按相同抽样编号从 4 开始，先列合并结果，再列各模型。两个共用对照之间只计一次。严重为停算或分摊至少十秒，普通要求两条均走满且都低于一秒。停算增为净增。胜负平按双方走满逐条统计。95% 区间按场景重抽一万次，保留编号与抽样的相关性，未校正多重比较。最后两项续训末轮对第 0 批为补充比较。",
        md("策略 对照 每处 "+head,combined),md("策略 对照 每处 编号 "+head,contrasts)]


def reference(data,low,layouts):
    results,gaps,physics,scenes,records = [],[],[],[],[]
    for m in SEEDS:
        key = f"{m}-s96"
        z = data[key]
        full = z[...,F]==0
        normal = full&(z[...,MS]<1000)
        valid = normal.any(1)
        finish = full.any(1)
        pick = np.where(full,z[...,MS],np.inf).argmin(1)
        best = z[np.arange(len(z)),pick]
        copies = np.array(layouts[key]).reshape(64,16)
        for i in range(64):
            assert len(set(z[i,full[i],N]))<=1
            vals = z[i,normal[i],MS]
            scenes.append([TEST[i],m,int(full[i].sum()),int(z[i,:,BAD].sum()),len(vals),
                           len(set(copies[i])),low[i].sum(),z[i,0,MS] if full[i,0] else "停",
                           vals.mean() if len(vals) else "—",vals.min() if len(vals) else "—",
                           vals.max() if len(vals) else "—",pick[i]+4 if finish[i] else "—"])
        for size in (1,2,4,8,16):
            ok = full[:,:size]
            pos = np.where(ok,z[:,:size,MS],np.inf).argmin(1)
            t = z[np.arange(64),pos]
            mask = ok.any(1)
            paired = full[:,0]&mask
            results.append([m,size,int((~mask).sum()),int(t[mask,BAD].sum()),weighted(t,mask),
                            weighted(z[:,0],paired)-weighted(t,paired),
                            int((paired&(z[:,0,MS]>t[:,MS])).sum())])
        # Each scene is weighted by its arrivals once regardless of how many draws qualified.
        mean = (z*normal[...,None]).sum(1)/normal.sum(1).clip(min=1)[:,None]
        a = mean[:,N]*valid
        gap = mean[:,MS]-best[:,MS]
        gaps.append([m,int(valid.sum()),int((normal.sum(1)>=2).sum()),
                     weighted(mean,valid),weighted(best,valid),*interval(a*gap,a),
                     *np.quantile(gap[valid],[.25,.5,.75]),np.average(low.sum(1),weights=a)])
        parts = [np.average(mean[:,i]-best[:,i],weights=a) for i in (CPU,WIRE,CSH,WSH,RADIO)]
        np.testing.assert_allclose(sum(parts),np.average(gap,weights=a),atol=1e-4)
        physics.append([m,*parts,sum(parts)])
        records.append((z,normal,best,mean))
    first,both,third,fourth = zip(*records)
    z = np.stack(first,axis=1)
    mask = np.stack(both,axis=1)
    chosen = np.stack(third,axis=1)
    mean = np.stack(fourth,axis=1)
    common = mask.all((1,2))
    fastest = np.where(mask,z[...,MS],np.inf).min((1,2))
    common_n = z[:,0,0,N]*common
    summary = []
    for part in ("两编号各自最快","两编号合并最快"):
        y = chosen[...,MS].mean(1) if part.startswith("两编号各自") else fastest
        x = mean[...,MS].mean(1)
        summary.append([part,int(common.sum()),np.average(x[common],weights=common_n[common]),
                        np.average(y[common],weights=common_n[common]),
                        *interval(np.where(common,x-y,0)*common_n,common_n),
                        np.average(low[:,0],weights=common_n),np.average(low[:,1],weights=common_n)])
    records = {str(m):dict(ms=data[f"{m}-s96"][:,:,MS].tolist(),
                           stop=data[f"{m}-s96"][:,:,F].tolist()) for m in SEEDS}
    return [
        "## 已经观察到的可改善空间",
        "仅事后比较前若干次抽样中走满者的最低分摊。节省和更快数对照第一张且第一张也走满。全停不填入时延。",
        md("编号 张数 全停 最快仍严重 最快分摊 较首张节省 更快场景",results),
        "同一场景先计算低于一秒的各次分摊均值，再减去其中的最低分摊，每处按到达数加权一次。四分位数按场景。下界为放宽约束的物理估算。",
        md("编号 有合格 至少两张 均值 最低 节省 区间 P25 P50 P75 下界",gaps),
        "两编号全部 32 张都低于一秒的同一子集。合并最快还允许事后选择模型。",
        md("比较 场景数 均值 最低 节省 区间 无线 下界计算",summary),
        "同编号同场景，从低于一秒的部署均值到其中最快者。正数表示节省。共享额外驻留为资源驻留积分减去忙碌时间。",
        md("编号 CPU服务 有线服务 CPU共享 有线共享 无线 合计",physics)],scenes,records


def training_report(log):
    rows = []
    for name,steps in log.items():
        for a in (0,16,32,48):
            v = steps[a:a+16] if a<48 else steps
            def mean(k):
                return np.nanmean([s[k] for s in v])
            def total(k):
                return int(sum(s[k] for s in v))
            u = np.array([d["gradients"] for d in v]).reshape(len(v)*4,-1)
            path = np.vstack((weights(int(name.split("-")[0])),np.array([z["weights"] for z in steps])[:,:32]))
            shifts = np.diff(path,axis=0)
            p = shifts[a:a+16] if a<48 else shifts
            rows.append([name,f"{v[0]['batch']}–{v[-1]['batch']}",mean("reward"),mean("adv"),
                        mean("cos"),mean("half"),mean("opposed"),mean("share"),
                        np.linalg.norm(u.mean(0))/np.linalg.norm(u,axis=1).mean(),
                        mean("kl"),sum(z["step"]<1 for z in v),
                        mean("Hq"),mean("Hp"),mean("peakQ"),mean("peakP"),mean("unique"),
                        np.linalg.norm(p.sum(0))/np.linalg.norm(p,axis=1).sum(),total("stop"),total("severe")])
    return ["## 续训诊断",
            "梯度由同场景四次抽样合成，未做自然梯度预处理。场景余弦为每批六对场景梯度的平均方向余弦。半批余弦为三种二对二拆分的平均余弦。反向为余弦小于零的比例。最大份额为单场景绝对优势之和占全批最大比例。合力为平均梯度的范数除以各场景梯度范数的均值。折返比为原 32 个参数净变化长度除以逐批变化长度之和。熵除以同候选数量的最大熵，集中指最大概率至少 99%，仅含有多个选项的步骤。不同图为每处四张样本中不同终图数量。每段遇到不同场景。",
            md("组别 批次 回报 绝对优势 场景余弦 半批余弦 反向 最大份额 合力 KL 缩步 数量熵 位置熵 数量集中 位置集中 不同图 折返比 停算 严重",rows)]


def gradient_mass(log):
    rows = []
    for name,values in log.items():
        norm = np.linalg.norm([v["gradients"] for v in values],axis=-1)
        kl = np.array([v["kl"] for v in values])
        half = np.array([v["half"] for v in values])
        for field,label in (("slow","任一停算或至少一秒"),("failures","任一严重")):
            affected = np.array([v[field] for v in values])
            has = affected.any(1)
            rows.append([name,label,int(affected.sum()),int(has.sum()),
                         np.median(norm[affected]),np.median(norm[~affected]),
                         100*norm[affected].sum()/norm.sum(),
                         100*np.square(norm[affected]).sum()/np.square(norm).sum(),
                         100*kl[has].sum()/kl.sum(),half[~has].mean()])
    return ["## 少数慢轨迹对学习信号的影响（事后拆分）",
            "一处四条轨迹中至少一条符合条件即标记场景。各组分母为 192 处场景、48 批。范数按场景取原始梯度向量的欧氏长度，前两列中位数分别取标记场景和其余场景。范数份额与平方份额先逐场景取长度或其平方再求和。KL 份额为含标记场景批次的 KL 总和占所有批次之比。其余余弦只看未标记批次的半批方向。份额不能解释为抽掉这些轨迹后训练结果将改变多少。",
            md("组别 条件 场景 批次 标记中位 其余中位 范数份额% 平方份额% KL份额% 其余余弦",rows)]


def severe_cases():
    header = Path("simulation/native/scenario.hpp").read_text(encoding="utf8")
    raw = header.split("std::array<double,104> mbps = {",1)[1].split("};",1)[0]
    assert "capacity *= 0.80" in header
    links = np.fromstring(raw,sep=",")*.8
    assert len(links)==104 and set(links)=={2000,4000,8000}
    rows = []
    for file in sorted((ROOT/"train").glob("*.json")):
        d = prev.read(file)
        counts = load_counts(file)
        for idx,name in enumerate(ARMS):
            for i,r in enumerate(d["runs"][name]["rows"]):
                if not r["f"] and r["area"]<10*r["n"]:
                    continue
                j = 16*idx+i
                stay = counts["residence"][j]
                k = int(stay.argmax())
                t = r["steps"][0]["report"]["time"]
                host,work = map(np.asarray,d["inputs"][i//4]["visible"][:2])
                if k<32:
                    label = f"CPU {k}"
                    amount = counts["dispatch"][j,:,k]*work[:,0]/(host[k,0]*30)
                else:
                    label = f"链路 {k-32}"
                    amount = counts["hops"][j,:,k-32]*work[:,1]*100/links[k-32]
                other = d["runs"][ARMS[idx^1]]["rows"][i]
                rows.append([file.stem,name,r["seed"],i%4,t,
                             "停" if r["f"] else r["area"]/r["n"],r["pending"],label,
                             100*stay[k]/r["area"],100*amount.sum()/t,int(amount.argmax()),
                             100*amount.max()/t,"停" if other["f"] else other["area"]/other["n"]])
    return ["## 续训中所有严重失败（事后定位）",
            "此表时间单位为秒。选实际累计驻留最大的资源。送入比例按派给节点的计算量或实际进入有向链路的数据量除以截至观察时的容量计算，含未完成服务。阶段编号从零开始，列出对该资源贡献最大的阶段。另一组沿用相同编号、场景和随机数，不代表只改了一步。",
            md("批次 策略 场景 抽样 走过秒 分摊秒 在途 资源 驻留占比% 送入比例% 阶段 该阶段送入比例% 另一组秒",rows)]


def report(verified):
    meta,log,data,low,layouts,tail = verified
    parts,scenes,_ = reference(data,low,layouts)
    details = [f"实测提交 `{meta['sha']}`。合并摘要 `{meta['digest']}`。共 {meta['calls']} 次推进、{meta['updates']} 次更新、{meta['forwards']} 张图前向，主实验 {meta['seconds']:.2f} 秒。"]
    text = ["# REBUILD145　独立复核与场景记录","时延单位为毫秒。编号 12401 和 12402 使用相同场景。",
            *details,*parts,*comparisons_report(data),*training_report(log),
            *gradient_mass(log),*severe_cases(),
            "## 第 96 批 16 次抽样中所有停算与分摊至少一秒的记录",
            "列出实际驻留时间最大的资源，编号从零开始。停算不计算完整窗口时延。",
            md("模型 场景 抽样 分摊毫秒 在途 资源 驻留占比%",tail),
            "## 逐场景第96批的16次抽样",
            "均值、最小、最大仅计走满且低于一秒。首张列只要求走满。抽样编号从 4 开始。",
            md("场景 模型 走满 严重 低于一秒 不同图 下界 首张 均值 最小 最大 最快编号",scenes)]
    (OUT/"EVIDENCE.md").write_text("\n\n".join(text)+"\n",encoding="utf8")
    print(*details)


if __name__=="__main__":
    report(verify())
