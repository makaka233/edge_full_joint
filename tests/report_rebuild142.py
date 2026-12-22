"""Reconstruct the full action path from recorded probabilities. No simulator/model calls."""
from collections import defaultdict
from pathlib import Path
import sys
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from training.placement_proposal import (ROOT,SEEDS,ARMS,TRAIN,TEST,DEV,STEPS,ORDER,q,joint,
    count_draws,prev,NEED,archive,digest,packed,check)
from training.placement_pairs import unpack,redirect,pair_space
from report_rebuild141 import (verify_counts,load_counts,change,bootstrap,dataset,metrics,
    fixed_path,table,check_row,PERIODS)
from training.agent_d_run import compare

OUT = Path("research/REBUILD142")
LABEL = dict(uniform="均匀",count="数量",flow="流量",fixed="仅换址",ref="140原方案")
CONTRAST = [("count","uniform"),("flow","uniform"),("flow","count"),
            ("uniform","fixed"),("count","fixed"),("flow","fixed"),
            ("uniform","ref"),("count","ref"),("flow","ref")]


def history():
    results = []
    for j in range(0,len(q.TEST),8):
        d = prev.read(q.ROOT/f"test/{j:03}.json")
        a,b = (d["rows"][f"{m}-fixed"] for m in SEEDS)
        for x,y in zip(a,b,strict=True):
            prev.match([x],[y])
            ca,cb = [unpack(t["steps"][0]["packed"]).sum(1) for t in (x,y)]
            assert np.array_equal(ca,cb) and not x["f"] and not y["f"]
            dx,dy = [1000*t["area"]/t["n"] for t in (x,y)]
            if (dx>=10000)!=(dy>=10000):
                results.append([x["seed"],(ca==1).sum(),dx,dy])
    return results


def replay(info,base,t,rep,kind,training=False,initial=False,focus=None):
    if kind in ("ref","fixed"):
        return 2*fixed_path(info,base,t,rep)[0],[0.]*15
    assert len(t["steps"])==112 and t["rep"]==rep
    seed = info["seed"]
    pairs,u = joint.draws(seed,rep)
    nodes,w = count_draws(seed,rep)
    x = unpack(base)
    caps = np.asarray(info["caps"])
    check(x,x,caps)
    single = x.sum(1)==1
    feasible,offered,taken = np.zeros((3,22),dtype=bool)
    nadd,ndrop,add,drop,moved,forwards = 0,0,0,0,0,0
    lp = 0.
    stats = []
    for (what,k),step in zip(ORDER,t["steps"],strict=True):
        n,marker = step[:2]
        if what=="position":
            a,b = pairs[k]
            ix,opts,total = pair_space(x,caps,a,b)
            assert n==total and marker==0
            coin = u[k,1]
            if n>1:
                assert len(step)==4
                lp -= np.log(n-1)
        else:
            a = nodes[k]
            room = caps[a]-x[:,a]@NEED
            ids = np.flatnonzero(((x[:,a]==1)&(x.sum(1)>1))|
                                 ((x[:,a]==0)&(NEED<=room).all(1)))
            assert len(ids)==n-1
            coin = w[k,1]
            if n>1:
                feasible[ids[x[ids,a]==0]] = True
                p = np.asarray(step[4])
                if focus is not None and focus["row"] in ids and not x[focus["row"],a]:
                    focus["opportunity"] += 1
                    focus["mass"] += float(p[np.searchsorted(ids,focus["row"])])
                assert len(step)==5 and p.shape==ids.shape and (p>0).all()
                assert abs(p.sum()-1)<1e-12
                if kind=="uniform" or initial:
                    assert abs(p-1/len(ids)).max()<1e-14
                j = np.searchsorted(np.cumsum(p),w[k,0],side="right")
                row = ids[j]
                assert marker==(row+1)*(-1 if x[row,a] else 1)
                lp += np.log(p[j])
                forwards += 1+int(training)+int(kind=="flow")
                stats.append([len(ids),p.max(),-(p*np.log2(p)).sum()])
                nadd += int(marker>0)
                ndrop += int(marker<0)
                if marker>0:
                    offered[row] = True
                    if focus is not None and focus["row"]==row:
                        focus["offer"] += 1
                        focus["accept"] += step[3]
        if n>1:
            forwards += 2
            prob,accept = step[2:4]
            assert 0<prob<1 and accept==int(coin<prob)
            lp += np.log(prob if accept else 1-prob)
            if accept:
                if what=="position":
                    options = opts[(opts!=x[ix,a]).any(1)]
                    y = options[int(u[k,0]*(n-1))]
                    moved += int((y!=x[ix,a]).sum())
                    redirect(x,a,b,ix,y)
                else:
                    x[row,a] ^= 1
                    if marker>0:
                        taken[row] = True
                        add += 1
                    else:
                        drop += 1
                check(x,x,caps)
        else:
            assert step==[1,0]
        if what=="position" and k%16==15:
            assert packed(x)==t["layers"][k//16]
    assert abs(lp-t["lp"])<1e-8 and x.sum()==int(unpack(base).sum())+add-drop
    end = x.sum(1)==1
    assert not (single&~end&~taken).any()
    return forwards,[nadd,ndrop,add,drop,moved,single.sum(),(single&feasible).sum(),
        (single&offered).sum(),(single&taken).sum(),(single&~end).sum(),(~single&end).sum(),
        *np.mean(stats,0),len(stats)]


def training(limit=96):
    updates,forwards = 0,0
    logs = defaultdict(list)
    for k in range(1,limit+1):
        file = ROOT/f"train/{k:03}.json"
        d = prev.read(file)
        assert [c["seed"] for c in d["inputs"]]==TRAIN[8*(k-1):8*k]
        counts = load_counts(file)
        for i,arm in enumerate(ARMS):
            run = d["runs"][arm]
            rows = run["rows"]
            prev.match(rows[::2],rows[1::2])
            prev.match(rows,d["runs"][ARMS[0]]["rows"])
            stats,ret,dist = [],[],[]
            assert len(rows)==16
            for j,(r,t) in enumerate(zip(rows,run["paths"],strict=True)):
                c = d["inputs"][j//2]
                f,op = replay(c,r["base"],t,j%2,arm.split("-")[1],True,k==1)
                forwards += f
                stats.append(op)
                ret.append(check_row(c,r,r["base"],t["layers"][-1])[-1])
                verify_counts(counts,r,16*i+j)
                if j%2:
                    dist.append((unpack(t["layers"][-1])!=unpack(run["paths"][j-1]["layers"][-1])).sum())
            s = run["learning"]
            delta = abs(np.diff(np.reshape(ret,(-1,2)),axis=1)).mean()
            np.testing.assert_allclose([np.mean(ret),delta],[s["reward"],s["adv"]])
            assert np.isfinite([s["loss"],s["grad"]]).all() and s["updated"]==bool(delta)
            updates += int(s["updated"])
            if k in STEPS:
                assert s["digest"]==prev.read(ROOT/f"dev/probe-{k:03}.json")[arm]["digest"]
            logs[arm].append([s["reward"],s["adv"],s["grad"],np.mean(dist),
                              *np.mean(stats,0)[[0,1,2,3,4,12,13]]])
    return updates,forwards,logs


def load(file,seeds,reps,store,initial):
    d = prev.read(file)
    assert d["reps"]==reps and [r["seed"] for r in d["inputs"]]==seeds
    index = {tuple(v):i for i,v in enumerate(d["unique"])}
    counts = load_counts(file)
    used,ref = set(),{}
    forwards = 0
    for arm,rows in d["rows"].items():
        kind = arm.split("-")[1]
        assert len(rows)==len(seeds)
        for i,(r,t) in enumerate(zip(rows,d["paths"][arm],strict=True)):
            c = d["inputs"][i]
            compare([ref.setdefault(c["seed"],r)],[r])
            if kind!="ref":
                prev.match([d["rows"][ARMS[0]][i]],[r])
            f,op = replay(c,r["base"],t,reps[i],kind,initial=initial)
            forwards += f
            end = t["layers"][-1]
            key = (r["seed"],end)
            used.add(key)
            verify_counts(counts,r,index[key])
            store[arm].append((check_row(c,r,r["base"],end),unpack(end),op))
    assert used==set(index) and len(index)==len(d["unique"])==len(counts["arrivals"])
    return forwards,len(index)

def probe(arm,steps):
    """Compare distributions on the same pre-training decisions for this scorer."""
    with np.load(ROOT/f"dev/{arm}.npz") as f:
        mask,feat = f["mask"],f["feat"]
    assert mask.any(1).all() and np.isfinite(feat).all()
    if arm.endswith("count"):
        assert not feat[:,:,2:].any()
    n = mask.sum(1)
    # Sum the probabilities within equal (count, direction) groups, then redistribute
    # uniformly inside each group. Only differences between otherwise tied choices vanish.
    groups = ((feat[:,:,0]*3).round().astype(int)*2+(feat[:,:,1]>0))
    same = (groups[:,:,None]==groups[:,None,:])&mask[:,None,:]
    div = np.maximum(1,same.sum(-1))
    uniform = mask/n[:,None]
    last = uniform
    result = {}
    for k in steps:
        state = prev.read(ROOT/f"dev/probe-{k:03}.json")[arm]
        assert prev.sha(ROOT/f"models/{arm}-{k:03}.pt")==state["file"]
        p = np.zeros_like(mask,dtype=float)
        p[mask] = state["p"]
        assert (p[mask]>0).all() and abs(p.sum(1)-1).max()<1e-12
        if not k:
            assert abs(p-uniform).max()<1e-14
        tied = (same*p[:,None,:]).sum(-1)*mask/div
        if arm.endswith("count"):
            assert abs(tied-p).max()<1e-12
        ent = -(p*np.log2(np.where(mask,p,1))).sum(1)
        relative = (ent[n>1]/np.log2(n[n>1])).mean()
        single = (groups==3)&mask
        tv = lambda other: 50*abs(p-other).sum(1).mean()
        result[k] = [len(n),relative,p.max(1).mean()*100,tv(uniform),tv(last),tv(tied),
                     (p*single).sum(1).mean()*100,(p*(feat[:,:,1]>0)).sum(1).mean()*100]
        last = p
    return result


def verify(limit=96,final=True):
    archive()
    meta = prev.read(ROOT/"manifest.json")
    assert meta["joint_replay"] and meta["reproduced"] and meta["uniform_replay"]
    assert meta["source"]==prev.sha(Path("training/placement_proposal.py"))
    assert meta["parent"]==prev.sha(Path(q.__file__)) and meta["engine"]==prev.sha(prev.LIB)
    if final:
        assert limit==96 and meta["done"] and meta["digest"]==digest(ROOT)
    updates,f,logs = training(limit)
    train_forwards = f
    f += 3+2*40+8+8
    for s in joint.TEST[:8]:
        d = prev.read(joint.ROOT/f"test/{s}.json")
        f += sum(2*sum(st[0]>1 for st in d["paths"][f"{m}-flow"]["steps"]) for m in SEEDS)
    old = prev.read(q.ROOT/"test/000.json")
    for m in SEEDS:
        for t in old["paths"][f"{m}-transfer"]:
            f += sum(4+3*int(kind=="count") for (kind,k),st in zip(ORDER,t["steps"]) if st[0]>1)
    assert f-train_forwards==meta["progress"][1][3]
    f += 8*limit+len(DEV)
    calls = 15+8*limit*2*len(ARMS)
    steps = [k for k in STEPS if k<=limit]
    probes = {arm:probe(arm,steps) for arm in ARMS}
    dev = {}
    for k in steps:
        store = defaultdict(list)
        for j in (0,8):
            a,b = load(ROOT/f"dev/{k:03}-{j}.json",[i for i in DEV[j:j+8] for _ in range(2)],
                       [2,3]*8,store,k==0)
            calls += b
            f += a
        for arm in ARMS:
            dev[arm,k] = dataset(store[arm])
            f += probes[arm][k][0]
            if not k:
                assert dev[arm,k].ops[:,-1].sum()==probes[arm][k][0]
    stage = f"dev-{limit}" if limit in STEPS else f"train-{limit:03}"
    end = next(x for x in meta["progress"] if x[0]==stage)
    assert end[1:4]==[calls,updates,f],(end,calls,updates,f)
    test = {}
    if final:
        store = defaultdict(list)
        for j in range(0,len(TEST),8):
            a,b = load(ROOT/f"test/{j:03}.json",TEST[j:j+8],[2]*8,store,False)
            calls += b
            f += a+16
        test = {name:dataset(data) for name,data in store.items()}
        assert calls==meta["calls"]<=9000 and updates==meta["updates"]<=384
        assert f==meta["forwards"]<=3200000
        assert meta["seconds"]<8700 and meta["size"]<1e9
    return meta,logs,probes,dev,test


def resample(n):
    return np.random.default_rng(142).multinomial(n,np.ones(n)/n,size=10000).astype(float)


def exposures(name,t):
    a,b,c,d,e,g = t.ops[:,5:11].sum(0).astype(int)
    assert a-e+g==(t.copies==1).sum()
    return [name,a,b,c,d,e,g,100*c/a,100*d/c if c else 0]


def evaluation(test):
    absolute,contrast,intervals,detail,reach = [],[],[],[],[]
    draws = resample(len(TEST))
    for a in LABEL:
        for m in SEEDS:
            key = f"{m}-{a}"
            t = test[key]
            absolute.append([LABEL[a],m,*metrics(t)])
            if a not in ("fixed","ref"):
                reach.append(exposures(key,t))
    for a,b in CONTRAST:
        pairs = []
        for m in SEEDS:
            x,y = test[f"{m}-{a}"],test[f"{m}-{b}"]
            pairs.append((x,y))
            contrast.append([LABEL[a],LABEL[b],m,*change(x,y)])
        intervals.append([LABEL[a],LABEL[b],*bootstrap(pairs,draws)])
    for i,s in enumerate(TEST):
        for m in SEEDS:
            items = [test[f"{m}-{a}"] for a in LABEL]
            detail.append([s,m,*["停算" if t.f[i] else t.ms[i] for t in items]])
    return absolute,contrast,intervals,detail,reach

def common(test):
    # Same scenes for both seeds and all methods. Conditional diagnostic only.
    rows = []
    for threshold in (np.inf,10000,1000):
        ids = np.logical_and.reduce([(t.f==0)&(t.ms<threshold) for t in test.values()])
        if not ids.any():
            continue
        for m in SEEDS:
            items = [test[f"{m}-{a}"] for a in LABEL]
            values = [t.area[ids].sum()/t.n[ids].sum() for t in items]
            rows.append(["全走满" if np.isinf(threshold) else f"均低于{int(threshold)}毫秒",
                         ids.sum(),m,*values])
    return rows


def failures():
    """Retrospective, with no use in selection or updates. Indices are zero based."""
    result = []
    for j in range(0,len(TEST),8):
        file = ROOT/f"test/{j:03}.json"
        d,obs = prev.read(file),load_counts(file)
        index = {tuple(v):i for i,v in enumerate(d["unique"])}
        for arm,rows in d["rows"].items():
            kind = arm.split("-")[1]
            for i,r in enumerate(rows):
                if not r["f"] and r["area"]<10*r["n"]:
                    continue
                info = d["inputs"][i]
                t = d["paths"][arm][i]
                end = t["layers"][-1]
                h = index[r["seed"],end]
                stay = obs["residence"][h]
                k = int(np.argmax(stay))
                total = "停算" if r["f"] else r["area"]*1000/r["n"]
                head = [r["seed"],arm,total,("CPU "+str(k) if k<32 else "链路 "+str(k-32)),
                        100*stay[k]/r["area"]]
                if k>=32:
                    result.append(head+["—"]*9)
                    continue
                node,work = map(np.asarray,info["visible"][:2])
                elapsed = r["steps"][0]["report"]["time"]
                load = work[:,0]*obs["dispatch"][h,:,k]/(node[k,0]*30*elapsed)
                row = int(load.argmax())
                focus = dict(row=row,opportunity=0,mass=0.,offer=0,accept=0)
                replay(info,r["base"],t,2,kind,focus=focus)
                result.append(head+[row,load.sum(),load[row],unpack(r["base"])[row].sum(),
                             unpack(end)[row].sum(),focus["opportunity"],focus["mass"],
                             focus["offer"],focus["accept"]])
    return result


def shared_cpu_case():
    """Inspect the common failure across all four learned proposals, after evaluation."""
    result = []
    data = prev.read(ROOT/"test/064.json")
    obs = load_counts(ROOT/"test/064.npz")
    c = data["inputs"][7]
    assert c["seed"]==142792072
    node,work = map(np.asarray,c["visible"][:2])
    for arm in ARMS:
        t = data["paths"][arm][7]
        r = data["rows"][arm][7]
        h = data["unique"].index([c["seed"],t["layers"][-1]])
        for mat in (r["base"],t["layers"][-1]):
            x = unpack(mat)
            assert x[12:14,23].all() and x[12:14].sum()==2
        load = obs["dispatch"][h,:,23]*work[:,0]/(node[23,0]*30*7200)
        assert np.flatnonzero(load).tolist()==[12,13]
        def choices(row):
            return " / ".join(f"{100*st[2]:.2f}% ({st[3]})" for st in t["steps"]
                              if len(st)==5 and st[1]==row+1) or "无"
        result.append([arm,*[f"{v:.4f}" for v in load[12:14]],choices(12),choices(13)])
    return result


def main():
    meta,logs,probes,dev,test = verify()
    absolute,contrast,intervals,detail,reach = evaluation(test)
    rows,values,changes,periods,tr = [],[],[],[],[]
    draws = resample(len(DEV))
    for arm in ARMS:
        for k in STEPS:
            t = dev[arm,k]
            rows.append([arm,k,*metrics(t),np.mean((t.x[::2]!=t.x[1::2]).sum((1,2)))])
            values.append([arm,k,*probes[arm][k]])
        for start,end in PERIODS:
            changes.append([arm,f"{start}→{end}",*change(dev[arm,end],dev[arm,start])])
        for i in range(0,96,16):
            avg = np.mean(logs[arm][i:i+16],axis=0)
            tr.append([arm,f"{i+1}–{i+16}",*[f"{v:.5f}" for v in avg]])
    for tag in ("count","flow"):
        for start,end in PERIODS:
            pairs = [(dev[f"{m}-{tag}",end],dev[f"{m}-{tag}",start]) for m in SEEDS]
            periods.append([tag,f"{start}→{end}",*bootstrap(pairs,draws)])
    head = "停算 严重 低 完成 分摊 中位 在途 总副本 单份行 提议增 提议减 采纳增 采纳减"
    pair_head = "停算增 严重新增 严重消除 走满 胜负平 完成省 分摊省 普通 普通省 同图 数量差 单元差"
    ci_head = "分摊省 区间 普通省 区间 严重减少 区间"
    lines = [
        "# REBUILD142　增减提议与部署结果独立复算",
        "count 为数量组，flow 为流量组。均匀提议对应第 0 批。140 原方案另用其七参数起图。"
        "各编号使用相应的同一个冻结 GATv2。时延以毫秒计。严重含停算或分摊至少十秒。低指走满且低于一秒。"
        "完成与分摊分别按完成与到达请求数合并，中位数按场景轨迹计算，三者与在途均值均限走满。"
        "单份行为只有一份副本的阶段数。副本与操作数均按全部终图取平均。",
        "## 独立检验",
        table("方案 编号 "+head,absolute),
        "## 逐项配对",
        "左对右。时延节省为右减左，正值有利于左。严重统计全部场景。胜负平看双方走满的分摊。"
        "普通指双方均走满且分摊都低于一秒。数量差为逐行数量差绝对值之和，单元差为矩阵不同单元数，均按图平均。",
        table("方案 对照 编号 "+pair_head,contrast),
        "两编号在同一场景内保留，按场景重抽 10000 次，逐项 95% 区间不含重训方差。严重减少以百分点计。",
        table("方案 对照 "+ci_head,intervals),
        "## 同一子集补充比较",
        "同时约束全部十种方法及编号，按到达请求合并。子集由结果定义，仅供诊断。",
        table("筛选 场景 编号 "+" ".join(LABEL.values()),common(test)),
        "## 初始单副本阶段",
        "同一场景同一阶段每列最多计一次。可行、提议、采纳按沿途至少发生过一次统计。"
        "最终增配指起初单份而终图多份。新增单份指起初多份而终图单份。提议率以初始单份为分母，采纳率以提议为分母。",
        table("模型 初始单份 可行 提议 采纳 最终增配 新增单份 提议率% 采纳率%",reach),
        "## 独立检验全部严重失败的事后诊断",
        "按驻留时间积分选最大资源，驻留占比以全体请求已耗时间为分母。若为 CPU，列出该节点收到计算工作量最大的阶段。"
        "负载按送入工作量除以实际观察期内该节点总算力计算。节点、阶段和有向链路均从 0 编号。"
        "机会是该阶段在实际路径上可增配的数量步骤数，概率和为这些步骤中该阶段增配概率之和，并非至少一次提议的概率。"
        "提议与采纳只计该阶段的增配次数。固定数量方案无增配步骤。事后选出的最大阶段不一定是失败的单独原因。",
        table("场景 模型 分摊 资源 驻留占比% 阶段 总负载 阶段负载 初始份数 终图份数 机会 概率和 提议 采纳",failures()),
        "## 共同失败场景 142792072",
        "四组起图和终图的阶段 12、13 都只在节点 23 上。下表给出该节点分阶段送入负载和沿途增配提议的采纳概率。括号内 0 表示未采纳。各组共享抽样随机数。",
        table("模型 阶段12负载 阶段13负载 阶段12采纳概率 阶段13采纳概率",shared_cpu_case()),
        "## 开发场景曲线",
        "16 个场景各抽两次。抽样差为同场景两终图不同单元数的均值。",
        table("模型 批 "+head+" 抽样差",rows),
        "## 固定候选集合上的提议概率",
        "固定第 0 批实际访问的数量步骤。归一化熵是选择熵除以同一候选集合的最大熵，只有一个选项时跳过。"
        "其余列覆盖所有非空步骤。最大概率指各步最大值的均值。起点差、相邻差为总变差距离乘 100，"
        "即各选项概率差绝对值之和的一半再乘 100。同数量差为把同副本数且同方向的合法提议等分后与原分布的距离，"
        "可检验是否对数量与方向相同的阶段分配不同概率。单份增和全部增是对当前单份阶段增配与所有增配的总提议概率，逐步取平均。",
        table("模型 批 步数 归一化熵 最大概率% 起点差 相邻差 同数量差 单份增% 全部增%",values),
        "## 开发集配对",
        "后期相对前期。正节省表示后期更快。区间按场景成组重抽。",
        table("模型 批段 "+pair_head,changes),
        table("组别 批段 "+ci_head,periods),
        "## 每十六批训练记录",
        "回报差为同场景两路径之差的绝对值。梯度为裁剪前范数。移动计入之后改回的副本。"
        "最大概率与选择熵在实际访问的非空步骤内逐图取均值，再对图取均值。",
        table("模型 批段 回报 回报差 梯度 抽样差 提议增 提议减 采纳增 采纳减 移动 最大概率 熵比特",tr),
        "## 141 既有记录",
        "仅换址对照中，两个编号逐行数量一致而严重失败判断不同的全部场景。",
        table("场景 单份行 12401 12402",history()),
        "## 存档",
        f"运行提交 `{meta['sha']}`。仿真 {meta['calls']} 次，更新 {meta['updates']} 次，"
        f"前向 {meta['forwards']} 张图，主运行 {meta['seconds']:.2f} 秒。原始文件合并 SHA-256 为 `{meta['digest']}`。",
        "## 全部独立场景分摊时延",
        table("场景 编号 "+" ".join(LABEL.values()),detail)]
    (OUT/"EVIDENCE.md").write_text("\n\n".join(lines)+"\n",encoding="utf8")


if __name__=="__main__":
    main()
