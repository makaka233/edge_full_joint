"""REBUILD135 read-only audit and tables. Never runs the simulator or a policy."""
from pathlib import Path
from itertools import combinations
from math import log,log2
import sys

import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parent))
from report_rebuild132 import digest,matrix,d,summarize,severe,gap
from report_rebuild133 import table
from training import placement_pairs as mod
from training.placement_pairs import (ROOT, PRIOR, DEPTHS, TEST, PAIRS, archive, audit_path, unpack,
                                      check, pair_space, redirect, schedule, survey, software, sha,
                                      match, read, outcome, NEED)
from agents.deployment.hierarchy import ROW,TYPES,GROUPS

OUT = Path("research/REBUILD135")
TAGS = ["base","zero","1","5","31","blocked"]


def load():
    m = read(ROOT/"manifest.json")
    assert m["done"] and m["software"]==software() and m["entry"]==sha(Path(mod.__file__))
    assert m["prior"]==PRIOR and m["size"]<500_000_000 and m["seconds"]<1500
    base,zero = archive()
    old = read(ROOT/"checks.json")
    assert len(old)==36
    for x,y in zip(old,base+zero[:16:4]):
        assert all(y[k]==v for k,v in x.items() if k!="tag")
    ev = {"base":base,"zero":zero}
    objects = []
    ref = {}
    for i,seed in enumerate(TEST):
        obj = read(ROOT/f"space-{seed}.json")
        assert obj["base"]==base[i]["base"] and seed==obj["seed"]
        b,caps = unpack(obj["base"]),np.asarray(obj["caps"])
        records,blocks = survey(b,caps)
        assert records==obj["survey"] and len(blocks)==obj["blocked"]
        assert len(obj["traces"])==4
        for rep,tr in enumerate(obj["traces"]):
            audit_path(b,caps,seed,rep,tr)
            for j in DEPTHS:
                ref[(str(j),seed,rep)] = tr[j-1]["x"],tr[j-1]["lp"]
        assert len(obj["draws"])==4 and len(set(map(tuple,obj["draws"])))==4
        for j,(u,v,k) in enumerate(obj["draws"]):
            assert (u,v,k) in blocks
            x = b.copy()
            ids,opts,_ = pair_space(b,caps,u,v)
            redirect(x,u,v,ids,opts[k])
            check(x,b,caps)
            ref["blocked",seed,j] = mod.packed(x),-log(len(blocks)-j)
        objects.append(obj)
    for tag in TAGS[2:]:
        rows = ev[tag] = read(ROOT/f"{tag}.json")
        assert [(r["seed"],r["rep"]) for r in rows]==[(s,j) for s in TEST for j in range(4)]
        match(zero,rows)
        for j in range(4):
            match(base,rows[j::4])
        for r in rows:
            key = (tag,r["seed"],r["rep"])
            assert tag==r["tag"] and ref.pop(key)==(r["steps"][0]["packed"],r["steps"][0]["lp"])
    assert not ref and m["calls"]==548
    for rows in ev.values():
        for r in rows:
            z = outcome(r["steps"],1)
            assert (r["status"],r["n"],r["pending"],r["area"],r["f"])==(
                z.status,z.arrivals,z.pending,z.area,z.failure)
    files = list(ROOT.rglob("*.json"))
    return m,ev,objects,digest(ROOT,files)


def masks(records):
    one,two = [np.zeros((22,32),bool) for _ in range(2)]
    for (u,v),(_,_,single,possible) in zip(PAIRS,records):
        one[single,u] = one[single,v] = True
        two[possible,u] = two[possible,v] = True
    assert (one<=two).all()
    return one,two


def overview(objects):
    counts,detail,raw = [],[],[]
    for obj in objects:
        records = obj["survey"]
        one,two = masks(records)
        upper = (NEED[:,None,:]<=np.asarray(obj["caps"])).all(2)
        assert (two<=upper).all()
        row = [sum(n>1 for n,*_ in records),sum(len(s) for _,_,s,_ in records),
               sum(n-1 for n,*_ in records),sum(n-a for n,a,*_ in records),obj["blocked"],
               one.any(1).sum(),two.any(1).sum(),one.sum(),two.sum(),upper.sum()]
        counts.append(row)
        detail.append([obj["seed"],*row])
        raw.append((one,two,upper))
    v = np.asarray(counts)
    results = [[t,*fn(v,axis=0)] for t,fn in [("最小",np.min),("均值",np.mean),("最大",np.max)]]
    return results,detail,np.asarray(raw)


def certificate(obj,rep):
    """Constructive lower bound from the identity prefix or one observed prefix."""
    b = unpack(obj["base"])
    caps = np.asarray(obj["caps"])
    upper = (NEED[:,None,:]<=caps).all(2)
    x = b
    witness = np.zeros_like(b,bool)
    static = witness.copy()
    trace = obj["traces"][rep]
    lookup = dict(zip(PAIRS,obj["survey"]))
    out = []
    bits = 0.
    for j,layer in enumerate(schedule(obj["seed"],rep),1):
        for u,v in layer:
            n,_,_,p = lookup[u,v]
            static[p,u] = static[p,v] = True
            if j==1:
                bits += log2(n)
            ids,opts,_ = pair_space(x,caps,u,v)
            witness[ids,u] |= (opts!=b[ids,u]).any(0)
            witness[ids,v] |= (1-opts!=b[ids,v]).any(0)
        x = unpack(trace[j-1]["x"])
        assert ((x!=b)<=witness).all()
        if j in DEPTHS:
            reach = witness|static
            assert (reach<=upper).all()
            out.append([static.sum(),reach.sum(),reach.any(1).sum(),(x!=b).sum()/2,
                        int((x!=b).any(1).sum()),bits,-trace[j-1]["lp"]/log(2)])
    return out


def reachable(objects):
    allcert = np.array([certificate(obj,rep) for obj in objects for rep in range(4)])
    return [[j,*g.mean(0),g[:,1].min(),g[:,1].max()] for j,g in zip(DEPTHS,allcert.transpose(1,0,2))]


def movement(rows):
    changed = np.array([matrix(r)!=unpack(r["base"]) for r in rows])
    return [len(set(r["steps"][0]["packed"] for r in rows)),int(changed.any((1,2)).sum()),
            changed.any(2).sum(1).mean(),changed.sum((1,2)).mean()/2,
            100*changed[:,ROW!=0].sum()/changed.sum()]


def bytype(raw,ev):
    result = []
    for typ,group in zip(TYPES,GROUPS):
        aa = raw[:,:,list(group),:]
        p = [100*a.any(-1).mean() for a in aa.transpose(1,0,2,3)[:2]]
        for t in TAGS[1:]:
            changed = np.array([matrix(r)!=unpack(r["base"]) for r in ev[t]])
            p.append(100*changed[:,list(group)].any(2).mean())
        result.append([*typ,*p])
    return result


def stats(rows):
    s = summarize(rows)
    ages = [r["pending"] for r in rows if not r["f"]]
    return [len(rows),*(s[k] for k in ("risk","severe","good","median","q1","q3","mean","completed")),
            np.median(ages),max(ages)]


def low(r):
    return not r["f"] and d(r)<1000


def paired(a,b):
    if len(a)!=len(b):
        a = [r for r in a for _ in range(4)]
    match(a,b)
    good = [(x,y) for x,y in zip(a,b) if low(x) and low(y)]
    new = sum(not severe(x) and severe(y) for x,y in zip(a,b))
    fixed = sum(severe(x) and not severe(y) for x,y in zip(a,b))
    gains = [gap([(x,y) for x,y in good if x["seed"]==s]) for s in TEST]
    votes = "/".join(str(sum(v is not None and np.sign(v)==q for v in gains)) for q in (1,-1,0))
    g = np.array([d(x)-d(y) for x,y in good])
    return [len(good),new,fixed,gap(good),votes,int((g>0).sum()),int((g<0).sum()),
            np.median(abs(g)),np.max(g),-np.min(g)]


def spans(rows):
    groups = [rows[j:j+4] for j in range(0,len(rows),4)]
    cases = [[d(r) for r in g] for g in groups if all(map(low,g))]
    v = np.ptp(cases,axis=1)
    return [len(cases),np.median(v),np.max(v),sum(all(map(severe,g)) for g in groups)]


def earlier(r,obj):
    """A fixed one-pass row order has a unique possible prefix for a given target."""
    y = matrix(r)
    b = unpack(obj["base"])
    caps = np.asarray(obj["caps"])
    free = caps-b.T@NEED
    delta = (y.astype(int)-b)[:,:,None]*NEED[:,None,:]
    must_change = np.any(y!=b,axis=1)
    blocked = not np.any((delta<=free).all((1,2)) & must_change)
    order = np.random.default_rng([1341,r["seed"]]).permutation(22)
    stuck = bool((np.cumsum(delta[order],axis=0)>free).any())
    assert not blocked or stuck
    return blocked,stuck


def compare_support(ev,objects):
    common = [i for i,r in enumerate(ev["base"]) if low(r) and
              all(all(map(low,ev[t][i*4:i*4+4])) for t in TAGS[1:])]
    lines = []
    for t in TAGS[1:]:
        rows = ev[t]
        nofirst,stuck = np.array([earlier(r,objects[j//4]) for j,r in enumerate(rows)]).T
        if t=="blocked":
            assert nofirst.all()
        if t=="zero":
            assert not stuck.any()
        good = [(ev["base"][j//4],r) for j,r in enumerate(rows)
                if stuck[j] and low(r) and low(ev["base"][j//4])]
        z = [d(a)-d(b) for a,b in good]
        lines.append([t,sum(nofirst),sum(stuck),sum(a>0 for a in z),sum(a<0 for a in z),
                      np.median(np.abs(z)) if z else None,
                      spans(sum([rows[4*i:4*i+4] for i in common],[]))[1]])
    return lines,[TEST[i] for i in common]


def invariant(rows):
    result = []
    for r in rows:
        b = unpack(r["base"])
        x = matrix(r)
        if not np.array_equal(b.sum(0),x.sum(0)):
            continue
        assert not np.array_equal(x,b)
        result.append((r,np.array_equal(b.T@NEED,x.T@NEED)))
    return result


def swaps(ev):
    rows = []
    equal = invariant(ev["blocked"])
    for label,series in [("节点份数不变",equal),("份数和两项占用均不变",[(r,f) for r,f in equal if f])]:
        base = {r["seed"]:r for r in ev["base"]}
        values = [d(base[r["seed"]])-d(r) for r,_ in series if low(r) and low(base[r["seed"]])]
        rows.append([label,len(series),len(values),sum(q>0 for q in values),sum(q<0 for q in values),
                     np.median(np.abs(values)),max(values),-min(values)])
    return rows

def triple_cert(obj):
    """A restricted three-node counterexample, if present (other nodes fixed)."""
    b,caps = unpack(obj["base"]),np.array(obj["caps"])
    options = {p:rec[0] for p,rec in zip(PAIRS,obj["survey"])}
    for triple in combinations(range(32),3):
        if sum(options[e] for e in combinations(triple,2))>8:
            continue
        x,c = b[:,triple],caps[list(triple)]
        k = x.sum(1)
        ids = np.flatnonzero((k>0)&(k<3))
        # Enumerate assignments by placing each active stage on k distinct nodes.
        available = c-NEED[k==3].sum(0)
        ids = sorted(ids,key=lambda i:-NEED[i,0]-NEED[i,1])
        entries = []
        def visit(j,r,columns):
            if j==len(ids):
                entries.append(tuple(columns))
                return
            i = ids[j]
            for part in combinations(range(3),int(k[i])):
                if (r[list(part)]<NEED[i]).any():
                    continue
                left = r.copy()
                left[list(part)] -= NEED[i]
                nxt = list(columns)
                for v in part:
                    nxt[v] |= 1<<int(i)
                visit(j+1,left,nxt)
        visit(0,available,[0,0,0])
        # Entries are adjacent under a pair change iff one column agrees.
        start = tuple(sum(1<<int(i) for i in ids if x[i,v]) for v in range(3))
        seen = {start}
        assert start in entries
        while True:
            fields = list(map(set,zip(*seen)))
            nxt = {e for e in entries if any(z in a for z,a in zip(e,fields))}
            if len(seen)==len(nxt):
                break
            seen = nxt
        if len(entries)>len(seen):
            end = min((e for e in entries if e not in seen),
                      key=lambda e:sum(bin(u^v).count("1") for u,v in zip(e,start)))
            change = [(int(i),int(triple[v]),int(bool(end[v]&(1<<int(i))))) for i in ids
                      for v in range(3) if bool(start[v]&(1<<int(i)))!=bool(end[v]&(1<<int(i)))]
            return (obj["seed"],triple,len(entries),len(seen),change)

def triple_table(objects):
    for obj in objects:
        cert = triple_cert(obj)
        if cert:
            seed,triple,n,size,change = cert
            b = unpack(obj["base"])
            y = b.copy()
            for i,j,v in change:
                y[i,j] = v
            check(y,b,np.asarray(obj["caps"]))
            def rows(x,j):
                return "、".join(str(i+1) for i in np.where(x[:,j])[0])
            def pair(a):
                return "/".join(map(str,a))
            data = [[j+1,pair(obj["caps"][j]),rows(b,j),pair(b[:,j]@NEED),
                     rows(y,j),pair(y[:,j]@NEED)] for j in triple]
            ns = [obj["survey"][PAIRS.index(p)][0] for p in combinations(triple,2)]
            return (f"场景 {seed}。固定其他 29 个节点，三个节点上共 {n} 种合法配置。从起图通过区内两节点动作能到达 {size} 种。"
                    f"三个节点对从起图出发各有 {ns} 种分配（含原配置）。阶段行号和节点号均从 1 起。仅验证组合可行性，没有追加仿真。\n\n"+
                    table("节点 RAM/SSD配额 起图阶段 起图占用 另一合法配置阶段 另一占用",data))
    raise ValueError("counterexample absent")


def report():
    from plot_rebuild135 import plot
    m,ev,objects,h = load()
    plot(ROOT,ev,TAGS,TEST)
    overview_table,detail,raw = overview(objects)
    support,common = compare_support(ev,objects)
    counts = "可变节点对 单移图 联合图 单移不连通 严格受阻 单移行 联合行 单移格 联合格 静态上限"
    contrast = [(a,b) for a in ["base","zero"] for b in TAGS[2:]]+[("1","5"),("5","31")]
    timing = []
    for i,s in enumerate(TEST):
        group = []
        for t in TAGS:
            g = ev[t][i:i+1] if t=="base" else ev[t][i*4:i*4+4]
            group.append(" / ".join("停" if r["f"] else f"{d(r):.1f}" for r in g))
        timing.append([s,*group])
    parts = [
        "# REBUILD135　联合分配可达性与首期实测",
        f"运行提交 `{m['sha']}`。[协议](PROTOCOL.md)与[核验脚本](../../tests/report_rebuild135.py)。"
        "base 为原起图。zero 为 134 已存逐行等概率对照。1、5、31 是相同随机轨迹的轮数。blocked 为固定另外 30 个节点的严格受阻对照。",
        "## 从原图只操作一个节点对",
        "每图 496 对。单移指一次只改变一个阶段的位置，联合指允许该对所有独占阶段一起分配。图数均排除起图。"
        "单移不连通指固定其余 30 个节点，在同一对内任意次数合法单阶段移动也到不了的目标数。"
        "严格受阻还要求所有拟改行从起图均无法先单独移动到对方节点。行和格为所有节点对的并集。"
        "格指能够从 0 变 1 或从 1 变 0 的二进制位置。静态上限只排除单阶段放不下的格，不保证余下格都能变。",
        table("统计 "+counts,overview_table),
        "## 固定配对计划下的可达下界",
        "每行汇总 128 条轨迹。原图前缀指先原样保留至任一层、只改其中一对、后续各层保留。"
        "加入实际前缀后，还允许先沿本条抽样轨迹走到相应层再更换该对分配，其他节点对及后续保持。"
        "按位置取并集，是单格可达数的构造下界。每一格允许使用不同的轨迹分支，不能同时任意指定所有格。"
        "首轮图数对数等于各对选择数取以 2 为底的对数之和。路径信息量是负的累计路径对数概率转换为比特，不能当作终图数量对数。",
        table("轮数 原图前缀格 加入实际前缀格 可达行 实际移动份数 实际变动行 首轮图数对数 路径信息量 格下界最小 格下界最大",reachable(objects)),
        "## 实际抽样与资源类型",
        "非小阶段指需求不等于（2，4）的其余 16 行。移动一份会有两格改变。按全部图统计，不因风险停算排除动作。",
        table("条件 不同图数 异于起图 平均变动行 平均移动份数 非小阶段移动份数占比%",[[t,*movement(ev[t])] for t in TAGS[1:]]),
        "以下均为百分比。左两列按起图统计有至少一个可行目标的阶段比例，后五列按实际抽出的图统计位置与起图不同的阶段比例。分母为相应类型在所有图中的行次。",
        table("RAM SSD 单移可动 联合可动 zero 1轮 5轮 31轮 blocked",bytype(raw,ev)),
        "## 性能与风险",
        "单位毫秒。分摊为完成请求时延与在途请求已历时间之和除以到达数。严重含停算或走满且分摊至少十秒。低于一秒要求走满。"
        "分位数按图，均值按各自请求数合并。时延与在途均只看走满样本。",
        table("条件 张数 停算 严重 低于一秒 中位 Q1 Q3 分摊均值 完成均值 在途中位 在途最大",[[t,*stats(ev[t])] for t in TAGS]),
        "差取左减右，正数表示右侧更快。严重的新增及消除看全部样本。其他列只看双方都低于一秒的对齐样本，差按请求数合并。"
        "场景内先合并符合项，再统计右侧胜负平。左右按场景及重复编号对齐，起图仅一次，重复引用不增加独立场景数。"
        "不同抽样方法的相同重复号不代表相同随机动作。",
        table("左 右 低于一秒对数 新增严重 消除严重 合并差 场景胜/负/平 更快 更慢 绝对差中位 最大改善 最大恶化",
              [[a,b,*paired(ev[a],ev[b])] for a,b in contrast]),
        "按场景四次抽样的最大时延减最小时延，仅对四次都低于一秒的场景汇总极差。最后一列为四次全部严重的场景数。",
        table("条件 四次低于一秒 极差中位 最大极差 四次严重",[[t,*spans(ev[t])] for t in TAGS[1:]]),
        "## 补充检查　新图能否由 134 原行序生成",
        "若逐行只能定址一次，则目标确定后，每个前缀都唯一。把已处理行替换成目标行、未处理行保留原位，"
        "任一前缀超容量就不可达。没有超容量时每步选择都有正概率。无首步指所有不同于起图的行都不能首先单独变到目标，"
        "故任意逐行顺序均无法一次完成。旧顺序不可达包括无首步，使用 134 的原场景行序。"
        "更快、更慢、绝对差中位只比较旧顺序不可达且与起图均低于一秒的样本。"
        "最后一列用所有条件及起图均低于一秒的同一批场景，列各组四次分摊时延极差的中位数。"
        "这些补充分析在查看结果后确定，不用于选图。",
        table("条件 无首步 旧顺序不可达 更快 更慢 绝对差中位 共同场景极差中位",support),
        f"共同场景 {len(common)} 个，编号为 "+ "、".join(map(str,common))+"。",
        "## 补充检查　公共节点打分不能区分的单对替换",
        "只看受阻对照，相对起图既保持每行数量，又保持各节点副本总数的图。进一步检查两个节点 RAM、SSD 占用也逐项相同的子集。"
        "在相同决策输入下，阶段项加节点项的总打分对这些替换与原分配相等。按起图与目标均低于一秒的子集统计时延，未增加仿真。",
        table("条件 图数 可比对 更快 更慢 绝对差中位 最大改善 最大恶化",swaps(ev)),
        "## 三节点局部反例",
        "补充数学核查。在已存起图中按场景及节点编号顺序，对三对起始选择数合计不超过 8 的三节点子集穷举合法配置。"
        "两个不同配置只要有一列完全相同，就可通过另两列的联合动作相互到达。沿这一关系搜索起图所在连通分量，列首个有反例的子集。"
        "未对允许其余节点中转的全局情况作不可达判断。",triple_table(objects),
        "## 分场景的选择数量",table("场景 "+counts,detail),
        "## 分场景的时延",table("场景 base zero 1轮 5轮 31轮 blocked",timing),
        "## 核验",
        f"实际推进 {m['calls']} 次，含 36 次复核。用时 {m['seconds']:.2f} 秒，末次清单记录 {m['size']} 字节。"
        f"小例两对节点分别有 {m['small'][0]} 和 {m['small'][1]} 种选择。引擎 SHA-256 `{m['software']['engine']}`。",
        f"上轮归档摘要 `{PRIOR}`。本轮 `runs/results/REBUILD135/` 的 JSON 按相对路径排序，每行正斜杠相对路径、空格、文件 SHA-256、LF，合并 SHA-256 `{h}`。"
    ]
    (OUT/"EVIDENCE.md").write_text("\n\n".join(parts)+"\n",encoding="utf8")
    print(h)


if __name__=="__main__":
    report()
