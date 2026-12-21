"""Rebuild all tables for REBUILD130. Reads completed files only, no simulator calls."""
from collections import Counter
from hashlib import sha256
from itertools import combinations
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from training.capacity_study import (ROOT, ENGINE, SEEDS, NAMES, RATES, checks,
                                     original, read, sha, unpack, verify_source)
from training.deployment_feedback import outcome

OUT = Path("research/REBUILD130")
ARMS = (2,1,0)


def table(out,headers,rows):
    out.extend(["", "|"+"|".join(headers)+"|", "|"+"---|"*len(headers)])
    for row in rows:
        assert len(row)==len(headers)
        out.append("|"+"|".join(map(str,row))+"|")
    out.append("")


def ms(v):
    return "—" if v is None else f"{v:.2f}"


def pct(v):
    return "—" if v is None else f"{100*v:.1f}%"


def rate(s):
    return RATES[s]


def valid(rows,n):
    return len(rows)>=n and not rows[n-1]["risk"]["reason"]


def clear(rows,n,age=7200):
    return valid(rows,n) and max(s["report"]["age"] for s in rows[:n])<age


def measured(rows,n,start=0):
    """Time increment per arrival, in ms, including inherited requests."""
    if not valid(rows,n):
        return None
    s = rows[n-1]
    a,njobs = s["risk"]["area"],s["report"]["arrived"]
    if start:
        prev = rows[start-1]
        a -= prev["risk"]["area"]
        njobs -= prev["report"]["arrived"]
    return 1000*a/njobs


def complete(s):
    return s["report"]["delay"]*1000/s["report"]["completed"]


def parts(s):
    return 1000*np.array(s["parts"])/s["report"]["completed"]


def service(s):
    """Only for times before background settlement. Radio cancels in paired differences."""
    r = s["report"]
    assert r["time"]<=168*7200 and not s["risk"]["reason"]
    cpu,link = sum(s["busy"][:32]),sum(s["busy"][32:])
    return 1000*np.array([cpu,link,s["risk"]["area"]-cpu-link])/r["arrived"]


def service_gap(fast,slow):
    assert fast["fingerprint"]==slow["fingerprint"]
    assert fast["report"]["arrived"]==slow["report"]["arrived"]
    assert fast["report"]["time"]==slow["report"]["time"]
    return service(slow)-service(fast)


def common_paths():
    return {(seed,k,name):ROOT/f"{seed}-{name}-{k}.json"
            for seed in SEEDS for k in ARMS for name in NAMES}


def first_run():
    """Inventory only the saved prefixes of the initial run. Never infer settlement."""
    m = read(ROOT/"manifest.json")
    files = sorted(ROOT.glob("*.json"))
    raw = "".join(f"{p.name} {sha(p)}\n" for p in files)
    digest = sha256(raw.encode()).hexdigest()
    assert digest=="a185b6d961a21a3505c22172f194a612c6cbd30bf6cd8e967e770dc72495430f"
    assert not m["done"] and m["engine"]==sha(ENGINE) and m["source"]==verify_source()
    runs = {key:read(p) for key,p in common_paths().items() if p.exists()}
    assert len(runs)==185 and sum(map(len,runs.values()))==2033
    frames,streams = {},{}
    for (seed,k,n),r in runs.items():
        z = outcome(r,168 if n in ("A","B") else 3)
        if n not in ("A","B"):
            assert z.status in ("risk","window")
        for i,s in enumerate(r):
            checks(s,k,i)
            assert frames.setdefault((seed,i),s["frame"])==s["frame"]
            if not s["risk"]["reason"]:
                assert streams.setdefault((seed,i),s["streams"])==s["streams"]
    return runs,digest


def original_distribution(runs,out):
    out.extend(["## 初次运行的共同样本","",
                "每场景每档均有 P 和 R 合计 14 张图，全部计入分母。以下不含 A、B，避免把暂缺记录当失败。"
                "时延为通过所有边界检查的图在六小时的分摊毫秒。相邻两列同向指该集合中两两比较，第一期与合并的第二、三期排序同向的图对数量。"])
    rows,detail = [],[]
    for seed in SEEDS:
        for k in ARMS:
            group = {n:runs[seed,k,n] for n in NAMES[2:]}
            full = [r for r in group.values() if valid(r,3)]
            keep = sorted((measured(r,3),n) for n,r in group.items() if clear(r,3))
            vals = [v for v,n in keep]
            a,q1,med,q3,b = np.percentile(vals,[0,25,50,75,100])
            direct = [(measured(group[i],1)-measured(group[j],1))*(measured(group[i],3,1)-measured(group[j],3,1))
                      for (_,i),(_,j) in combinations(keep,2)]
            rows.append([str(seed)[-3:],rate(k),len(full),len(keep),sum(clear(r,3,900) for r in full),
                         *map(ms,[a,q1,med,q3,b]),f"{sum(x>0 for x in direct)}/{len(direct)}"])
            fast,slow = keep[0][1],keep[-1][1]
            x,y = group[fast][2],group[slow][2]
            delta = service_gap(x,y)
            np.testing.assert_allclose(delta.sum(),b-a,atol=1e-4)
            detail.append([str(seed)[-3:],rate(k),fast,slow,ms(b-a),*map(ms,delta),*map(ms,parts(y)-parts(x))])
    table(out,["场景","请求/s","走满","7200","900","最小","Q1","中位","Q3","最大","同向/图对"],rows)
    out.append("慢减快，口径同正文。无线、首段有线、阶段间有线、CPU 驻留为另一套完成时延分项。")
    table(out,["场景","请求/s","快","慢","分摊差","CPU 服务","有线服务","竞争","无线","首段有线","阶段间有线","CPU 驻留"],detail)


def load():
    saved,first_digest = first_run()
    rec = ROOT/"recovery"
    probe = read(rec/"probe/manifest.json")
    fixed = rec/"verified"
    m = read(fixed/"manifest.json")
    assert probe["first"]==first_digest==m["first"] and probe["done"] and probe["matched"]==168
    assert probe["engine"]==sha(ENGINE) and probe["native"]=="121 wrong request metadata"
    assert probe["calls"]==169 and m["probe"]==sha(rec/"probe/manifest.json")
    assert m["done"] and m["source"]==verify_source() and m["engine"]==sha(rec/"tail.dll")
    assert m["finished"]==23 and m["recovery_elapsed"]<85*60 and m["size"]<800000000
    assert len(m["terminal"])==23 and m["charged_upper"]==2320+169+m["calls"]<=6600
    assert read(rec/"probe/128790302-B-1.json")==saved[128790302,1,"B"]
    graphs = read(ROOT/"graphs.json")
    paths = common_paths()
    runs,frames,streams = {},{},{}
    replayed = 0
    for (seed,k,name),p in paths.items():
        prior = saved.get((seed,k,name),[])
        restart = name in ("A","B") and (not prior or outcome(prior,168).status=="interrupted")
        assert (p.name in m["terminal"])==restart
        if restart:
            p = fixed/p.name
            paths[seed,k,name] = p
        rows = read(p)
        if restart:
            assert rows[:len(prior)]==prior
            replayed += len(prior)
            entry = m["terminal"][p.name]
            assert entry["prefix"]==len(prior) and entry["calls"]==len(rows)
            assert entry["status"]==outcome(rows,168).status
            cnt,t,at,period,frame,available = entry["tail"]
            if cnt:
                assert t>=at>=168*7200 and int(at/7200)==period and frame==167 and available==168
            if (seed,k,name)==(128790302,1,"B"):
                assert cnt and t==probe["at"]["time"]
        runs[seed,k,name] = rows
        long = name in ("A","B")
        assert 1<=len(rows)<=(171 if long else 3)
        z = outcome(rows,168 if long else 3)
        assert z.failure is not None or len(rows)==171
        if long:
            old = original(seed,name,k)
            assert graphs[str(seed)][name]==old["packed"]
            assert all(rows[0][a]==v for a,v in old.items() if a!="packed")
        for j,s in enumerate(rows):
            checks(s,k,j)
            assert frames.setdefault((seed,j),s["frame"])==s["frame"]
            if j<168 and not s["risk"]["reason"]:
                assert streams.setdefault((seed,j),s["streams"])==s["streams"]
            if j>=168:
                assert s["counts"]==rows[167]["counts"] and s["fingerprint"]==rows[167]["fingerprint"]
    assert replayed==m["replayed"]==1464
    assert sum(v["calls"] for v in m["terminal"].values())==m["calls"]<=23*171
    assert sum(map(len,runs.values()))==m["calls"]+569<=4608
    for g in graphs.values():
        assert set(g)==set(NAMES) and len(set(g.values()))==16
        for j in range(1,8):
            a,b = unpack(g["A" if j%2 else "B"]),unpack(g[f"P{j}"])
            assert sorted(np.packbits(a.T,axis=1).tolist())==sorted(np.packbits(b.T,axis=1).tolist())
    files = [*paths.values(),ROOT/"manifest.json",ROOT/"graphs.json",fixed/"manifest.json",rec/"probe/manifest.json"]
    digest = sha256("".join(sorted(f"{p.relative_to(ROOT).as_posix()} {sha(p)}\n" for p in files)).encode()).hexdigest()
    return runs,graphs,m,digest


def distribution(out,runs):
    out.extend(["## 六小时分布","",
                "每个场景、每档 16 张图。走满列排除提前停算。其后两列继续按三个边界在途已历时间之和各自小于 7200 或 900 请求·秒筛选。"
                "走满中位与最慢包括所有走满图。后五列只对 7200 子集计算，每图取六小时已发生时延除以总到达数，单位毫秒。"])
    rows,groups,ordered,pairs,drivers,pressure=[],[],[],[],[],[]
    for seed in SEEDS:
        for k in ARMS:
            key = [str(seed)[-3:],rate(k)]
            allrows = {n:runs[seed,k,n] for n in NAMES}
            full = [measured(r,3) for r in allrows.values() if valid(r,3)]
            keep = {n:r for n,r in allrows.items() if clear(r,3)}
            names = sorted(keep,key=lambda n:measured(keep[n],3))
            values = [measured(keep[n],3) for n in names]
            tight = [v for n,v in zip(names,values) if clear(keep[n],3,900)]
            quant = np.percentile(values,[0,25,50,75,100]) if values else [None]*5
            rows.append([*key,len(full),len(values),len(tight),ms(np.median(full)) if full else "—",
                         ms(max(full,default=None)),*map(ms,quant)])
            ordered.append([*key,"、".join(f"{n} {v:.1f}" for n,v in zip(names,values)),
                            ms(min(tight,default=None)),ms(max(tight,default=None))])
            for group,subset in (("AB",NAMES[:2]),("P",NAMES[2:9]),("R",NAMES[9:])):
                vs = [measured(keep[n],3) for n in subset if n in keep]
                groups.append([*key,group,len(subset),sum(valid(allrows[n],3) for n in subset),
                               len(vs),ms(min(vs,default=None)),ms(np.median(vs)) if vs else "—",ms(max(vs,default=None))])
            if len(names)<2:
                continue
            pressure.append([*key,len(keep),max(r[2]["peak"] for r in keep.values()),
                             ms(max(s["report"]["age"] for r in keep.values() for s in r[:3])),
                             pct(max(max(r[2]["busy"][:32]) for r in keep.values())/21600),
                             pct(max(max(r[2]["busy"][32:]) for r in keep.values())/21600),
                             f'{max(abs(measured(r,3)-complete(r[2])) for r in keep.values()):.4f}'])
            fast,slow = keep[names[0]][2],keep[names[-1]][2]
            delta = service_gap(fast,slow)
            np.testing.assert_allclose(delta.sum(),values[-1]-values[0],atol=1e-5)
            drivers.append([*key,names[0],names[-1],ms(values[-1]-values[0]),*map(ms,delta),
                            *map(ms,parts(slow)-parts(fast))])
            # Non-overlapping periods: compare the first period with the next two.
            signs = [(measured(a,1)-measured(b,1))*(measured(a,3,1)-measured(b,3,1))
                     for a,b in combinations(keep.values(),2)]
            pairs.append([*key,len(signs),sum(v>0 for v in signs),sum(v<0 for v in signs),
                          pct(sum(v>0 for v in signs)/len(signs)),ms(quant[3]-quant[1]),
                          pct((quant[3]-quant[1])/quant[1]),pct((quant[4]-quant[0])/quant[0])])
    table(out,["场景","请求/s","走满","7200","900","走满中位","走满最慢","最小","Q1","中位","Q3","最大"],rows)
    out.extend(["### 按来源核对","", "场景省略前缀 128790。AB 为已有模型图，P 为配额相同组内的整列置换，R 为独立分层抽样。最后三列取 7200 子集。"])
    table(out,["场景","请求/s","来源","图","走满","7200","最小","中位","最大"],groups)
    out.extend(["### 排序与分散程度","",
                "7200 子集内全部无序图对。比较第一期与后两期合并的分摊快慢方向。平局不计入同向或反向，配对并不独立。"
                "四分位距为 Q3 减 Q1，相对值除以 Q1，极差相对值除以最小值。"])
    table(out,["场景","请求/s","图对","同向","反向","同向比例","四分位距","相对四分位距","相对极差"],pairs)
    out.extend(["### 物理分解","",
                "每个场景和档位取 7200 子集内分摊最小与最大的图，列出慢减快。第一套为全部到达的分摊差，等于 CPU 服务、有线服务和竞争额外驻留差之和。"
                "第二套为已完成请求平均时延的四项差，已包含竞争。两套不能相加。"])
    table(out,["场景","请求/s","快","慢","分摊差","CPU 服务","有线服务","竞争","无线","首段有线","阶段间有线","CPU 驻留"],drivers)
    out.extend(["### 每组完整排序","", "按 7200 子集中分摊毫秒数升序。最后两列收紧到 900 子集。"])
    table(out,["场景","请求/s","排序","收紧后最小","收紧后最大"],ordered)
    out.extend(["### 通过边界检查后的压力（补充分析）","",
                "各列分别在 7200 子集取最大值，可能来自不同图。峰值为同时在途数，边界已历和单位为请求·秒。"
                "忙碌占比按单资源六小时计算。末列比较分摊与仅计算已完成请求的平均时延，单位毫秒。"])
    table(out,["场景","请求/s","图","峰值","边界已历和","CPU 忙碌","链路忙碌","两口径绝对差"],pressure)


def controlled(out,runs):
    out.extend(["## 固定副本数与共址的对照（补充分析）","",
                "P1、P3、P5、P7 与 A 比，P2、P4、P6 与 B 比。只用双方均通过 7200 检查的配对。"
                "差值为置换图减来源图。中位数为差值绝对值的中位，快与慢列为置换图更快或更慢的次数。"
                "最后三列给绝对差最大的一对，CPU 和有线为服务时间，竞争为剩余差。"])
    records = []
    for seed in SEEDS:
        for k in ARMS:
            pairs = []
            for j in range(1,8):
                p,b = f"P{j}",("A" if j%2 else "B")
                source,x = runs[seed,k,b],runs[seed,k,p]
                if clear(source,3) and clear(x,3):
                    pairs.append((measured(x,3)-measured(source,3),p,b,service_gap(source[2],x[2])))
            if pairs:
                gap,p,b,delta = max(pairs,key=lambda a:abs(a[0]))
                vs = np.array([t[0] for t in pairs])
                records.append([str(seed)[-3:],rate(k),len(pairs),int(sum(vs<0)),int(sum(vs>0)),
                                ms(np.median(abs(vs))),p+"−"+b,ms(gap),*map(ms,delta)])
    table(out,["场景","请求/s","对","快","慢","中位绝对差","示例","分摊差","CPU","有线","竞争"],records)
    out.extend(["## 同图跨负载（补充分析）","",
                "只比较三档均通过 7200 检查的图，排除不同负载下样本组成变化。取同一场景内所有无序图对。"
                "方向一致为两档快慢排序同向，平局不计同向。四分位距按同一子集分摊毫秒计算。"])
    records = []
    for seed in SEEDS:
        names = [n for n in NAMES if all(clear(runs[seed,k,n],3) for k in ARMS)]
        if len(names)<2:
            continue
        x = np.array([[measured(runs[seed,k,n],3) for n in names] for k in ARMS])
        diffs = np.array([x[:,a]-x[:,b] for a,b in combinations(range(len(names)),2)])
        records.append([str(seed)[-3:],len(names),len(diffs),
                        *[ms(v) for v in np.diff(np.percentile(x,[25,75],axis=1),axis=0)[0]],
                        *[int((diffs[:,i]*diffs[:,j]>0).sum()) for i,j in ((0,1),(0,2),(1,2))]])
    table(out,["场景","图","对","50 距","80 距","基准距","50与80同向","50与基准同向","80与基准同向"],records)


def result(rows):
    return outcome(rows,168).status


def paired_days(a,b):
    """Paired age-area differences, including tail, weighted by actual arrivals."""
    za,zb = (outcome(r,168) for r in (a,b))
    assert za.status==zb.status=="settled"
    assert all(x["fingerprint"]==y["fingerprint"] and
               x["report"]["arrived"]==y["report"]["arrived"]
               for x,y in zip(a[:168],b[:168]))
    counts = np.diff([0]+[a[i]["report"]["arrived"] for i in range(11,168,12)])
    assert min(counts)>0 and sum(counts)==za.arrivals==zb.arrivals
    daily = (np.array(zb.increments)-za.increments).reshape(14,12).sum(1)
    np.testing.assert_allclose(daily.sum()/counts.sum(),zb.delay-za.delay,atol=1e-9)
    return daily,counts


def within_source(out,runs):
    out.extend(["## 不依靠分布两端的核对（补充分析）","",
                "仅用 P 图。分别在四张继承 A 的图和三张继承 B 的图之内配对，同场景每档最多九对。"
                "按所有双方均过 7200 的图对计算六小时绝对差，另按第一期实测快慢给两图排序，"
                "核对接下来四小时方向和差距。后续差以首期较慢图减首期较快图，负数即反转。"
                "同一图会被用多次。首期排序只用于事后核对，不作为智能体输入。"])
    records = []
    for seed in SEEDS:
        for k in ARMS:
            gaps,later = [],[]
            for start in (1,2):
                group = [runs[seed,k,f"P{i}"] for i in range(start,8,2)]
                for a,b in combinations([r for r in group if clear(r,3)],2):
                    gaps.append(abs(measured(b,3)-measured(a,3)))
                    sign = np.sign(measured(b,1)-measured(a,1))
                    later.append(sign*(measured(b,3,1)-measured(a,3,1)))
            if gaps:
                records.append([str(seed)[-3:],rate(k),len(gaps),
                                *map(ms,np.percentile(gaps,[25,50,75])),
                                sum(x>0 for x in later),ms(np.median(later))])
    table(out,["场景","请求/s","图对","绝对差 Q1","中位","Q3","后四小时同向","后四小时差中位"],records)


def two_weeks(out,runs):
    labels = dict(risk="停算",settled="结清",interrupted="预算截断")
    out.extend(["## 两周与自然结清","",
                "只追踪每个场景的 A、B。计分期包括触发风险的部分期。"
                "边界指走满的计分期末，未通过次数指在途已历时间之和达到 7200 请求·秒的次数。"
                "最大单期份额只在结清图计算，结清尾段并入第 168 期。"])
    traces,pairs,mechanism,risks=[],[],[],[]
    for seed in SEEDS:
        for k in ARMS:
            g = [runs[seed,k,n] for n in ("A","B")]
            key = [str(seed)[-3:],rate(k)]
            for name,rows in zip(("A","B"),g):
                z = outcome(rows,168)
                active = [s["report"] for s in rows[:168] if not s["risk"]["reason"]]
                age = [r["age"] for r in active]
                if z.reason:
                    first = next((j+1 for j,v in enumerate(age) if v>=7200),"—")
                    risks.append([*key,name,ms(measured(rows,3)),first,len(z.increments),
                                  f'{rows[-1]["risk"]["time"]:.3f}',z.reason,z.pending])
                traces.append([*key,name,labels[z.status],z.reason,len(z.increments),sum(a>=7200 for a in age),
                               sum(a>=900 for a in age),int(max(r["pending"] for r in active)),
                               f"{max(age):.1f}",z.pending,ms(1000*z.delay if z.delay is not None else None),
                               pct(max(z.increments)/z.area) if z.delay is not None else "—"])
            a,b = g
            if not all(result(rows)=="settled" for rows in g):
                continue
            def gap(end,start=0):
                return measured(b,end,start)-measured(a,end,start)
            final = complete(b[-1])-complete(a[-1])
            first = complete(a[-1])
            change = parts(b[-1])-parts(a[-1])
            np.testing.assert_allclose(change.sum(),final,atol=1e-4)
            contributions = service_gap(a[167],b[167])
            np.testing.assert_allclose(contributions.sum(),gap(168),atol=1e-4)
            periods = [gap(i,i-1) for i in range(1,169)]
            pairs.append([*key,"是" if all(clear(x,168) for x in g) else "否",
                          *map(ms,[gap(1),gap(3),gap(84),gap(168,84),final]),pct(final/first),
                          sum(v>0 for v in periods),ms(np.median(periods))])
            mechanism.append([*key,ms(final),*map(ms,change),ms(gap(168)),*map(ms,contributions)])
    table(out,["场景","请求/s","图","状态","风险码","计分期","未过7200","未过900","最大在途","最大已历和","结束在途","结清均值","最高单期份额"],traces)
    if risks:
        out.extend(["### 长程停算","", "首次未过指完整计分期末的已历和首次达到 7200 请求·秒。时刻从空系统起算。"])
        table(out,["场景","请求/s","图","六小时分摊","首次未过","停算期","触发秒","风险码","触发在途"],risks)
    out.extend(["### 共同结清的时间对照","",
                "每格为 B 减 A 的毫秒差，正值表示 A 更快。两个星期分开计算。末列按各期独立增量差取中位，未计尾段。相对差按 A 结清值归一。"])
    table(out,["场景","请求/s","均过7200","首期","首三期","第一周","第二周","最终","相对差","A 更快的期数","单期差中位"],pairs)
    out.extend(["### 严格配对的合并结果","",
                "双方均自然结清且所有计分边界均通过 7200 检查。各档内分别合并同一组计分请求的时延。"
                "降幅按 B 为分母。基准仅有一个场景，不能把三行的均值之差解释为改变负载的效果。"])
    merged = []
    for k in ARMS:
        seeds = [s for s in SEEDS if all(result(runs[s,k,x])=="settled" and clear(runs[s,k,x],168)
                                         for x in ("A","B"))]
        if not seeds:
            continue
        totals = [sum(runs[s,k,x][-1]["report"]["arrived"] for s in seeds) for x in ("A","B")]
        assert totals[0]==totals[1]
        a,b = [1000*sum(runs[s,k,x][-1]["report"]["delay"] for s in seeds)/totals[0]
               for x in ("A","B")]
        merged.append([rate(k),"、".join(str(s)[-3:] for s in seeds),totals[0],ms(a),ms(b),ms(b-a),pct(1-a/b)])
    table(out,["请求/s","场景","共同计分数","A","B","B 减 A","A 相对 B 降幅"],merged)
    out.extend(["### 共同结清的分项差","",
                "前五列时延为结清后全部计分任务的平均端到端时延及各部分差。后四列只截至第 168 期结束时，用于排除背景流对忙碌统计的影响。仍按 B 减 A。"])
    table(out,["场景","请求/s","最终","无线","首段有线","阶段间有线","CPU 驻留","168期分摊差","CPU 服务","有线服务","竞争"],mechanism)


def detail(out,runs):
    out.extend(["## 六小时分布两端的跨期和占用核对（补充分析）","",
                "对同一场景同档的 7200 子集，按六小时分摊取两端。下表分期值用每期已发生时延增量除以当期到达，单位毫秒。"
                "峰值是计分请求的最大同时在途数，最忙 CPU 和最忙链路为六小时内单资源最大忙碌时间占比，不代表尚未到达该资源的工作量。"])
    records = []
    by_day = []
    for seed in SEEDS:
        for k in ARMS:
            g = sorted((measured(runs[seed,k,n],3),n,runs[seed,k,n]) for n in NAMES if clear(runs[seed,k,n],3))
            if len(g)<2:
                continue
            for v,n,r in [g[0],g[-1]]:
                s = r[2]
                busy = np.array(s["busy"])/21600
                records.append([str(seed)[-3:],rate(k),n,*[ms(measured(r,i,i-1)) for i in (1,2,3)],
                                "/".join(str(t["report"]["pending"]) for t in r[:3]),s["peak"],
                                pct(max(busy[:32])),pct(max(busy[32:])),*map(ms,parts(s))])
    table(out,["场景","请求/s","图","第一期","第二期","第三期","各期末在途","峰值","最忙 CPU","最忙链路","无线","首段有线","阶段间有线","CPU 驻留"],records)
    out.extend(["## 长程极端时段（补充分析）","",
                "仅在两张图都结清时计算。逐个去掉一个计分日，计算其余 13 天的 B 减 A 平均差。"
                "最后一天包含结清尾段。完整 14 天也是外生计分集相同的配对。"
                "这是对已发生时间的敏感性分析，不是重启系统消除当天后续影响的反事实。"])
    records = []
    for seed in SEEDS:
        for k in ARMS:
            a,b = [runs[seed,k,n] for n in ("A","B")]
            if any(result(g)!="settled" for g in (a,b)):
                continue
            day,n = paired_days(a,b)
            by_day.append([str(seed)[-3:],rate(k),*map(ms,1000*day/n)])
            v = (day.sum()-day)*1000/(n.sum()-n)
            records.append([str(seed)[-3:],rate(k),n.sum(),f"{n.sum()/1209600:.3f}",
                            int((day>0).sum()),ms(day.sum()*1000/n.sum()),
                            ms(min(v)),ms(max(v))])
    table(out,["场景","请求/s","共同计分数","实际请求/s","A 更快天数","全部均值差","逐日剔除最小差","逐日剔除最大差"],records)
    out.append("按日计算 B 减 A 的已发生时延差除以当日到达数。正值为 A 当日更快。")
    table(out,["场景","请求/s",*[str(d) for d in range(1,15)]],by_day)


def appendix(out,runs,graphs):
    out.extend(["## 六小时逐图记录","",
                "格中为分摊毫秒、完成请求平均毫秒、最大边界在途数、最大边界在途已历时间和（请求·秒）。"
                "停算格依次列触发所在期、风险码、停止时在途数，1 是累计预算，2 是持续高在途，3 是同时发生。"
                "没有把风险分支填入完整样本。"])
    def cell(rows):
        if not valid(rows,3):
            return f'第{len(rows)}期停/{rows[-1]["risk"]["reason"]}/{rows[-1]["report"]["pending"]}'
        return (f'{ms(measured(rows,3))} / {ms(complete(rows[2]))} / '
                f'{max(s["report"]["pending"] for s in rows[:3])} / {max(s["report"]["age"] for s in rows[:3]):.2f}')
    for seed in SEEDS:
        out.append(f"### {seed}")
        table(out,["图","副本总数","50","80","122.25"],
              [[name,int(unpack(graphs[str(seed)][name]).sum()),*[cell(runs[seed,k,name]) for k in ARMS]]
               for name in NAMES])


def interim():
    g,digest = first_run()
    out = ["# REBUILD130　初次执行的独立核验","",
           "初次运行提交 `a6076cf7f491bfbdc5c487ae18ea820652d100ec`。初次留存的每档共同样本限定为 P 和 R。"
           "A 与 B 另列，不填补缺失分支。每个场景用种子末三位表示。单位为毫秒与请求数。",""]
    original_distribution(g,out)
    out.extend(["## 仅计算位置置换图","",
                "每档每场景七张 P 图，P1、P3、P5、P7 继承 A，P2、P4、P6 继承 B。各组内行副本数量及共址关系固定。"
                "两组分别取通过边界检查的最快和最慢图。极差不等于随机一次重排的期望收益。"])
    records = []
    for seed in SEEDS:
        for k in ARMS:
            for b,start in (("A",1),("B",2)):
                ps = [g[seed,k,f"P{i}"] for i in range(start,8,2)]
                vs = [measured(r,3) for r in ps if clear(r,3)]
                records.append([str(seed)[-3:],rate(k),b,len(ps),len(vs),
                                ms(min(vs,default=None)),ms(max(vs,default=None)),
                                ms(max(vs)-min(vs) if len(vs)>1 else None)])
    table(out,["场景","请求/s","来源","原数","通过7200","最小","最大","差"],records)
    out.extend(["## A 与 B 已留存的共同完整期","",
                "使用同一场景同一档两边都已保存、均无停算的最长共同前缀，不按时延选择前缀。"
                "单边提前停算时只比较触发前的整期。括号外为分摊毫秒，括号内依次为最大边界在途数、最大在途已历时间和（请求·秒）。"])
    paired = []
    for seed in SEEDS:
        for k in ARMS:
            if (seed,k,"A") not in g or (seed,k,"B") not in g:
                continue
            a,b = [g[seed,k,n] for n in "AB"]
            last = min(len(r)-int(bool(r[-1]["risk"]["reason"])) for r in (a,b))
            def fmt(r):
                reports = [s["report"] for s in r[:last]]
                return (f"{ms(measured(r,last))} ({max(t['pending'] for t in reports)}, "
                        f"{max(t['age'] for t in reports):.2f})")
            paired.append([str(seed)[-3:],rate(k),last,fmt(a),fmt(b),
                           sum(measured(a,i,i-1)<measured(b,i,i-1) for i in range(1,last+1))])
    table(out,["场景","请求/s","共同期数","A","B","A 更快期数"],paired)
    out.extend(["## 各长程分支留存范围","",
                "0 表示尚无保存的期，不能据此断言尚未启动。风险单列，未结清的记录不填两周完整均值。"])
    trace = []
    for seed in SEEDS:
        for k in ARMS:
            for n in "AB":
                r = g.get((seed,k,n),[])
                trace.append([str(seed)[-3:],rate(k),n,len(r),r[-1]["risk"]["reason"] if r else "—",
                              r[-1]["report"]["pending"] if r else "—"])
    table(out,["场景","请求/s","图","已存期数","风险码","结束在途"],trace)
    out.extend(["## 原始六小时数据","",
                "每格为分摊毫秒、已完成请求平均毫秒、三个边界最大在途及最大已历时间和。"
                "风险轨迹只给出停算期和风险码。"])
    def detail_cell(r):
        if not valid(r,3):
            return f'第{len(r)}期停算，码{r[-1]["risk"]["reason"]}'
        return (f'{ms(measured(r,3))} / {ms(complete(r[2]))} / {max(s["report"]["pending"] for s in r[:3])}'
                f' / {max(s["report"]["age"] for s in r[:3]):.2f}')
    for seed in SEEDS:
        out.append(f"### {seed}")
        table(out,["图","50","80","122.25"],
              [[n,*[detail_cell(g[seed,k,n]) if (seed,k,n) in g else "未留存" for k in ARMS]] for n in NAMES])
    out.append(f"首轮 187 个 JSON 合并 SHA-256 `{digest}`。文件名、空格、单文件 SHA-256、LF 组成每行，排序后拼接。")
    (OUT/"FIRST_RUN.md").write_bytes(("\n".join(out)+"\n").encode("utf8"))


def main():
    if not __debug__:
        raise RuntimeError("assertions required")
    runs,graphs,m,digest = load()
    out = ["# REBUILD130　固定部署的配对证据","",
           f'续跑提交 `{m["sha"]}`，见[事前协议](PROTOCOL.md)、[续跑约定](RECOVERY.md)与[离线脚本](../../tests/report_rebuild130.py)。'
           "场景标为种子末三位，单位为毫秒/请求或毫秒/到达。",""]
    distribution(out,runs)
    controlled(out,runs)
    within_source(out,runs)
    two_weeks(out,runs)
    detail(out,runs)
    appendix(out,runs,graphs)
    initial = read(ROOT/"manifest.json")
    proof = read(ROOT/"recovery/probe/manifest.json")
    out.extend(["## 核验","",
        f'初次执行 `{initial["sha"]}`，首批六个分支的分摊方差 {initial["variance"]:.8g} 平方秒。'
        f'原库诊断 `{proof["sha"]}`，第 169 次调用时在仿真第 {proof["at"]["time"]:.9f} 秒返回 `{proof["native"]}`。'
        f'复核首轮已存的 1464 期未完成分支前缀。共 {len(runs)} 条不同轨迹，去除重复重放后的有效推进 {sum(map(len,runs.values()))} 次。',"",
        f'初次执行按 2320 次上界计，原库诊断 169 次，隔离重放 {m["calls"]} 次，合计不超过 {m["charged_upper"]} 次。'
        f'从原库诊断开始至续跑结束 {m["recovery_elapsed"]:.1f} 秒，末次记录占用 {m["size"]} 字节。',"",
        f'- 129 输入合并 SHA-256 `{m["source"]}`。',
        f'- 129 引擎 SHA-256 `{proof["engine"]}`。',
        f'- 结清审计隔离引擎 SHA-256 `{m["engine"]}`。',
        f'- 三份清单、矩阵表、192 条最终记录的 196 个 JSON 合并 SHA-256 `{digest}`。每行相对路径（正斜杠）、空格、文件 SHA-256、LF，按行排序后拼接。'])
    (OUT/"EVIDENCE.md").write_bytes(("\n".join(out)+"\n").encode("utf8"))


if __name__=="__main__":
    if sys.argv[1:]==["--first-run"]:
        interim()
    else:
        main()
