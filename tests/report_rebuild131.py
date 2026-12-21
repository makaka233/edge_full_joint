"""Offline verification of REBUILD131. No inference, simulator or model updates."""
from collections import Counter
from hashlib import sha256
from itertools import combinations
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from training.placement_reliability import (ROOT, OLD, SEEDS, MODELS, VERSIONS, REPS, CUTS,
                                            read, sha, software, summarize)
from training.deployment_feedback import outcome
from agents.deployment.hierarchy import NEED

OUT = Path("research/REBUILD131")
KEYS = ("0D","0X","24D","24X")


def digest(files):
    return sha256("".join(f"{p.name} {sha(p)}\n" for p in sorted(files)).encode()).hexdigest()


def verify_action(row,caps):
    x = np.unpackbits(np.frombuffer(bytes.fromhex(row["x"]),np.uint8)).reshape(22,32)
    assert x.any(1).all() and (x.T@NEED<=caps).all()
    assert len(row["layers"])==5 and abs(sum(row["layers"])-row["lp"])<1e-8
    assert row["lp"]<=1e-9 and 0<=row["error"]<1e-8


def verify(log):
    seed = log["seed"]
    bg,bounds = log["background"],log["boundaries"]
    assert log["model"]==12401+(seed+1)%2 and 1<=len(bg)<=7
    assert all(s["packed"]==log["initial"]["x"] for s in bg)
    z = outcome(bg,7)
    assert z.failure is not None
    assert len(bounds)==sum(j<len(bg) for j in CUTS)
    assert log["eligible"]==(len(bounds)==2)
    count = len(bg)+len(bounds)
    caps,flows,seen = None,{},{}
    for i,b in enumerate(bounds):
        j = b["j"]
        snap = b["snap"]
        assert j==CUTS[i] and snap["report"]==bg[j-1]["report"]
        assert snap["risk"]==bg[j-1]["risk"] and snap["valid"]==24
        with np.load(ROOT/f"visible-{seed}-{j}.npz",allow_pickle=False) as f:
            o,frame = f["obs"],f["frame"]
        assert sha256(o.tobytes()+frame.tobytes()).hexdigest()==snap["visible"]
        assert np.packbits(o[6144:6848].astype(np.uint8)).tobytes().hex()==log["initial"]["x"]
        if caps is None:
            caps = frame[32:96].reshape(2,32).T
            verify_action(log["initial"],caps)
        np.testing.assert_array_equal(caps,frame[32:96].reshape(2,32).T)
        hold = summarize(bg[j],snap)
        flows[i,hold["time"]] = hold["n"],hold["fingerprint"]
        seen[i,log["initial"]["x"]] = hold
    if not log["eligible"]:
        assert not log["arms"]
        return count
    assert set(log["arms"])=={f"{m}-{v}" for m in MODELS for v in VERSIONS}
    for groups in log["arms"].values():
        assert len(groups)==2 and all(len(g)==len(REPS) for g in groups)
        for src,g in enumerate(groups):
            for row in g:
                verify_action(row,caps)
                for i,field in ((src,"own"),(1-src,"away")):
                    y = row[field]
                    r = bounds[i]["snap"]["report"]
                    assert y["reason"] in (0,1,2,3) and (y["d"] is None)==bool(y["reason"])
                    assert CUTS[i]*7200<y["time"]<=(CUTS[i]+1)*7200
                    if not y["reason"]:
                        assert y["time"]==(CUTS[i]+1)*7200 and y["d"]==y["area"]/y["n"]
                    assert min(y["area"],y["age"],y["delay"],y["pending"],y["completed"])>=0
                    assert y["pending"]+y["completed"]==r["pending"]+y["n"]
                    np.testing.assert_allclose(y["area"],y["delay"]+y["age"]-r["age"],rtol=1e-7,atol=1e-4)
                    assert seen.setdefault((i,row["x"]),y)==y
                    pair = y["n"],y["fingerprint"]
                    assert flows.setdefault((i,y["time"]),pair)==pair
                    count += 1
    return count


def load():
    m = read(ROOT/"manifest.json")
    assert m["done"] and m["software"]==software()
    assert m["entry"]==sha(Path("training/placement_reliability.py"))
    assert m["seconds"]<1800 and m["size"]<500000000
    assert len(m["checks"])==len(m["weights"])==4
    for path,h in m["weights"].items():
        assert sha(OLD/path)==h and h in Path("research/REBUILD128/EVIDENCE.md").read_text(encoding="utf8")
    for model,v,s in m["checks"]:
        ref = read(OLD/str(model)/f"eval-{v:03}.json")["rows"][0]["steps"][0]
        assert s=={k:a for k,a in ref.items() if k!="exogenous"}
    logs = [read(ROOT/f"{seed}.json") for seed in SEEDS]
    assert [x["seed"] for x in logs]==list(SEEDS)
    assert 4+sum(verify(x) for x in logs)==m["calls"]<=1172
    assert sum(x["eligible"] for x in logs)==m["eligible"]
    assert 20+32*m["eligible"]==m["forwards"]<=540
    return logs,m,digest([*ROOT.glob("*.json"),*ROOT.glob("*.npz")])


def align(logs,model):
    """Index the two sources by destination. The same random replicate follows both."""
    result = []
    for log in logs:
        if not log["eligible"]:
            continue
        for i,b in enumerate(log["boundaries"]):
            for rep in range(len(REPS)):
                row = dict(seed=log["seed"],i=i,rep=rep+1,start=b["snap"]["report"]["age"])
                for v in VERSIONS:
                    g = log["arms"][f"{model}-{v}"]
                    row[f"{v}D"] = g[i][rep]["own"]
                    row[f"{v}X"] = g[1-i][rep]["away"]
                    row[f"{v}same"] = g[i][rep]["x"]==g[1-i][rep]["x"]
                result.append(row)
    return result


def severe(y):
    return bool(y["reason"]) or y["d"]>=10


def common(row,keys,limit=None):
    if any(row[k]["reason"] for k in keys):
        return False
    return limit is None or max([row["start"]]+[row[k]["age"] for k in keys])<limit


def mean(rows,k,completed=False):
    assert all(not r[k]["reason"] for r in rows)
    a,n = ("delay","completed") if completed else ("area","n")
    return 1000*sum(r[k][a] for r in rows)/sum(r[k][n] for r in rows) if rows else None


def decompose(rows):
    if not rows:
        return [None]*5
    a,b,c,d = (mean(rows,k) for k in KEYS)
    quality = (a+b-c-d)/2
    change = ((d-c)-(b-a))/2
    np.testing.assert_allclose(quality+change,a-c,atol=1e-7)
    return [a-c,quality,(b-a)/2,(d-c)/2,change]


def fmt(x):
    return "—" if x is None else f"{x:.2f}"


def table(out,title,head,rows,note=""):
    out.extend(["## "+title,"",note,"","|"+head+"|","|"+"---|"*len(head.split("|"))])
    for row in rows:
        assert len(row)==len(head.split("|"))
        out.append("|"+"|".join(map(str,row))+"|")
    out.append("")


def comparisons(rows,a,b):
    """Positive difference means the second option is faster."""
    complete = [r for r in rows if common(r,(a,b))]
    def gain(g):
        return mean(g,a)-mean(g,b) if g else None
    seeds = sorted({r["seed"] for r in rows})
    votes,drop = [],[]
    for seed in seeds:
        group = [r for r in complete if r["seed"]==seed]
        if len(group)==8:
            votes.append(gain(group))
        rest = [r for r in complete if r["seed"]!=seed]
        if rest:
            drop.append(gain(rest))
    def events(fn):
        both = [(bool(fn(r[a])),bool(fn(r[b]))) for r in rows]
        return [both.count(pair) for pair in ((False,True),(True,False),(True,True))]
    gains = [1000*(r[a]["d"]-r[b]["d"]) for r in complete]
    return [*events(lambda y:y["reason"])[:2],*events(severe),len(complete),
            fmt(gain(complete)),fmt(np.median(gains) if gains else None),
            "/".join(str(sum(np.sign(x)==v for x in votes)) for v in (1,-1,0)),
            fmt(min(drop,default=None)),fmt(max(drop,default=None))]


def former(out):
    from report_rebuild127 import ROOT as prev, FAMILIES, verify as check
    h = digest([*prev.glob("*.npz"),*prev.glob("*.json")])
    assert h in Path("research/REBUILD127/EVIDENCE.md").read_text(encoding="utf8")
    data = [r for p in sorted(prev.glob("test-*.json")) for r in read(p)["records"]]
    assert len(data)==32
    for r in data:
        check(r,True)
    records = []
    for k in FAMILIES:
        pairs = [[q["own"] for q in g] for r in data if r["eligible"] for g in r["arms"][k]]
        assert len(pairs)==58 and all(not x["reason"] for g in pairs for x in g)
        records.append([k,len(pairs),sum(severe(a)!=severe(b) for a,b in pairs),
                        fmt(1000*np.median([abs(a["d"]-b["d"]) for a,b in pairs]))])
    table(out,"旧记录单独复核","127 版本|断点|仅一次严重|两次绝对差中位",records,
          f"原 127 检验集 32 个场景中 29 个可配对，每处只抽两次。不同训练方案，未合并。输入摘要 `{h}`。")


def main():
    logs,m,h = load()
    out = ["# REBUILD131　单次生成与状态匹配的配对证据","",
           f'运行提交 `{m["sha"]}`。[协议](PROTOCOL.md)和[离线程序](../../tests/report_rebuild131.py)。',
           "D 表示在实际执行断点生成，X 表示在同场景另一断点生成。数字 0、24 是训练批次。"
           "分摊为两小时内新增的已发生时延除以该期到达数，包含接手时在途工作的后续影响。"
           "完成均值按本期完成数合并，包含此前到达的请求。所有时延与差值均用毫秒。",""]
    background = []
    for l in logs:
        def boundary(i):
            if len(l["boundaries"])<=i:
                return "缺失"
            r = l["boundaries"][i]["snap"]["report"]
            return f'{r["pending"]} / {r["age"]:.2f}'
        background.append([l["seed"],l["model"],len(l["background"]),l["background"][-1]["risk"]["reason"],
                           boundary(0),boundary(1),"是" if l["eligible"] else "否"])
    table(out,"背景与缺失","场景|首装来源|推进|风险码|第3期末|第6期末|可配对",background,
          "断点两数分别是计分在途数、未完成请求已历时间和（请求·秒）。背景停算不归给其后的策略。")
    totals,cmp,filters,effects,variability,match,detail,fail,starts,tails = ([] for _ in range(10))
    signals,typical = [],[]
    for model in MODELS:
        rows = align(logs,model)
        low = [r for r in rows if r["start"]<7200 and common(r,KEYS)]
        for label,g in (("低起点",low),("四项均低于一秒",[r for r in low if max(r[k]["d"] for k in KEYS)<1])):
            typical.append([model,label,len(g),*[fmt(mean(g,k)) for k in KEYS],
                            sum(r["24D"]["d"]<r["0D"]["d"] for r in g),
                            sum(r["24D"]["d"]>r["0D"]["d"] for r in g)])
        for low in (True,False):
            group = [r for r in rows if (r["start"]<7200)==low]
            for k in KEYS:
                full = [r for r in group if common(r,[k])]
                ds = [r[k]["d"]*1000 for r in full]
                normal = [r for r in full if not severe(r[k])]
                starts.append([model,"低" if low else "高",k,len(group)//4,len(group),
                               len(group)-len(full),sum(severe(r[k]) for r in group),
                               sum(r[k]["age"]>=7200 for r in full),
                               fmt(mean(full,k)),fmt(np.median(ds) if ds else None),fmt(mean(normal,k))])
        for k in KEYS:
            full = [r for r in rows if common(r,[k])]
            ds = [1000*r[k]["d"] for r in full]
            totals.append([model,k,len(rows),len(rows)-len(full),sum(severe(r[k]) for r in rows),
                           sum(r[k]["age"]>=7200 for r in full),fmt(mean(full,k)),fmt(mean(full,k,True)),
                           fmt(np.median(ds) if ds else None),fmt(max(ds,default=None))])
        for a,b in (("0D","24D"),("0X","0D"),("24X","24D")):
            cmp.append([model,a,b,*comparisons(rows,a,b)])
            for limit in (7200,900):
                keep = [r for r in rows if common(r,[a,b],limit)]
                filters.append([model,a,b,limit,len(keep),fmt(mean(keep,a)),fmt(mean(keep,b)),
                                fmt(mean(keep,a)-mean(keep,b) if keep else None),
                                sum(x[a]["d"]>x[b]["d"] for x in keep),sum(x[a]["d"]<x[b]["d"] for x in keep)])
        for label,condition in (("走满",lambda x:common(x,KEYS)),
                                ("7200",lambda x:common(x,KEYS,7200)),
                                ("900",lambda x:common(x,KEYS,900)),
                                ("无严重",lambda x:all(not severe(x[k]) for k in KEYS))):
            keep = [r for r in rows if condition(r)]
            effects.append([model,label,len(keep),*map(fmt,decompose(keep))])
        for v in VERSIONS:
            k = f"{v}D"
            diffs,spans,counts,unique = [],[],Counter(),[]
            pairs,flip,right,wrong = 0,0,0,0
            low = [r for r in rows if r["start"]<7200]
            full = [r for r in low if not r[k]["reason"]]
            bad = [r for r in full if severe(r[k])]
            all_area = sum(r[k]["area"] for r in full)
            shares = [sum(r[k]["area"] for r in g)/all_area*100 if all_area else None
                      for g in (bad,sorted(full,key=lambda r:r[k]["area"])[-1:])]
            hits = Counter((r["seed"],r["i"]) for r in low if severe(r[k]))
            gaps = []
            uninformative = 0
            for seed,i in sorted({(r["seed"],r["i"]) for r in low}):
                four = [r[k] for r in low if (r["seed"],r["i"])==(seed,i)]
                assert len(four)==4
                if all(not y["reason"] and y["d"]<1 for y in four):
                    uninformative += 1
                    gaps.append(np.ptp([1000*y["d"] for y in four]))
            signals.append([model,v,len(low)//4,uninformative,
                            fmt(np.median(gaps) if gaps else None),fmt(max(gaps,default=None))])
            tails.append([model,v,len(low)//4,len(hits),sum(0<n<4 for n in hits.values()),
                          len(low)-len(full),len(bad),sum(common(r,[k],7200) for r in bad),*map(fmt,shares)])
            for l in logs:
                if not l["eligible"]:
                    continue
                groups = l["arms"][f"{model}-{v}"]
                for i,g in enumerate(groups):
                    unique.append(len({x["x"] for x in g}))
                    counts[sum(severe(x["own"]) for x in g)] += 1
                    d = [1000*x["own"]["d"] for x in g if not x["own"]["reason"]]
                    if len(d)==4:
                        spans.append(np.ptp(d))
                    diffs.extend(abs(x-y) for x,y in combinations(d,2))
                    for rep,x in enumerate(g,1):
                        y = x["own"]
                        if severe(y):
                            fail.append([l["seed"],model,v,CUTS[i],rep,y["reason"],
                                         fmt(None if y["reason"] else y["d"]*1000),
                                         fmt(1000*y["delay"]/y["completed"] if not y["reason"] and y["completed"] else None),
                                         l["boundaries"][i]["snap"]["report"]["pending"],y["pending"],fmt(y["age"])])
                for x,y in zip(*groups):
                    if any(z[t]["reason"] for z in (x,y) for t in ("own","away")):
                        continue
                    pairs += 1
                    early = y["away"]["d"]-x["own"]["d"]
                    late = x["away"]["d"]-y["own"]["d"]
                    flip += int(early*late>0)
                    right += int(early>0 and late>0)
                    wrong += int(early<0 and late<0)
            variability.append([model,v,len(unique),sum(n==4 for n in unique),*[counts[i] for i in range(5)],
                                fmt(np.median(diffs) if diffs else None),len(spans),
                                fmt(np.median(spans) if spans else None)])
            match.append([model,v,len(rows)//2,sum(r[f"{v}same"] for r in rows)//2,pairs,flip,right,wrong])
        for l in logs:
            if not l["eligible"]:
                continue
            for i in range(2):
                g = [x for x in rows if x["seed"]==l["seed"] and x["i"]==i]
                def cell(k):
                    return " / ".join("停"+str(r[k]["reason"]) if r[k]["reason"] else fmt(1000*r[k]["d"]) for r in g)
                detail.append([l["seed"],model,CUTS[i],*map(cell,KEYS)])
    table(out,"单次抽样","组|版本|调用|停算|严重|走满末边界未过|分摊|完成均值|分摊中位|分摊最大",totals,
          "每个独立抽样单独记一次。严重为分摊至少 10 秒或停算，未过指末边界已历时间和至少 7200 请求·秒。每行时延只取该行走满项。")
    table(out,"训练与匹配","组|参照|比较|新增停|消失停|新增严重|消失严重|均严重|共同走满|合并差|单次差中位|场景胜/负/平|剔一最小|剔一最大",cmp,
          "差为参照减比较，正值表示比较方更快。场景内八对均走满才计胜负。剔一为每次剔除整个场景再按请求合并。")
    table(out,"仅按接手状态分组（补充分析）","组|初始积压|版本|断点|调用|停算|严重|走满末边界未过|分摊|中位|非严重分摊",starts,
          "起点未完成请求已历时间和小于 7200 请求·秒记低，其他记高。分组不看后果。最后一列另按各自的实际结果剔除严重项，分母可能不同，只用于检查极端值影响。")
    table(out,"边界检查敏感性","组|参照|比较|上限|对数|参照|比较|合并差|单次胜|单次负",filters,
          "仅取双方走满且开始与两个终点均严格低于上限的项。不同对照可能使用不同样本。")
    table(out,"训练改善的分解","组|共同条件|项|训练总改善|两来源平均改善|初始匹配差额|末批匹配差额|匹配差额变化",effects,
          "按[协议](PROTOCOL.md)分解，前三种条件为四种执行共同走满及进一步限制边界。无严重是四项都未达到原 128 严重条件的事后敏感性检查。")
    table(out,"同一状态独立抽四次","组|批|断点|四图均不同|严重0次|1次|2次|3次|4次|绝对差中位|四次走满|极差中位",variability,
          "仅 D。绝对差取每个断点内所有走满的无序对再汇总，极差只在四次走满的断点计算。")
    table(out,"同随机数下改变状态","组|批|图对|图相同|四处走满|反转|两处都选对|两处都选反",match,
          "同一重复的两图在两处都走满才检验反转。两处均为本地生成图严格更快记选对，两处均为交换图严格更快记选反。")
    table(out,"低积压起点的极端结果（补充分析）","组|批|断点|曾严重|有严重也有非严重|停算|走满严重|末边界仍通过|严重占比 %|最大单次占比 %",tails,
          "只要求起点已历时间和低于 7200 请求·秒。前两列事件按断点，停算和走满严重按抽样次数。末两列的分母为所有从这些起点出发并走满的 D 样本的时延增量总和。")
    table(out,"全部本处生成的严重记录","场景|组|批|断点|抽样号|风险码|分摊|完成均值|起始在途|结束在途|末已历和",fail)
    table(out,"同一期反馈的区分能力（补充分析）","组|批|低积压断点|四次均低于一秒|四图极差中位|最大极差",signals,
          "沿用 128 训练中按期计数的条件。末两列只在四次都走满且分摊均低于一秒的断点计算。该计数只是训练反馈的一部分。")
    table(out,"低积压起点的共同样本（补充分析）","组|条件|项|0D|0X|24D|24X|24D 胜 0D|24D 负 0D",typical,
          "低起点且四项均走满。第二行另要求同一重复在训练前后、对应和交换执行都低于一秒，事后观察达标内部的差异，不代表完整策略收益。")
    table(out,"各断点四次结果","场景|组|断点|0D|0X|24D|24X",detail,
          "按实际执行断点对齐，格内依次为四次抽样。停算只列风险码。")
    former(out)
    out.extend(["## 审计","",
        f'新场景 {len(logs)} 个，可交叉 {m["eligible"]} 个。推进 {m["calls"]} 次，单图前向 {m["forwards"]} 次。'
        f'清单记录 {m["seconds"]:.1f} 秒、{m["size"]} 字节。引擎 SHA-256 `{m["software"]["engine"]}`。',"",
        f'本轮 JSON 和 NPZ 以文件名排序，逐行拼接文件名、空格、SHA-256、LF 后的 SHA-256 为 `{h}`。'])
    (OUT/"EVIDENCE.md").write_bytes(("\n".join(out)+"\n").encode("utf8"))


if __name__=="__main__":
    if not __debug__:
        raise RuntimeError("assertions required")
    main()
