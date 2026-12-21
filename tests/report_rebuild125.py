"""Regenerate the research evidence from saved trajectories. No simulation."""
from pathlib import Path
import sys
import json
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from training.adaptive_run import ROOT as root, BASE, quality, selection, periods
from training.agent_d_run import sha
from training.deployment_feedback import outcome


def read(p):
    return json.loads(p.read_bytes())


def table(header, data):
    emit("|" + header + "|")
    emit("|" + "---|"*(header.count("|")+1))
    for row in data:
        assert len(row) == header.count("|")+1
        emit("|" + "|".join(map(str, row)) + "|")
    emit("")


def fmt(x):
    return "—" if x is None else f"{x:.5f}"


def packed(s):
    return np.unpackbits(np.frombuffer(bytes.fromhex(s["packed"]),np.uint8)).reshape(22,32)


def both(x):
    return (x[:, :16].any(1) & x[:, 16:].any(1)).sum()


def success(row):
    return quality([row])["continuous"]


def metrics(rows):
    return list(quality(rows).values())


def summary(rows):
    good = [r for r in rows if not r["f"]]
    changes = [x["packed"] == y["packed"] for r in rows
               for x, y in zip(r["steps"], r["steps"][1:])]
    layouts = [packed(r["steps"][0]) for r in rows]
    return [len(rows), *metrics(rows), sum(both(x)==22 for x in layouts),
            sum(x.sum(1).min()>1 for x in layouts), f"{sum(changes)}/{len(changes)}",
            fmt(sum(r["area"] for r in good)/sum(r["n"] for r in good) if good else None),
            max((r["pending"] for r in good), default="—")]


def pair(a, b, result):
    assert selection(a,b) == result
    plus = sum(success(y)>success(x) for x,y in zip(a,b))
    minus = sum(success(y)<success(x) for x,y in zip(a,b))
    return [plus, minus, len(result["new"]), len(result["fixed"]), result["same"],
            result["improved"], *map(fmt, result["time"])]


def check(rows,h=2):
    global calls
    for r in rows:
        z = outcome(r["steps"], h)
        assert (r["f"],r["n"],r["area"],r["pending"],r["status"],r["delay"]) == (
            z.failure,z.arrivals,z.area,z.pending,z.status,z.delay)
        assert z.failure is not None
        calls += len(r["steps"])


def detail(r):
    return " / ".join("停" if x is None else f"{x:.3f}" for x in periods(r))


def historic():
    index={}
    records=0
    for exp in [122,123,124]:
        folder=root.parent/f'REBUILD{exp}'
        paths=list(folder.glob('*/batch-*.json')) if exp==124 else list(folder.glob('*train*.json'))
        for path in sorted(paths):
            data=json.loads(path.read_text())
            rows=data['train'] if isinstance(data,dict) else data
            for r in rows:
                records+=1
                first=r['steps'][0]
                x=np.unpackbits(np.frombuffer(bytes.fromhex(first['packed']),np.uint8)).reshape(22,32)
                y=first['risk']['area']/first['report']['arrived']
                key=first['packed']
                v=(r['seed'], int((x.sum(1)==1).sum()),int(x.sum()),y, bool(first["risk"]["reason"]))
                if key in index: assert index[key]==v
                index[key]=v
    return records, list(index.values())


assert __debug__
calls = updates = 0
lines = []
emit = lines.append
meta = read(root/"manifest.json")
audit = read(root/"audit.json")
assert meta["done"] and audit["calls"] == 0
seeds = ["12401","12402"]
emit("# REBUILD125　配对核查与逐场景结果\n")
emit(f"实验 `{meta['sha']}`。离线概率核查 `{audit['sha']}`。"
     f"实际推进 {meta['calls']} 次，主运行 {meta['seconds']:.1f} 秒。\n")
emit("首期、连续均按每期已发生秒数除以该期到达数严格低于 1 秒计。严重含停算或任一期达到 10 秒。"
     "高在途指走满且末端至少 73,350 个请求未完成。各项可重叠。"
     "双组指首图每个阶段都在两个半区出现，多份指首图没有单副本阶段。"
     "原图沿用按相邻矩阵相同次数除以实际后续决策次数。走满秒数按走满轨迹累计已发生时延除以累计到达数，最大末期在途也限走满轨迹。\n")
emit("## 历史首装\n")
N,index=historic()
emit(f"122 至 124 的 {N} 条训练首装按矩阵去重为 {len(index)} 张，涉及 {len(set(v[0] for v in index))} 个场景。"
     "同图核对场景和首期结果一致。\n")
hist=[]
for lo,hi in [(1,2),(3,5),(6,8),(9,10)]:
    sub=[v for v in index if lo<=v[1]<=hi]
    hist.append([f"{lo} 至 {hi}",len(sub),sum(y<1 and not f for *_,y,f in sub),
                 sum(y>=10 or f for *_,y,f in sub),sum(v[-1] for v in sub)])
assert sum(x[1] for x in hist)==len(index)
table("单副本阶段数|图数|首期|严重|停算",hist)
header = "初始化|条件|条数|首期|连续|严重|停算|高在途|双组|多份|原图沿用|走满秒数|最大末期在途"
diff = "初始化|参照|连续新增|连续丢失|新增停算|解除停算|共同走满|其中时延降低|参照秒数|对照秒数"
emit("## 124 原评价集复现\n")
items, pairs = [], []
for s in seeds:
    a,b=read(BASE/s/"eval-4.json"),read(root/f"hold-{s}.json")
    check(b)
    assert all(x["steps"][0]==y["steps"][0] for x,y in zip(a,b))
    items.extend([[s,"原策略",*summary(a)], [s,"强制保持",*summary(b)]])
    pairs.append([s,"原策略",*pair(a,b,meta["held"][s])])
table(header,items)
table(diff,pairs)
emit("## 训练与开发\n")
emit("每批 8 条。部署结果属于更新前，参数属于更新后。偏置是复制分量相对另一分量的额外对数权重，"
     "加分为其每个半区的额外分数，a 和 b 用于保持。开发比较的是当时的保留版本。\n")
train,dev,errors=[],[],[]
for s in seeds:
    folder = root/s
    retained = 0
    for j in range(13):
        if j:
            r = read(folder/f"train-{j:03d}.json")
            z = r["stats"]
            check(r["rows"])
            assert r["metrics"]==quality(r["rows"])
            assert [x["seed"] for x in r["rows"]]==list(range(125790001+8*(j-1),125790001+8*j))
            errors.append(z["error"])
            updates+=int(z["updated"])
            train.append([s,j,*metrics(r["rows"]), *summary(r["rows"])[6:9],
                          *map(fmt,[z["log_odds"],z["spread"],*z["retain"]])])
        if j%4==0:
            trial = read(folder/f"dev-{j:03d}.json")
            rows = trial["rows"]
            check(rows)
            v=trial["verdict"]
            if j:
                assert v==selection(ref,rows)
            if v["accept"]:
                retained,ref=j,rows
            dev.append([s,j,*metrics(rows),summary(rows)[-2],v["reason"],retained])
    assert retained==meta["comparisons"][s]["best"]==read(folder/"latest.json")["best"]
table("初始化|批|首期|连续|严重|停算|高在途|双组|多份|原图沿用|偏置|加分|a|b",train)
table("初始化|批|首期|连续|严重|停算|高在途|走满秒数|理由|保留批",dev)
emit(f"策略更新 {updates} 次，价值更新 {len(errors)*10} 次。训练轨迹重算整图对数概率的最大绝对差 {max(errors):.4g}。\n")
emit("## 第一层概率与固定整图概率\n")
emit("各初始化分别在 16 个两期检验首帧上求均值。第二分量概率在 124 仅代表原网络的第二分量。"
     "双组期望按阶段数，全部双组按联合概率，条件熵给定分量后以自然对数计算。"
     "末两列将新结构未训练时抽出的同一张首图按其首期划分，报告相对未训练版的整图对数概率差均值及样本数。"
     "首图已由初始版抽取，不能由差值直接推断其他好图的总概率。\n")
items=[]
for s in seeds:
    records = audit["data"][s]
    assert [r["seed"] for r in records] == list(range(125790201,125790217))
    for tag in ("old","init","best","last"):
        def delta(passed):
            if tag=="old":
                return "—"
            vals=[r[tag]["delta"] for r in records if r["passed"]==passed]
            return fmt(np.mean(vals))+f" ({sum(x>1e-8 for x in vals)}/{len(vals)})" if vals else "—"
        items.append([s,tag,*[f"{np.mean([r[tag][k] for r in records]):.6g}"
                     for k in ("second","both","full","conditional_entropy")],delta(True),delta(False)])
table("初始化|版本|第二分量|双组期望|全部双组|条件熵|达标图|未达标图",items)
emit("括号中为整图概率上升张数与该类图总数之比。对数概率差大于 1e-8 计为上升。"
     "以下按首层实际抽取分量分组。各分量的结果受抽样和场景共同影响，不能解释成独立干预。\n")
groups=[]
for s in seeds:
    for tag in ("init","best"):
        rows=read(root/s/f"eval-2-{tag}.json")
        for k in (0,1):
            sub=[r for r,z in zip(rows,audit["data"][s]) if z[tag]["component"]==k]
            if sub:
                groups.append([s,tag,k,len(sub),*metrics(sub)])
table("初始化|版本|分量编号|条数|首期|连续|严重|停算|高在途",groups)
emit("old 为 124 选定版，init 为 125 未训练，best 为 125 开发保留版，last 为 125 最后版。"
     "fresh 为保留版禁用保持，hold 为保留版首装后固定。下表以 best 为对照。逐期值单位为秒，停表示当期停算，判别使用未舍入值。\n")
for h,tags in [(2,("old","init","best","fresh")),(6,("old","best","hold"))]:
    emit(f"## 独立 {h} 期检验\n")
    items,pairs,details=[],[],[]
    for s in seeds:
        g={t:read(root/s/f"eval-{h}-{t}.json") for t in tags}
        best=g["best"]
        low,high=(201,217) if h==2 else (301,307)
        assert [r["seed"] for r in best]==list(range(125790000+low,125790000+high))
        for tag,a in g.items():
            check(a,h)
            items.append([s,tag,*summary(a)])
            if tag!="best":
                pairs.append([s,tag,*pair(a,best,meta["comparisons"][s][str(h)][tag])])
            if tag in ("fresh","hold"):
                assert all(x["steps"][0]==y["steps"][0] for x,y in zip(a,best))
        for i,r in enumerate(best):
            details.append([s,r["seed"],*[detail(g[t][i]) for t in tags]])
    table(header,items)
    table(diff,pairs)
    table("初始化|场景|"+"|".join(tags),details)
    emit("以下单列保留版。已完成秒数只计窗口内完成的请求，未完成的请求未进入分子和分母。"
         "已发生秒数计入尚未完成的请求已经历的时间，除以全部到达数。两者都没有未来的结清时间。"
         "份额按该行已发生总时延占对应初始化所有场景已发生总时延的比例计算。"
         "每组先列全部场景，再列没有连续达标的每一条。副本数、跨组阶段数与期末在途按期列出。\n")
    breakdown=[]
    for s in seeds:
        data=read(root/s/f"eval-{h}-best.json")
        total=sum(r["area"] for r in data)
        for subset in [data]+[[r] for r in data if not success(r)]:
            tail=[r["steps"][-1]["report"] for r in subset]
            completed=sum(r["completed"] for r in tail)
            n=sum(r["arrived"] for r in tail)
            elapsed=sum(r["area"] for r in subset)
            failed=sum(r["f"] for r in subset)
            def series(f):
                return " / ".join(str(f(t)) for t in subset[0]["steps"]) if len(subset)==1 else "—"
            breakdown.append([s,"全部" if len(subset)>1 else subset[0]["seed"],failed,n,completed,
                fmt(sum(r["delay"] for r in tail)/completed if completed else None),
                fmt(elapsed/n),f"{elapsed/total:.3%}",series(lambda t: packed(t).sum()),
                series(lambda t: both(packed(t))),series(lambda t:t["report"]["pending"])])
    table("初始化|场景|停算|到达|完成|已完成秒数|已发生秒数|份额|各期副本|跨组阶段|各期末在途",breakdown)
assert calls==meta["calls"]
emit("## 本地文件 SHA-256\n")
emit("原始结果在工作区 runs/results/REBUILD125 下。远程仓库只提供汇总、脚本与复现说明。\n")
paths=[root/"manifest.json",root/"audit.json",*sorted(root.glob("hold-*.json"))]
for s in seeds:
    paths.extend(sorted((root/s).glob("*.json")))
    paths.extend(sorted((root/s).glob("*.pt")))
table("文件|SHA-256",[(str(p.relative_to(root).as_posix()),sha(p)) for p in paths])
Path("research/REBUILD125/EVIDENCE.md").write_text("\n".join(lines),encoding="utf8")
