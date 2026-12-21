"""Recheck REBUILD126 from saved JSON, without sampling or loading any weights."""
import json
from pathlib import Path
import sys
from hashlib import sha256

import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from training.learning_audit import ROOT, PREVIOUS, MODES, SEEDS, TESTS, TEST, read
from training.adaptive_run import quality, periods, selection, signature
from training.agent_d_run import sha, compare
from training.deployment_feedback import outcome

HERE = Path("research/REBUILD126")
arms = [f"{s}-{m}" for s in SEEDS for m in MODES]
names = dict(prior="原",zero="零",init="初始",last="末批",best="保留",
             scramble="错配",fresh="重抽",fresh_scramble="重抽错配")


def label(arm):
    a,b = arm.split("-")
    return a[-2:]+names[b]


def fmt(x):
    if x is None:
        return "—"
    return f"{x:.5g}"


def ratio(x,y):
    return fmt(x/y if y else None)


def table(lines,head,rows):
    n=len(head.split("|"))
    lines.extend(["|"+head+"|","|"+"---|"*n])
    for row in rows:
        assert len(row)==n, (head,row)
        lines.append("|"+"|".join(map(str,row))+"|")
    lines.append("")


def matrix(step):
    return np.unpackbits(np.frombuffer(bytes.fromhex(step["packed"]),np.uint8)).reshape(22,32)


def verify(rows,seeds):
    assert [r["seed"] for r in rows]==list(seeds)
    for r in rows:
        o=outcome(r["steps"],2)
        assert o.failure is not None
        assert (o.area,o.arrivals,o.failure,o.pending,o.status,o.delay)==(
            r["area"],r["n"],r["f"],r["pending"],r["status"],r["delay"])
        for t in r["steps"]:
            assert np.isfinite(t["lp"]) and t["lp"]<=1e-9
            assert matrix(t).any(1).all()
    return sum(len(r["steps"]) for r in rows)


def continuous(r):
    return all(d is not None and d<1 for d in periods(r)) and not r["f"]


def severe(r):
    return r["f"] or any(d is not None and d>=10 for d in periods(r))


def scores(rows):
    q=quality(rows)
    valid=[r for r in rows if not r["f"]]
    reports=[r["steps"][-1]["report"] for r in valid]
    area=sum(r["area"] for r in valid)
    return [q["first"],q["continuous"],q["severe"],q["failed"],q["high"],
            ratio(sum(t["delay"] for t in reports),sum(t["completed"] for t in reports)),
            ratio(area,sum(r["n"] for r in valid)),
            ratio(sum(r["area"] for r in valid if severe(r)),area)]


def distance(layouts):
    counts = np.sum(layouts,axis=0)
    n=len(layouts)
    return float(np.sum(counts*(n-counts))*2/(n*(n-1)))


def diversity(rows):
    layouts=np.stack([matrix(r["steps"][0]) for r in rows])
    n=len(layouts)
    both=(layouts[:,:,:16].any(2)&layouts[:,:,16:].any(2)).all(1)
    old=[r["steps"] for r in rows if len(r["steps"])==2]
    kept=[s[0]["packed"]==s[1]["packed"] for s in old]
    good=[s[0]["risk"]["area"]<s[0]["report"]["arrived"] for s in old]
    return [len(set(x.tobytes() for x in layouts)),fmt(distance(layouts)),fmt(layouts.sum()/n),
            int(both.sum()),fmt(-np.mean([r["steps"][0]["lp"] for r in rows])/np.log(2)),
            f"{sum(kept)}/{len(old)}",f"{sum(k and y for k,y in zip(kept,good))}/{sum(good)}"]


def critic(entries,j):
    x=[]; y=[]
    for obj in entries:
        assert len(obj["predictions"])==len(obj["rows"])
        for r,z in zip(obj["rows"],obj["predictions"]):
            assert len(z["pred"])==len(r["steps"]) and z["truth"][0]==r["f"]
            scale=880200*2
            np.testing.assert_allclose(z["truth"][1:],[0.,0.] if r["f"] else
                                       [r["area"]/(100*scale),r["n"]/scale],rtol=1e-12)
            if len(z["pred"])>j:
                x.append(z["pred"][j])
                y.append(z["truth"])
    x,y=map(np.array,(x,y))
    if len(y)<2:
        return [len(y)]+["—"]*5
    diff=x-y
    base=y[:,0].mean()
    return [len(y),fmt(base),fmt(np.mean(diff[:,0]**2)),fmt(np.mean((y[:,0]-base)**2)),
            fmt(np.sqrt(np.mean(diff[:,1]**2))),fmt(np.sqrt(np.mean(diff[:,2]**2)))]


def paired(ref,new,j=None):
    compare(ref,new)
    a,b=ref,new
    if j==0:
        def first(rows):
            out=[]
            for r in rows:
                t=r["steps"][0]
                out.append(dict(r,area=t["risk"]["area"],n=t["report"]["arrived"],
                                f=int(bool(t["risk"]["reason"])),steps=[t]))
            return out
        a,b=first(a),first(b)
    elif j is not None:
        assert j==1
        assert all(x["steps"][0]==y["steps"][0] for x,y in zip(a,b))
        def second(rows):
            out=[]
            for r in rows:
                if len(r["steps"])<2:
                    continue
                t,z=r["steps"]
                delta=r["area"]-t["risk"]["area"]
                n=r["n"]-t["report"]["arrived"]
                out.append(dict(r,area=delta,n=n,steps=[dict(z,report=dict(z["report"],arrived=n),
                           risk=dict(z["risk"],area=delta))]))
            return out
        a,b=second(a),second(b)
    changes=[int(continuous(y))-int(continuous(x)) for x,y in zip(a,b)]
    lost=sum(not x["f"] and y["f"] for x,y in zip(a,b))
    recovered=sum(x["f"] and not y["f"] for x,y in zip(a,b))
    serious=[sum(map(severe,g)) for g in (a,b)]
    same=[(x,y) for x,y in zip(a,b) if not x["f"] and not y["f"]]
    assert all(x["n"]==y["n"] for x,y in same)
    n=sum(x["n"] for x,y in same)
    areas=[sum(z[i]["area"] for z in same) for i in range(2)]
    ok=bool(sum(changes)>0 and not lost and serious[1]<=serious[0] and n and areas[1]<areas[0])
    return [len(a),sum(map(continuous,a)),sum(map(continuous,b)),changes.count(1),changes.count(-1),
            int(lost),recovered,*serious,len(same),sum(y["area"]<x["area"] for x,y in same),
            *[ratio(v,n) for v in areas],"是" if ok else "否"]


def state_effect(group,t,u,j):
    a,b=group[t],group[u]
    distances=[]; likelihood=[]; changed=0
    for i,(r,s) in enumerate(zip(a["rows"],b["rows"])):
        if min(len(r["steps"]),len(s["steps"]))<=j:
            continue
        x,y=r["steps"][j],s["steps"][j]
        if j and r["steps"][0]!=s["steps"][0]:
            continue
        d=a["audit"][i][j]["delta"]
        if x["packed"]==y["packed"]:
            assert abs(x["lp"]+d-y["lp"])<1e-7
        changed+=x["packed"]!=y["packed"]
        likelihood.append(abs(d))
        distances.append(int(np.sum(matrix(x)!=matrix(y))))
    return [len(distances),changed,fmt(np.mean(distances)),fmt(np.median(likelihood)),
            fmt(max(likelihood)),sum(d>1e-8 for d in likelihood)] if distances else [0,0,"—","—","—",0]


def trajectories(arm,limit=48):
    folder=ROOT/arm
    series=[]; dev=[]; calls=0
    for j in range(limit+1):
        if j:
            entry=read(folder/f"train-{j:03d}.json")
            series.append(entry)
            rows=entry["rows"]
            first=126790001+(j-1)*8
            calls+=verify(rows,range(first,first+8))
            assert quality(rows)==entry["metrics"] and entry["stats"]["error"]<1e-8
        if j%4==0:
            trial=read(folder/f"dev-{j:03d}.json")
            rows=trial["rows"]
            assert quality(rows)==trial["metrics"]
            calls+=verify(rows,range(126790501,126790509))
            if j:
                assert selection(ref,rows)==trial["verdict"]
            if trial["verdict"]["accept"]:
                ref=rows
                best=j
            dev.append([label(arm),j,*scores(rows),trial["verdict"]["reason"],best])
    return calls,series,dev


def tests(arm,best):
    group={}; calls=0
    for tag in TESTS:
        item=read(ROOT/arm/f"eval-{tag}.json")
        assert item["batch"]==dict(init=0,last=48).get(tag,best)
        rows=item["rows"]
        calls+=verify(rows,TEST)
        assert quality(rows)==item["metrics"] and len(item["audit"])==len(rows)
        group[tag]=item
        compare(group["init"]["rows"],rows)
        if tag.startswith("fresh"):
            assert all(r["steps"][0]==s["steps"][0] for r,s in zip(group["best"]["rows"],rows))
    return calls,group


def main():
    assert __debug__
    meta=read(ROOT/"manifest.json")
    assert meta["done"] and meta["signature"]==signature()
    assert meta["entry"]==sha(Path("training/learning_audit.py"))
    calls=0
    history=[]; anchors=[]; curves=[]; dev=[]; gradients=[]; testscores=[]
    diversity_rows=[]; values=[]; audit=[]; delta=[]; error=[]; details=[]; groups={}; sensitivity=[]
    coverage=[]
    for seed in SEEDS:
        ref=read(PREVIOUS/str(seed)/"eval-2-best.json")[:2]
        replay=read(ROOT/f"replay-{seed}.json")
        assert ref==replay
        calls+=verify(replay,[r["seed"] for r in ref])
        pairs=[s for j in range(1,13) for r in read(PREVIOUS/str(seed)/f"train-{j:03d}.json")["rows"]
               if len(s:=r["steps"])==2]
        flags=[(x["risk"]["area"]<x["report"]["arrived"],x["packed"]==y["packed"]) for x,y in pairs]
        history.append([seed,len(flags),*[flags.count((x,y)) for x in (True,False) for y in (True,False)]])
    updates=0
    for arm in arms:
        name=label(arm)
        count,train,table_dev=trajectories(arm)
        calls+=count
        dev+=table_dev
        latest=read(ROOT/arm/"latest.json")
        assert latest["best"]==table_dev[-1][-1] and latest["sha"]==sha(ROOT/arm/latest["file"])
        assert latest["best"]==meta["best"][arm.split("-")[0]][MODES.index(arm.split("-")[1])]
        count,g=tests(arm,latest["best"])
        groups[arm]=g
        calls+=count
        for key in (0,latest["best"],48):
            path=ROOT/arm/f"policy-{key:03d}.pt"
            if [name,key,sha(path)] not in anchors:
                anchors.append([name,key,sha(path)])
        for j in range(0,48,12):
            segment=train[j:j+12]
            rows=sum([entry["rows"] for entry in segment],[])
            span=f"{j+1}–{j+12}"
            stats=[entry["stats"] for entry in segment]
            last=stats[-1]
            error.extend([s["error"] for s in stats])
            updates+=sum(s["updated"] for s in stats)
            curves.append([name,span,*scores(rows),*map(fmt,[last["log_odds"],last["spread"],*last["retain"]])])
            diversity_rows.append([name,span,*diversity(rows)])
            for flag in (True,False):
                def covers(r):
                    x=matrix(r["steps"][0])
                    return bool((x[:,:16].any(1)&x[:,16:].any(1)).all())
                subset=[r for r in rows if covers(r)==flag]
                coverage.append([name,span,"全部跨组" if flag else "未全部跨组",
                                 len(subset),sum(map(continuous,subset)),sum(map(severe,subset))])
            norms=np.array([[s["norms_by_group"][k] for k in ("history","attention","other_graph","distribution")]
                            for s in stats])
            assert np.isfinite(norms).all()
            gradients.append([name,span,int((norms[:,0,0]>1e-12).sum()),*map(fmt,norms.mean(0).flatten())])
            for t in (0,1):
                values.append([name,span,t+1,*critic(segment,t)])
        for tag,o in g.items():
            testscores.append([name,names[tag],o["batch"],*scores(o["rows"])])
            if tag in ("init","last","best"):
                diversity_rows.append([name,names[tag],*diversity(o["rows"])])
                for period in (0,1):
                    diffs=[abs(path[period]["delta"]) for path in o["audit"] if len(path)>period]
                    if diffs:
                        sensitivity.append([name,names[tag],period+1,len(diffs),
                            sum(x>1e-8 for x in diffs),fmt(np.median(diffs)),fmt(np.mean(diffs))])
                for t in (0,1):
                    values.append([name,names[tag],t+1,*critic([o],t)])
        for a,b in (("init","best"),("init","last"),("last","best"),("scramble","best"),
                    ("fresh","best"),("fresh_scramble","fresh")):
            second=b=="fresh"
            delta.append([name,names[a]+" → "+names[b]+(" 第二期" if second else ""),
                          *paired(g[a]["rows"],g[b]["rows"],1 if second else None)])
        delta.append([name,"错配 → 保留 首期",*paired(g["scramble"]["rows"],g["best"]["rows"],0)])
        audit.extend([[name,"首装",*state_effect(g,"best","scramble",0)],
                      [name,"重抽第二期",*state_effect(g,"fresh","fresh_scramble",1)]])
        for i,seed in enumerate(TEST):
            def one(tag):
                r=g[tag]["rows"][i]
                return " / ".join("停" if x is None else f"{x:.4f}" for x in periods(r))
            z=g["best"]["rows"][i]
            gate=g["best"]["audit"][i]
            keep=fmt(gate[-1]["keep"])
            stayed=("是" if z["steps"][0]["packed"]==z["steps"][1]["packed"] else "否") if len(gate)==2 else "—"
            details.append([name,seed,*[one(t) for t in TESTS],keep,stayed,z["pending"]])
    for seed in SEEDS:
        a,b=[groups[f"{seed}-{m}"] for m in MODES]
        for t in ("init","last","best"):
            delta.append([str(seed)[-2:],names[t]+" 原 → 零",*paired(a[t]["rows"],b[t]["rows"])])
    assert calls==meta["calls"] and updates==meta["updates"] and meta["steps"]==192
    out=["# REBUILD126　配对训练与独立评价明细\n",
         f"运行提交 `{meta['sha']}`。共 {calls} 次推进，{updates} 次策略更新，1920 次价值更新，"
         f"训练整图对数概率重算最大绝对差 {max(error):.4g}。"
         "01、02 表示 12401、12402，原与零表示两种初值。每个初始化两组训练与评价使用相同的场景及抽样流。\n",
         "## 上轮实际第二期选择\n"]
    table(out,"初始化|可选次数|首期达标保持|首期达标更换|首期未达标保持|首期未达标更换",history)
    out.extend(["## 训练过程\n",
                "每段 12 批，共 96 条两期轨迹。首期和连续按每期新增已发生时延除以新增到达数低于 1 秒统计。"
                "严重含任一期至少 10 秒或停算，高在途是走满且末期在途至少 73,350。"
                "完成秒指走满轨迹中已完成请求的平均时延，分摊秒指走满轨迹全部已发生时延除以其全部到达数。"
                "严重占比是走满轨迹中严重轨迹占已发生总时延的比例。表中停算始终单列，不能只比较走满轨迹。"
                "参数为各段末值，依次为第二分量附加对数权重、复制加分、保持截距与斜率。\n"])
    header="首期|连续|严重|停算|高在途|完成秒|分摊秒|严重占比"
    table(out,"组|批|"+header+"|分量|加分|截距|斜率",curves)
    out.append("## 独立评价\n")
    out.append("各行 24 个场景。错配指两期可见节点算力和历史移位。重抽错配只在第二期移位，重抽两行均在第二期禁用保持。\n")
    table(out,"组|条件|批|"+header,testscores)
    out.append("## 配对方向\n")
    out.append("从左到右比较。增、失为连续达标条数的新增和丢失，新增停算和解除停算逐场景统计。"
               "秒数只取双方均走满的共同样本。通过指达标条数增加、无新增停算、严重不增加且共同样本分摊秒下降。"
               "标有第二期的行只计能进入第二期的轨迹，用第二期增量及其是否达标。标有首期的行只比较首装，其他行均看完整两期。\n")
    table(out,"组|左 → 右|条数|左达标|右达标|增|失|新增停算|解除停算|左严重|右严重|共同|更快|左秒|右秒|通过",delta)
    out.append("## 状态错配\n")
    out.append("首装错配算力。强制重抽只在第二期同时错配算力与历史。分别报告在相同抽样流下实际矩阵变化的场景数、"
               "平均变化格数，以及固定真实输入下抽出的矩阵时，错配前后联合对数概率的绝对差。后者不要求重新抽样。\n")
    table(out,"组|动作|条数|换图|平均变化格数|概率对数差中位|最大|大于 1e-8",audit)
    out.append("对各自实际抽中的矩阵，逐期固定物理状态和动作，仅错配输入并重算联合对数概率。"
               "下表给出绝对差。不同版本抽到的动作和第二期状态可能不同，差值大小不能单独判别谁表现更好。\n")
    table(out,"组|版本|期|样本|大于 1e-8|中位|均值",sensitivity)
    out.append("## 部署多样性\n")
    out.append("首图两两比较 704 个二值位置的平均不同格数，混合了不同场景与抽样差异。"
               "信息量按实际首图的负对数概率除以 ln 2 取均值，单位为比特。双组指全部阶段同时覆盖两半节点的图数。"
               "保持按第二期与首期矩阵相同统计。没有第二次决策的轨迹不计入保持分母。\n")
    table(out,"组|批或版本|不同首图|平均不同格数|平均副本|双组|平均信息量|保持|首期达标时保持",diversity_rows)
    out.append("按首图是否所有阶段均跨组统计。结果属于整条轨迹，包括第二期可能发生的调整。\n")
    table(out,"组|批|首图|条数|连续|严重",coverage)
    out.append("## 梯度和参数移动\n")
    out.append("各对列为 12 批的平均欧氏范数，分别取 Adam 前已合成的梯度和实际参数变化。"
               "历史指 GRU 和接入打分，注意力指两类 GATv2 注意力模块，其他图参数为编码器剩余部分，分布指复制、保持和层缩放。"
               "历史有效批仅按梯度范数大于 1e-12 计，非零未必有用。梯度接近零时优化器动量仍能移动参数。\n")
    table(out,"组|批|历史有效批|历史梯度|历史变化|注意力梯度|注意力变化|其他图梯度|其他图变化|分布梯度|分布变化",gradients)
    out.append("## 价值估计\n")
    out.append("训练使用每批更新前的预测，检验使用冻结预测。风险误差为预测停算概率与 0 或 1 标签的均方误差。"
               "常数误差按该行事后停算率计算，仅作描述。末两列是价值网络另两项训练目标的均方根误差，"
               "走满时分别用累计已发生时延除以 176,040,000 和到达数除以 1,760,400，失败时贡献均为零。"
               "第二期只包含实际能作出第二次选择的轨迹，目标仍用整个窗口。\n")
    table(out,"组|批或版本|期|条数|停算率|风险误差|常数误差|时延贡献误差|到达贡献误差",values)
    out.append("## 开发复核\n")
    table(out,"组|批|"+header+"|理由|保留批",dev)
    out.append("## 独立逐场景记录\n")
    out.append("每项为首期 / 第二期的新增已发生时延除以该期到达数，单位为秒。停表示该期停算。"
               "末三列是保留版的保持概率、实际是否沿用、观察终点在途请求数。\n")
    table(out,"组|场景|初始|末批|保留|错配|重抽|重抽错配|保持概率|沿用|在途",details)
    out.append("## 本地检查点与记录校验\n")
    table(out,"组|批|SHA-256",anchors)
    paths=sorted(ROOT.rglob("*.json"))
    digest=sha256("".join(f"{p.relative_to(ROOT).as_posix()} {sha(p)}\n" for p in paths).encode()).hexdigest()
    out.append(f"本地 {len(paths)} 份 JSON 的相对路径和文件 SHA-256 依脚本顺序合并校验为 `{digest}`。\n")
    (HERE/"EVIDENCE.md").write_text("\n".join(out),encoding="utf8")
    print("checked",calls,updates,digest)


if __name__=="__main__":
    main()
