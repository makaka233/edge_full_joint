"""Offline paired evidence. Reads original actions and accounting, never calls the engine."""
from pathlib import Path
import json
import sys
from hashlib import sha256

import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from training.state_contrast import ROOT, CUTS, TRAIN, TEST, SOURCES, bound, sha, signature
from agents.deployment.hierarchy import NEED

HERE=Path("research/REBUILD127")
NAMES={"base":"起点","plain":"普通","cross":"增加差值"}
KINDS=("base","plain","cross")
FAMILIES=[f"{s}-{a}" for s in SOURCES for a in KINDS]


def read(p):
    return json.loads(p.read_bytes())


def number(v):
    return "—" if v is None else f"{v:.6g}"


def label(key):
    model,arm=key.split("-")
    return model[-2:]+NAMES[arm]


def table(lines,head,data):
    lines.extend(["|"+head+"|","|"+"---|"*len(head.split("|"))])
    for row in data:
        assert len(row)==len(head.split("|")),row
        lines.append("|"+"|".join(map(str,row))+"|")
    lines.append("")


def validate(y,j):
    assert y["area"]>=0 and y["n"]>=0 and y["pending"]>=0
    assert (y["d"] is None)==bool(y["reason"])
    if y["d"] is not None:
        assert y["d"]==y["area"]/y["n"] and y["time"]==7200*(j+1)
    else:
        assert 7200*j<y["time"]<=7200*(j+1)


def layout(x,caps):
    z=np.unpackbits(np.frombuffer(bytes.fromhex(x),np.uint8)).reshape(22,32)
    assert z.any(1).all() and (z.T @ NEED<=caps).all()


def verify(log,test):
    seed=log["seed"]
    trail=log["background"]
    assert len(trail)<=7 and (len(trail)==7 or trail[-1]["reason"])
    assert all(not t["reason"] for t in trail[:-1])
    for j,y in enumerate(trail):
        validate(y,j)
    count=len(trail)+len(log["boundaries"])
    frames=[]; info=[]; caps=None
    for b in log["boundaries"]:
        j,s=b["period"],b["snapshot"]
        assert j==CUTS[len(frames)] and s["valid"]==24
        assert s["report"]["arrived"]==sum(y["n"] for y in trail[:j])
        assert s["report"]["pending"]==trail[j-1]["pending"]
        assert np.isclose(s["risk"]["area"],sum(y["area"] for y in trail[:j]),rtol=1e-12)
        with np.load(ROOT/f"visible-{seed}-{j}.npz",allow_pickle=False) as f:
            o,frame=f["obs"],f["frame"]
            assert sha256(o.tobytes()+frame.tobytes()).hexdigest()==s["visible"]
            assert np.packbits(o[6144:6848].astype(np.uint8)).tobytes().hex()==log["x"]
            capacity=frame[32:96].reshape(2,32).T
            if caps is None:
                caps=capacity
            np.testing.assert_array_equal(caps,capacity)
            frames.append(frame)
            info.append(o[:6144].reshape(24,32,8).sum(0))
    if not log["eligible"]:
        assert len(frames)<2 and not log["arms"]
        return count,None
    assert len(frames)==2 and len(trail)==7
    layout(log["x"],caps)
    assert set(log["arms"])==set(k for k in FAMILIES if test or not k.endswith("-base"))
    seen={(i,log["x"]):trail[j] for i,j in enumerate(CUTS)}
    for key,groups in log["arms"].items():
        assert len(groups)==2 and all(len(g)==2 for g in groups)
        for i,g in enumerate(groups):
            for item in g:
                assert np.isfinite(item["lp"]) and item["lp"]<=1e-8
                if test:
                    assert np.isfinite(item["other_lp"]) and item["other_lp"]<=1e-8
                for tag in ("own","away","cpu","history"):
                    need=tag=="own" or (tag=="away" and (test or key.endswith("cross"))) or (
                        tag in ("cpu","history") and test and key.endswith("cross"))
                    assert (tag in item)==need
                    if not need:
                        continue
                    k=1-i if tag=="away" else i
                    j=CUTS[k]
                    x=item.get(tag+"_x",item["x"])
                    layout(x,caps)
                    y=item[tag]
                    assert seen.setdefault((k,x),y)==y
                    validate(y,j)
                    ref=trail[j]
                    if y["time"]==ref["time"]:
                        assert (y["n"],y["fingerprint"])==(ref["n"],ref["fingerprint"])
                    count+=1
    f,g=frames
    dist=.5*np.abs(info[0]/info[0].sum()-info[1]/info[1].sum()).sum()
    return count,[seed,int(np.sum(f[:32]!=g[:32])),int(np.sum(f[96:104]!=g[96:104])),
                  float(dist),*[trail[j-1]["pending"] for j in CUTS]]


def extract(data,key,field="own"):
    # Align every item at its physical destination. Reverse the source for away.
    return [[r["background"][CUTS[i]] if field=="hold" else
             r["arms"][key][1-i if field=="away" else i][rep][field]
             for i in (0,1) for rep in (0,1)] for r in data]


def flat(groups):
    return [item for row in groups for item in row]


def good(t):
    return t["d"] is not None and t["d"]<1


def severe(t):
    return t["d"] is None or t["d"]>=10


def pooled(v):
    n=sum(y["n"] for y in v)
    return sum(y["area"] for y in v)/n if n else None


def summary(groups):
    xs=flat(groups)
    ok=[t for t in xs if t["d"] is not None]
    total=sum(y["area"] for y in ok)
    return [len(xs),sum(map(good,xs)),sum(map(severe,xs)),len(xs)-len(ok),
            number(pooled(ok)),number(np.median([y["d"] for y in ok]) if ok else None),
            number(sum(bound(t["d"]) for t in xs)/len(xs) if xs else None),
            number(sum(y["area"] for y in ok if severe(y))/total if total else None)]


def both(a,b):
    assert len(a)==len(b)
    return [(x,y) for x,y in zip(a,b) if x["d"] is not None and y["d"] is not None]


def paired(ref,candidate):
    # A scene has a vote only if every corresponding window finishes on both sides.
    assert len(ref)==len(candidate)
    a,b=map(flat,(ref,candidate))
    new=sum(not x["reason"] and y["reason"]!=0 for x,y in zip(a,b))
    fixed=sum(x["reason"]!=0 and not y["reason"] for x,y in zip(a,b))
    votes=[]
    contributions=[]
    for left,right in zip(ref,candidate):
        items=both(left,right)
        assert all(x["n"]==y["n"] for x,y in items)
        delta=sum(x["area"]-y["area"] for x,y in items)
        n=sum(x["n"] for x,y in items)
        contributions.append((delta,n))
        if len(items)==len(left):
            votes.append(int(np.sign(delta)))
    joint=both(a,b)
    old=pooled([x for x,y in joint])
    new_seconds=pooled([y for x,y in joint])
    area,n=sum(x for x,t in contributions),sum(t for x,t in contributions)
    loo=[(area-x)/(n-t) for x,t in contributions if n>t]
    wins,losses=votes.count(1),votes.count(-1)
    sd=sum(map(severe,b))-sum(map(severe,a))
    valid=bool(n and not new and sd<=0 and area>0 and wins>losses)
    return [new,fixed,sd,len(joint),number(old),number(new_seconds),number(area/n if n else None),
            wins,losses,votes.count(0),len(ref)-len(votes),number(min(loo,default=None)),
            number(max(loo,default=None)),"是" if valid else "否"]


def reversals(data,key):
    counts=np.zeros(4,dtype=int)
    cells=0; scenes=set(); hits=0; denom=0; floor=0.; fixed=0.
    rows=[]
    for r in data:
        g=r["arms"][key]
        for rep in (0,1):
            a,b=g[0][rep],g[1][rep]
            # Rows = physical decision times, columns = actions A and B.
            matrix=[[a["own"],b["away"]],[a["away"],b["own"]]]
            rows.append([label(key),r["seed"],rep+1,
                         *[("停" if t["reason"] else number(t["d"])) for t in flat(matrix)]])
            if any(t["reason"] for t in flat(matrix)):
                continue
            cells+=1
            ds=np.array([[t["d"] for t in row] for row in matrix])
            gaps=ds[:,0]-ds[:,1]
            if gaps[0]*gaps[1]<0:
                scenes.add(r["seed"])
                counts+=np.min(abs(gaps))>=np.array([0.,.001,.01,.1])
                hits+=int(gaps[0]<0)
            cost=np.array([[t["area"] for t in row] for row in matrix])
            denom+=sum(row[0]["n"] for row in matrix)
            fixed+=np.min(cost.sum(0))
            floor+=cost.min(1).sum()
    return [cells,len(scenes),*counts,hits,number(fixed/denom if denom else None),
            number(floor/denom if denom else None),number((fixed-floor)/denom if denom else None)],rows


def groups(data):
    return {k:extract(data,k) for k in FAMILIES}


def comparison_rows(data):
    result=[]; own=groups(data)
    for k in FAMILIES:
        result.append([label(k),"交换 → 对应",*paired(extract(data,k,"away"),own[k])])
        result.append([label(k),"保持 → 对应",*paired(extract(data,k,"hold"),own[k])])
        if k.endswith("cross"):
            for tag,title in (("cpu","错配算力"),("history","错配历史")):
                result.append([label(k),title+" → 对应",*paired(extract(data,k,tag),own[k])])
    for seed in SOURCES:
        for a,b in (("base","plain"),("base","cross"),("plain","cross")):
            result.append([str(seed)[-2:],NAMES[a]+" → "+NAMES[b],
                           *paired(own[f"{seed}-{a}"],own[f"{seed}-{b}"])])
    return result


def matched_gain(data,seed):
    # Test whether the gap between exchange and matching grows relative to plain.
    # All four measurements must be from the same physical boundary and replicate.
    p,c=f"{seed}-plain",f"{seed}-cross"
    branches=[extract(data,k,tag) for k in (p,c) for tag in ("away","own")]
    counts=[]; wins=losses=ties=missing=0
    for groups_at_seed in zip(*branches):
        complete=[q for q in zip(*groups_at_seed) if not any(t["reason"] for t in q)]
        for q in complete:
            assert len({z["n"] for z in q})==1
        base=sum(t[0]["area"]-t[1]["area"] for t in complete)
        cross=sum(t[2]["area"]-t[3]["area"] for t in complete)
        counts.append((base,cross,sum(t[0]["n"] for t in complete),len(complete)))
        if len(complete)!=4:
            missing+=1
        else:
            wins+=cross>base
            losses+=cross<base
            ties+=cross==base
    b,c,n,m=[sum(q[i] for q in counts) for i in range(4)]
    drops=[((c-y)-(b-x))/(n-z) for x,y,z,_ in counts if n>z]
    return [str(seed)[-2:],m,*[number(t/n if n else None) for t in (b,c,c-b)],wins,losses,ties,missing,
            number(min(drops,default=None)),number(max(drops,default=None))]


def signals(records,key):
    changes=[]; ordinary=[]; extra=[]
    for r in records:
        for group in r["arms"][key]:
            x,y=group
            a=bound(x["own"]["d"])-bound(y["own"]["d"])
            b=bound(x["away"]["d"])-bound(y["away"]["d"])
            ordinary.append(abs(a))
            extra.append(abs(a-b))
            changes.append(a*(2*a-b)<0)
    return [len(extra),number(np.median(ordinary)),number(np.median(extra)),sum(changes)]


def shifts(data,key):
    # Fixed matrices, observed once at each time. Count repeats as draws, not independent scenes.
    pairs=[]; scenes=set()
    for r in data:
        for i,group in enumerate(r["arms"][key]):
            for item in group:
                a,b=(item["own"],item["away"]) if i==0 else (item["away"],item["own"])
                pairs.append((a,b))
                if (good(a) and severe(b)) or (good(b) and severe(a)):
                    scenes.add(r["seed"])
    return [len(pairs),sum(good(a) and good(b) for a,b in pairs),
            sum(good(a) and severe(b) for a,b in pairs),sum(severe(a) and good(b) for a,b in pairs),
            sum(severe(a) and severe(b) for a,b in pairs),len(scenes)]


def main():
    meta=read(ROOT/"manifest.json")
    assert __debug__ and meta["done"] and signature()==meta["signature"]
    assert meta["entry"]==sha(Path("training/state_contrast.py"))
    n=updates=0
    missed=[]; info=[]; traces=[]; errors=[]; allsets=[]; steps=[]; hashes=[]
    for test,seeds in ((False,TRAIN),(True,TEST)):
        full=[]
        for i in range(0,len(seeds),4):
            batch=read(ROOT/f"{'test' if test else 'train'}-{seeds[i]}.json")
            records=batch["records"]
            assert [r["seed"] for r in records]==list(seeds[i:i+4])
            stats=batch["stats"]
            for r in records:
                count,z=verify(r,test)
                n+=count
                if z:
                    info.append(z)
                    full.append(r)
                else:
                    missed.append([r["seed"],len(r["background"]),r["background"][-1]["reason"]])
            steps.append(n)
            for key,v in stats.items():
                assert v["error"]<1e-8 and v["terms"]==4*sum(r["eligible"] for r in records)
                updates+=1
                errors.append(v["error"])
                traces.append([label(key),1+i//4,v["terms"],number(v["norm"]),number(v["history"])])
        allsets.append(full)
    train,data=allsets
    assert steps==[entry["calls"] for entry in meta["blocks"]]
    assert n==meta["calls"] and updates==meta["updates"]
    for k,expected in meta["frozen"].items():
        assert sha(ROOT/f"{k}.pt")==expected
        hashes.append([k,expected])
    lines=["# REBUILD127　状态与部署关系的实测表\n",
           f"运行提交 `{meta['sha']}`。复核 {n} 次物理推进、{updates} 次策略更新。最大训练对数概率绝对误差 {max(errors):.5g}。"
           f"有效训练场景 {len(train)}/{len(TRAIN)}，有效独立检验场景 {len(data)}/{len(TEST)}。"
           "01 和 02 分别代表 12401、12402，起点指 126 保留版，普通指使用当前状态两张图反馈之差，增加差值指再加同图跨状态反馈差。"
           "试验均关闭保持分支。保持参照独立执行原图。\n",
           "## 独立检验\n",
           "每个场景两处决策点各两次抽样，重复按场景汇总。对应指部署在生成它的状态执行，交换指同一批部署改在另一处执行。"
           "走满秒数按已发生时延增量总和除以到达数总和。中位按走满单次分摊秒数计算。反馈均值含停算零值。"
           "严重为至少十秒或停算，末列是严重条目占走满轨迹已发生时延增量的比例。"
           "停算不填秒数。保持仅计实际两次执行，配对时按重复次数给相同权重。\n"]
    head="次数|低于一秒|严重|停算|走满秒数|中位秒数|反馈均值|严重占比"
    items=[["保持","原图",*summary([[r["background"][j] for j in CUTS] for r in data])]]
    audit=[]; flips=[]; allrows=[]; interventions=[]
    for k in FAMILIES:
        detail,rows=reversals(data,k)
        flips.append([label(k),*detail])
        allrows+=rows
        for field,name in (("own","对应"),("away","交换"),("cpu","错配算力"),("history","错配历史")):
            if field in ("cpu","history") and not k.endswith("cross"):
                continue
            items.append([label(k),name,*summary(extract(data,k,field))])
        entries=[x for r in data for x in flat(r["arms"][k])]
        logs=np.array([x["lp"]-x["other_lp"] for x in entries])
        audit.append([label(k),"整体",len(entries),"—",number(logs.mean()),number(np.median(abs(logs)))])
        if k.endswith("cross"):
            for field,name in (("cpu","算力"),("history","历史")):
                logs=np.array([-x[field+"_delta"] for x in entries])
                audit.append([label(k),name,len(entries),sum(x["x"]!=x[field+"_x"] for x in entries),
                              number(logs.mean()),number(np.median(abs(logs)))])
            for r in data:
                for i in (0,1):
                    for rep in (0,1):
                        row=r["arms"][k][i][rep]
                        interventions.append([label(k),r["seed"],CUTS[i],rep+1,
                            *[("停" if row[t]["reason"] else number(row[t]["d"])) for t in ("own","cpu","history")]])
    table(lines,"组|方式|"+head,items)
    lines+=["## 配对比较\n",
            "右侧相对左侧。新增、解除停算及严重数变化按执行条目计。共同指双方均走满的对应条目数。节省为左侧秒数减右侧秒数。"
            "每个场景的四个对应条目全部走满才以当期时延增量之和计一次胜负，其余计未知。"
            "最小及最大为每次删掉一个场景后重算的节省范围，不能解释成置信区间。"
            "通过指无新增停算、严重不增、共同走满时延下降且胜多于负。\n"]
    table(lines,"组|左 → 右|新增|解除|严重变化|共同|左秒|右秒|节省秒|胜|负|平|未知|最小|最大|通过",comparison_rows(data))
    lines.append("匹配收益定义为交换执行的分摊秒数减去对应执行的分摊秒数。四项都走满时对齐比较，正的增量表示增加跨状态反馈后收益上升。胜负和逐一删场景范围针对收益增量。\n")
    table(lines,"初始化|四项共同|普通收益|增加差值收益|增量|胜|负|平|未知|最小增量|最大增量",
          [matched_gain(data,m) for m in SOURCES])
    lines+=["## 同一对部署是否出现优劣反转\n",
            "每个场景两对图，各对在两处均走满才计。两个状态下各有一张严格更快即反转。"
            "反转场景指至少一对反转。各毫秒列要求两处差距都不小于该值。"
            "方向正确指反转时恰好两张都在生成自己的状态更优。"
            "固定与逐处均为事后知道结果时在这一对图内选择的分摊秒数。"
            "前者选两处合计时延较低的同一张，后者两处分别挑选。差值不是可预期的真实策略收益。\n"]
    table(lines,"组|完整对|反转场景|反转对|1 毫秒|10 毫秒|100 毫秒|方向正确|事后固定|事后逐处|差值",flips)
    lines.append("同一张图在两处跨越时延门槛的情况。每张抽中的图计一次，两处均达标、单处达标另一处严重和两处均严重不覆盖所有中间状态。末列为发生达标与严重之间转换的不同场景数。\n")
    table(lines,"组|抽图次数|两处达标|早达标晚严重|早严重晚达标|两处严重|发生转换的场景",
          [[label(k),*shifts(data,k)] for k in FAMILIES])
    lines+=["## 概率敏感性\n",
            "在相同动作上以真实可见输入的整图对数概率减去使用另一处输入的整图对数概率。"
            "整体替换含边界时间、CPU、工作量、历史、在途算力与链路信息。仅换算力或历史时复用随机流，另列抽到不同矩阵的次数。"
            "对数差按实际抽样均值估计，有抽样误差。\n"]
    table(lines,"组|替换项|样本|矩阵改变|平均对数差|绝对差中位",audit)
    lines+=["## 训练分段\n","每段四批，场景随批次改变。失去任一决策点的场景不用于更新。最后一列组别的严重占比口径与独立检验相同。\n"]
    curve=[]
    for k in FAMILIES:
        if k.endswith("base"):
            continue
        for b in range(4):
            records=[r for r in train if r["seed"] in TRAIN[b*16:b*16+16]]
            curve.append([label(k),f"{b*4+1}–{b*4+4}",*summary(extract(records,k))])
    table(lines,"组|批次|"+head,curve)
    lines.append("下表直接检查增加差值的模型实际用过的同状态样本对。普通项是两张图本处反馈之差，额外项再减去这两图在另一处的反馈之差。"
                 "列出绝对值的中位数和两项相加后严格翻转普通项正负号的对数。此处两张图来自同一状态，和独立检验中分别来自不同状态的比较相区别。\n")
    table(lines,"组|同状态样本对|普通项中位|额外项中位|更新权重变号",
          [[label(k),*signals(train,k)] for k in FAMILIES if k.endswith("cross")])
    lines+=["## 逐批梯度范数\n","全部参数为裁剪前范数，历史 GRU 为裁剪后范数。按各组自身两状态两次采样累计，更新前逐张复算概率。\n"]
    table(lines,"组|批|动作数|全部参数|历史 GRU",traces)
    lines.append("## 缺失场景\n")
    if missed:
        table(lines,"场景|背景停算期|原因码",missed)
    else:
        lines.append("无。\n")
    lines+=["## 两处决策前的实际差异\n",
            "算力和输入系数按发生变化的节点或业务数计。将各六小时的 32×8 到达矩阵分别归一为频率，"
            "两矩阵对应元素绝对差之和的一半为总变差距离。末两列为两处未完成请求数。\n"]
    table(lines,"场景|算力|输入系数|总变差距离|早在途|晚在途",
          [[a,b,c,number(d),e,f] for a,b,c,d,e,f in info])
    lines.append("## 独立检验固定首图的背景轨迹\n")
    lines.append("每格为单期分摊秒数及期末在途，停表示该期停算，后续未执行。第 4、7 期为两处的保持对照。\n")
    fixed=[]
    for seed in TEST[::4]:
        for r in read(ROOT/f"test-{seed}.json")["records"]:
            ys=[("停" if y["reason"] else number(y["d"]))+" / "+str(y["pending"]) for y in r["background"]]
            fixed.append([r["seed"],r["model"],*ys,*(["—"]*(7-len(ys)))])
    table(lines,"场景|首装来源|第1期|第2期|第3期|第4期|第5期|第6期|第7期",fixed)
    lines+=["## 每对图在两处的单期分摊秒数\n",
            "早、晚分别为第 3、6 期末开始决策。甲来自早处、乙来自晚处。停表示触发风险而缺失完整一期的值。判定均使用未舍入原数。\n"]
    table(lines,"组|场景|重复|早甲|早乙|晚甲|晚乙",allrows)
    lines.append("## 单项错配的单期分摊秒数\n")
    table(lines,"组|场景|边界|重复|对应|仅换算力|仅换历史",interventions)
    lines.append("## 检查点和记录 SHA-256\n")
    table(lines,"模型|SHA-256",hashes)
    files=sorted([*ROOT.glob("*.npz"),*ROOT.glob("*.json")])
    digest=sha256("".join(f"{p.name} {sha(p)}\n" for p in files).encode()).hexdigest()
    lines.append(f"本地 {len(files)} 个 JSON 和 NPZ 按文件名和 SHA-256 串接的总校验为 `{digest}`。\n")
    (HERE/"EVIDENCE.md").write_text("\n".join(lines),encoding="utf8")
    print("checked",n,updates,digest)


if __name__=="__main__":
    main()
