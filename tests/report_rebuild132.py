"""Offline evidence for REBUILD132. Uses recorded actions only."""
from hashlib import sha256
from pathlib import Path
import json
import math
import sys

import numpy as np
import torch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from training.placement_convergence import (ROOT, OLD, MODELS, TEST, FIRST, STEPS, TAGS,
                                            software, read, sha)
from agents.deployment.hierarchy import ROW
from training.deployment_feedback import outcome

OUT = Path("research/REBUILD132")
LABEL = dict(equal="等分数",prior="原加分",scalars="保留标量",graph="保留图网络")
CONTRAST = (("equal","0"),("0","prior"),("0","24"),("0","48"),("0","96"),
            ("24","48"),("48","96"),("72","96"),("prior","96"),
            ("0","scalars"),("0","graph"),("scalars","96"),("graph","96"))


def label(tag):
    return LABEL.get(tag,tag)


def matrix(r):
    return np.unpackbits(np.frombuffer(bytes.fromhex(r["steps"][0]["packed"]),np.uint8)).reshape(22,32)


def d(r):
    if r["f"]:
        raise ValueError("stopped branch has no full-window mean")
    return 1000*r["area"]/r["n"]


def severe(r):
    return bool(r["f"]) or d(r)>=10000


def weighted(g):
    if any(r["f"] for r in g):
        raise ValueError("require complete windows")
    return 1000*sum(r["area"] for r in g)/sum(r["n"] for r in g) if g else None


def summarize(rows):
    full = [r for r in rows if not r["f"]]
    ds = [d(r) for r in full]
    total = sum(r["area"] for r in full)
    complete = [r["steps"][0]["report"] for r in full]
    n = sum(r["completed"] for r in complete)
    q = np.percentile(ds,[25,50,75,90]).tolist() if ds else [None]*4
    return dict(n=len(rows),risk=len(rows)-len(full),severe=sum(map(severe,rows)),
                good=sum(v<1000 for v in ds),mean=weighted(full),q1=q[0],median=q[1],q3=q[2],p90=q[3],
                completed=1000*sum(r["delay"] for r in complete)/n if n else None,
                share=100*sum(r["area"] for r in full if severe(r))/total if total else None)


def action(rows):
    mats = np.stack([matrix(r) for r in rows])
    copies = mats.sum(2)
    steps = [r["steps"][0] for r in rows]
    assert (copies>=1).all()
    return dict(copies=float(copies.sum(1).mean()),single=float((copies==1).mean(0).sum()),
                bits=float(np.mean([-s["lp"]/np.log(2) for s in steps])),
                unique=len(set(s["packed"] for s in steps)),
                halves=float((mats[:,:,:16].any(2)&mats[:,:,16:].any(2)).sum(1).mean()))


def gap(pairs):
    if not pairs:
        return None
    a,b = zip(*pairs)
    return weighted(a)-weighted(b)


def paired(a,b):
    assert len(a)==len(b) and a
    pairs = list(zip(a,b))
    assert all(x["seed"]==y["seed"] for x,y in pairs)
    ids = sorted(set(x["seed"] for x in a))
    full = [(x,y) for x,y in pairs if not x["f"] and not y["f"]]
    assert all(x["n"]==y["n"] for x,y in full)
    edge = [(x,y) for x,y in full if all(r["steps"][0]["report"]["age"]<7200 for r in (x,y))]
    sub = [(x,y) for x,y in full if max(d(x),d(y))<1000]
    votes,drop = [],[]
    for i in ids:
        group = [(x,y) for x,y in full if x["seed"]==i]
        if len(group)==sum(x["seed"]==i for x in a):
            votes.append(gap(group))
        rest = [(x,y) for x,y in full if x["seed"]!=i]
        if rest:
            drop.append(gap(rest))
    def events(fn):
        return [sum(bool(fn(x))==u and bool(fn(y))==v for x,y in pairs) for u,v in ((0,1),(1,0))]
    stops = events(lambda r:r["f"])
    bad = events(severe)
    wins,losses,ties = [sum(np.sign(x)==s for x in votes) for s in (1,-1,0)]
    delta = gap(full)
    screen = gap(edge)
    passed = bool(not stops[0] and bad[0]<=bad[1] and delta is not None and delta>0 and
                  wins>losses and screen is not None and screen>0)
    return dict(stops=stops,bad=bad,n=len(full),delta=delta,wins=wins,losses=losses,ties=ties,
                dropmin=min(drop,default=None),dropmax=max(drop,default=None),
                edge=len(edge),edgegap=screen,sub=len(sub),subgap=gap(sub),passed=passed)


def digest(root,files):
    s = "".join(f"{p.relative_to(root).as_posix()} {sha(p)}\n" for p in sorted(files))
    return sha256(s.encode()).hexdigest()


def load():
    m = read(ROOT/"manifest.json")
    assert m["done"] and m["software"]==software()
    source = sha(Path("training/placement_convergence.py"))
    if "recovery" in m:
        rec = m["recovery"]
        assert rec==read(ROOT/"finish.json") and rec["first"]==sha(ROOT/"manifest-first.json")
        assert rec["entry"]==source and rec["arm"]=="12401-graph"
        assert m["calls"]==2212+rec["discarded_calls"]==2242
        assert m["forwards"]==3748+rec["discarded_forwards"]==3779
        for model,h in rec["weights"].items():
            assert sha(ROOT/model/"policy-096.pt")==h
    else:
        assert m["entry"]==source and m["calls"]==2212 and m["forwards"]==3748
    assert m["value_steps"]==1920 and m["updates"]<=192 and m["seconds"]<3300
    assert max(p[-1] for p in m["progress"])<750_000_000
    for model,(checks,initial,cfg) in zip(MODELS,m["checks"]):
        assert len(checks)==2 and cfg["horizon"]==1 and cfg["seed"]==model
        for check in checks:
            v = check["batch"]
            folder = OLD/str(model)
            assert check["sha"]==sha(folder/f"policy-{v:03}.pt")
            ref = read(folder/f"eval-{v:03}.json")["rows"][0]
            assert ref["steps"][0]==check["row"]["steps"][0]
        for j in STEPS:
            x = torch.load(ROOT/str(model)/f"policy-{j:03}.pt",map_location="cpu",weights_only=True)
            assert x["software"]==m["software"] and x["source"]==m["sha"] and x["step"]==j
            assert x["cfg"]==cfg and x["origin"] is None
            if not j:
                assert x["digest"]==initial
                for k in ("log_odds","spread","log_scale"):
                    assert not torch.count_nonzero(x["state"]["actor"][k])
    flows,frames,seen = {},{},{}
    def verify(rows,seeds):
        assert [r["seed"] for r in rows]==seeds
        for r in rows:
            key = r["seed"]
            assert len(r["steps"])==1
            z = outcome(r["steps"],1)
            assert (r["f"],r["status"],r["n"],r["area"],r["pending"])==(
                    z.failure,z.status,z.arrivals,z.area,z.pending)
            s = r["steps"][0]
            assert math.isfinite(s["lp"]) and s["lp"]<=1e-9 and matrix(r).any(1).all()
            assert frames.setdefault(key,s["exogenous"])==s["exogenous"]
            pair = s["fingerprint"],z.arrivals
            assert flows.setdefault((key,s["report"]["time"]),pair)==pair
            record = (s["report"],s["risk"],s["fingerprint"])
            assert seen.setdefault((key,s["packed"]),record)==record
    ev,train = {},{}
    updates = 0
    for model in MODELS:
        folder = ROOT/str(model)
        test,series = {},[]
        for tag in ["equal",*TAGS]:
            path = (ROOT/"12401" if tag=="equal" else folder)/f"eval-{tag}.json"
            groups = read(path)["groups"]
            assert len(groups)==2
            for g in groups:
                verify(g,TEST)
            test[tag] = groups[0]+groups[1]
        ev[model] = test
        for j in range(1,97):
            item = read(folder/f"train-{j:03}.json")
            start = FIRST+8*(j-1)
            verify(item["rows"],list(range(start,start+8)))
            stats = item["stats"]
            assert stats["error"]<1e-8
            updates += int(stats["updated"])
            series.append(item)
        train[model] = series
    assert updates==m["updates"]
    assert len(frames)==768+16 and not set(TEST).intersection(range(FIRST,FIRST+768))
    files = [*ROOT.glob("*.json"),*ROOT.glob("12*/*.json"),*ROOT.glob("12*/*.pt")]
    return m,ev,train,digest(ROOT,files)


def fmt(x):
    return "—" if x is None else f"{x:.2f}"


def table(out,title,head,rows,note):
    out.extend(["## "+title,"",note,"","|"+head+"|","|"+"---|"*len(head.split("|"))])
    for row in rows:
        assert len(row)==len(head.split("|"))
        out.append("|"+"|".join(map(str,row))+"|")
    out.append("")


def history(out):
    old = ROOT.parent/"REBUILD126"
    h = digest(old,old.rglob("*.json"))
    assert h in Path("research/REBUILD126/EVIDENCE.md").read_text(encoding="utf8")
    data = []
    for m in MODELS:
        for mode in ("prior","zero"):
            groups = []
            for tag in ("init","best"):
                f = read(old/f"{m}-{mode}"/f"eval-{tag}.json")
                groups.append({r["seed"]:r["steps"][0] for r in f["rows"]})
            a,b = groups
            assert a.keys()==b.keys() and len(a)==24
            ids = [s for s in a if not a[s]["risk"]["reason"] and not b[s]["risk"]["reason"]]
            assert all(a[s]["fingerprint"]==b[s]["fingerprint"] for s in ids)
            data.append([m,"原" if mode=="prior" else "零",f["batch"],len(ids),
                         *[fmt(1000*np.median([r[i]["risk"]["area"]/r[i]["report"]["arrived"] for i in ids]))
                           for r in groups]])
    table(out,"历史起点复核","组|126 初值|保留批|共同走满|第 0 批|保留批时延",data,
          f"126 的 24 个检验场景只取第一期，限双方共同走满的中位数。原始训练含保持，不能拼到新曲线上。旧 JSON 摘要 `{h}`。")


def describe(out,ev,train):
    results,actions,comparisons,blocks,params,nearest,changes = ([] for _ in range(7))
    curves = []
    for model in MODELS:
        g = ev[model]
        for t in ["equal","prior",*map(str,STEPS),"scalars","graph"]:
            if t=="equal" and model!=MODELS[0]:
                continue
            r = g[t]
            a = summarize(r)
            info = action(r)
            results.append([model if t!="equal" else "共用",label(t),a["risk"],a["severe"],a["good"],
                            *[fmt(a[k]) for k in ("mean","completed","q1","median","q3","p90","share")]])
            hamming = [np.count_nonzero(matrix(x)!=matrix(y)) for x,y in zip(r[:16],r[16:])]
            actions.append([model if t!="equal" else "共用",label(t),fmt(info["copies"]),fmt(info["halves"]),
                            fmt(info["single"]),info["unique"],fmt(info["bits"]),fmt(np.mean(hamming))])
            if t.isdecimal():
                curves.append(dict(model=model,step=int(t),**a,**info))
        for a,b in CONTRAST:
            z = paired(g[a],g[b])
            comparisons.append([model,label(a),label(b),"/".join(map(str,z["stops"])),
                                "/".join(map(str,z["bad"])),z["n"],fmt(z["delta"]),
                                f'{z["wins"]}/{z["losses"]}/{z["ties"]}',fmt(z["dropmin"]),fmt(z["dropmax"]),
                                z["edge"],fmt(z["edgegap"]),z["sub"],fmt(z["subgap"]),"是" if z["passed"] else "否"])
        for start in range(0,96,16):
            series = train[model][start:start+16]
            r = [x for batch in series for x in batch["rows"]]
            stats = [batch["stats"] for batch in series]
            a,info = summarize(r),action(r)
            blocks.append([model,f"{start+1}–{start+16}",a["risk"],a["severe"],a["good"],
                           fmt(a["mean"]),fmt(a["median"]),fmt(info["copies"]),fmt(info["bits"]),
                           *[sum(s["norms"][i]>1e-12 for s in stats) for i in range(3)],
                           f'{np.median([s["graph_gradient"] for s in stats]):.4f}'])
        for i,j in zip(STEPS,STEPS[1:]):
            s = train[model][j-1]["stats"]
            params.append([model,j,fmt(s["log_odds"]),fmt(s["spread"]),
                           " / ".join(map(fmt,s["log_scale"])),
                           *[f'{s[k]:.5f}' for k in ("graph_norm","graph_distance","graph_interval")]])
            x,y = g[str(i)],g[str(j)]
            h = [np.count_nonzero(matrix(a)!=matrix(b)) for a,b in zip(x,y)]
            changes.append([model,f"{i} → {j}",sum(v>0 for v in h),fmt(np.mean(h)),
                            fmt(np.median(h)),fmt(np.mean([abs(r["steps"][0]["lp"])/np.log(2) for r in y]))])
        for t in ("0","24","48","96"):
            rows,reference = [],[]
            for i in range(32):
                r = g[t][i]
                available = [x[i] for x in g.values() if not x[i]["f"]]
                if r["f"] or not available:
                    continue
                rows.append(r)
                reference.append(min(available,key=d))
            gaps = [d(a)-d(b) for a,b in zip(rows,reference)]
            ordinary = [v for v,r in zip(gaps,rows) if d(r)<1000]
            nearest.append([model,t,len(gaps),sum(v>0 for v in gaps),fmt(np.median(gaps) if gaps else None),
                            len(ordinary),fmt(np.median(ordinary) if ordinary else None)])
    table(out,"固定 16 场景的首期结果","初始化|批或对照|停算|严重|低于一秒|分摊|完成均值|Q1|中位|Q3|P90|严重占比 %",results,
          "每行 32 次，等分数两组共用。严重含停算或分摊至少十秒。后七列只取各行走满项。严重占比为走满项中严重样本的时延增量占比，不含停算。分位数是按图计算。")
    table(out,"实际动作分布","组|批或对照|副本数|跨两半行数|单份行数|不同矩阵|自信息 bit|同场景两抽不同位",actions,
          "跨两半指同一阶段在前 16 和后 16 个节点均有副本。自信息为负的以 2 为底的整图对数概率。不同矩阵为 32 张中去重数。其余各列为均值。矩阵共 704 位。")
    table(out,"配对方向","组|参照|比较|停算增/消|严重增/消|完整|合并差|场景胜/负/平|剔一最小|剔一最大|边界对|边界差|均达标对|均达标差|本组通过",comparisons,
          "差均为参照减比较，正值表示比较方更快。完整取共同走满，按请求合并。整场景两次均可比才计胜负。剔一列每次去掉一个完整场景。边界要求双方末期在途请求已历时间和均小于 7200 请求·秒。均达标指双方都低于一秒。各子集分母不同。")
    table(out,"训练过程","组|批|停算|严重|低于一秒|分摊|中位|副本数|自信息 bit|停算梯度|时延梯度|计数梯度|图梯度中位",blocks,
          "每段 16 批共 128 张图，输入为新训练场景。梯度前三列为相应梯度向量范数大于 1e−12 的批次数。图梯度为组合后分配到图网络的梯度二范数。")
    table(out,"参数变化","组|批|分量加权|复制加分|五层对数缩放|图参数范数|距第 0 批|距上个观察批",params,
          "前七个标量从零开始。图参数拼接后以欧氏距离核对变化，不跨初始化比较参数对齐。")
    table(out,"相同输入和随机数的动作变化","组|批次|变图数|不同位均值|不同位中位|后者自信息 bit",changes,
          "每次比较 32 对。分层路径一旦改变，后续随机数的用途也可能不同。变图数不直接等于分布距离。")
    table(out,"与已经观察到的更快部署比较（补充分析）","组|批|走满|另有更快图|差距中位|低于一秒|该子集差距中位",nearest,
          "固定场景、重复号和初始化，事后取七个观察批与四个对照中已经走满的最低分摊。差距为该批减去此最低值。只回答有没有更快的已知图，有事后挑选优势，无法作为上线收益、最优值或可执行策略。")
    return curves


def individual(out,ev):
    for m in MODELS:
        rows = []
        names = ["equal","prior",*map(str,STEPS),"scalars","graph"]
        def cell(r):
            if r["f"]:
                s = r["steps"][0]
                return f'停{s["risk"]["reason"]}({s["report"]["time"]:.1f})'
            return fmt(d(r))
        for i in range(32):
            rows.append([TEST[i%16],1+i//16,*[cell(ev[m][t][i]) for t in names]])
        table(out,f"{m} 逐场景","场景|重复|"+"|".join(label(t) for t in names),rows,
              "格内为分摊毫秒。停算列原因码及触发秒数，未补完整值。两组等分数列为同一份结果。")


def placement(out,ev):
    data,stages = [],[]
    for model,g in ev.items():
        for t in ("0","prior","24","48","72","96","scalars","graph"):
            rows = g[t]
            counts = np.stack([matrix(r).sum(1) for r in rows])
            single = counts==1
            bad = np.array([severe(r) for r in rows])
            def rate(mask):
                return f"{int(bad[mask].sum())}/{int(mask.sum())}" if mask.any() else "—"
            data.append([model,label(t),*[fmt(counts[:,ind].sum(1).mean())
                                         for ind in (ROW==0,(ROW>0)&(ROW<4),ROW>=4)],
                         rate(~single.any(1)),rate(single.any(1))])
            stages.append([model,label(t),*map(int,single.sum(0))])
    table(out,"按阶段检查副本分配（补充分析）","组|批或对照|标准化|索引|核验|无单份时严重/图|有单份时严重/图",data,
          "前三个数为每图各类阶段的副本数均值。右侧两列依是否有任一阶段只部署一份分组。位置、部署量和环境同时变化，不能作单独因果解释。")
    table(out,"只有一份副本的图数（补充分析）","组|批或对照|"+"|".join(map(str,range(22))),stages,
          "每列对应从 0 起的阶段编号，每行分母 32。每张图可在多列计数。")


def chart(curves):
    """Local, dependency-free interactive chart. Values stay in the run directory."""
    html = """<!doctype html><html lang="zh-CN"><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>REBUILD132 · 首装训练与固定场景检验</title>
<style>
body{background:#eff3f5;color:#172b39;font:16px/1.6 "Microsoft YaHei",sans-serif;margin:0}
main{max-width:1000px;margin:auto;padding:26px} h1{font-size:clamp(23px,4vw,36px);margin:3px 0}
small{color:#476474;letter-spacing:.12em}p{color:#48606e;margin:10px 0}
section{background:white;border:1px solid #dae3e8;border-radius:14px;padding:18px 24px;margin:18px 0}
button{border:1px solid #d0dfe4;background:white;color:#193c51;padding:8px 13px;border-radius:7px;margin:3px;font:inherit;cursor:pointer}
button[aria-pressed=true]{background:#14364c;color:white}svg{width:100%;height:auto;display:block}
text{font:15px sans-serif;fill:#526978}table{border-collapse:collapse;width:100%;text-align:right;font-variant-numeric:tabular-nums}
td,th{padding:8px;border-bottom:1px solid #e4ecf1}tr:hover{background:#f3f8fa}
strong{margin-right:16px}.one{color:#007977}.two{color:#b5451f}
</style><main><small>REBUILD132　/　固定 16 场景 × 每场景 2 次</small>
<h1>从随机权重开始，首装能力怎样变化？</h1>
<p>每个点对应同一组场景和随机数。折线只连接实测点，中间批次没有评价。首装窗口为两小时。</p>
<section><div id="menu"></div><p id="note"></p><strong class="one">● 12401</strong>
<strong class="two">◆ 12402</strong><svg viewBox="0 0 900 380" role="img" aria-label="按更新批次比较两个初始化"></svg>
<div style="overflow:auto"><table><thead><tr><th>批次</th><th>12401</th><th>停算</th><th>12402</th><th>停算</th></tr></thead><tbody></tbody></table></div></section>
<p>32 次抽样共用 16 个场景。停算样本没有完整时延。走满集合会随训练变化，请结合严重次数、停算和研究报告中的共同走满对照判读。这里没有使用两周结清值。</p></main>
<script>
const rows=DATA,steps=[0,8,16,24,48,72,96],menu=document.querySelector('#menu');
const metrics=[
['median','时延中位数','每张图的单期分摊时延，取走满图的中位数，单位为毫秒。'],
['mean','合并分摊','走满样本的已发生总时延除以总到达数，单位为毫秒。'],
['severe','严重次数','停算或分摊至少 10 秒，分母为 32 次。'],
['risk','停算次数','引擎触发风险停止推进的次数，分母为 32 次。'],
['good','低于一秒','走满且分摊时延低于一秒的次数，分母为 32 次。'],
['copies','副本数量','全部 32 张图的副本总数均值。'],
['bits','自信息','每张图负对数概率的样本均值，单位为比特。']];
function draw(i){
const [key,name,note]=metrics[i];document.querySelector('#note').textContent=note;
[...menu.children].forEach((b,j)=>b.setAttribute('aria-pressed',j===i));
const a=rows.filter(x=>x.model===12401),b=rows.filter(x=>x.model===12402);
const count=['severe','risk','good'].includes(key),top=count?32:Math.max(...rows.map(r=>r[key]))*1.10;
const f=v=>v==null?'—':count?v:v.toFixed(2),X=v=>90+v*8,Y=v=>320-290*v/top;
let out='';
for(let k=0;k<=4;k++){let v=top*k/4,y=Y(v);out+=`<path stroke="#d7e1e5" d="M90 ${y}H858"/><text text-anchor="end" x="80" y="${y+5}">${Math.round(v)}</text>`}
for(let j of steps)out+=`<text text-anchor="middle" x="${X(j)}" y="344">${j}</text>`;
out+='<text x="455" y="375">训练批次</text>';
for(let [k,g] of [a,b].entries()){
 let col=k?'#b5451f':'#007977';
 out+=`<polyline fill="none" stroke="${col}" stroke-width="3" points="${g.map(r=>[X(r.step),Y(r[key])].join(' '))}"/>`;
 for(let r of g)out+=`<g transform="translate(${X(r.step)} ${Y(r[key])})" fill="${col}" stroke="white" stroke-width="1.5"><title>${r.model} · 第 ${r.step} 批 · ${f(r[key])}</title>${k?'<path d="M0 -7L7 0L0 7L-7 0Z"/>':'<circle r="6"/>'}</g>`;
}
document.querySelector('svg').innerHTML=out;
document.querySelector('tbody').innerHTML=steps.map((v,j)=>`<tr><td>${v}</td><td class="one">${f(a[j][key])}</td><td>${a[j].risk}</td><td class="two">${f(b[j][key])}</td><td>${b[j].risk}</td></tr>`).join('');
}
metrics.forEach(([k,name],i)=>{let b=document.createElement('button');b.textContent=name;b.onclick=()=>draw(i);menu.append(b)});draw(0);
</script></html>"""
    (ROOT/"curves.html").write_bytes(html.replace("DATA",json.dumps(curves,allow_nan=False)).encode("utf8"))


def main():
    if not __debug__:
        raise RuntimeError("assertions required")
    m,ev,train,h = load()
    out = ["# REBUILD132　从随机初始化到第 96 批的证据","",
           f'执行提交 `{m["sha"]}`。[事前协议](PROTOCOL.md)及[报表脚本](../../tests/report_rebuild132.py)。',
           "分摊是本期已发生时延除以到达数，完成均值只按已完成数合并。时延和差值均为毫秒。"
           "原加分使用未训练图网络加 5.5，保留标量使用初始随机图网络和末批七个标量，保留图网络使用末批图网络和零标量。",""]
    curves = describe(out,ev,train)
    placement(out,ev)
    history(out)
    individual(out,ev)
    if "recovery" in m:
        out.extend(["## 补跑说明","",f'补跑提交 `{m["recovery"]["sha"]}`。第一组最后一项的 30 次推进未落盘，另有 1 张在推进限制触发前已生成。只补这一项 32 次，未更新权重。去重后证据对应 2212 次推进、3748 次策略前向。',""])
    error = max(x["stats"]["error"] for series in train.values() for x in series)
    out.extend(["## 核验","",
                f'共 {m["calls"]} 次推进、{m["forwards"]} 次策略前向（含重算）、{m["updates"]} 次实际策略更新和 {m["value_steps"]} 次价值更新。训练整图对数概率最大复算偏差 {error:.5g}。'
                f'用时 {m["seconds"]:.1f} 秒。末次清单记录 {m["size"]} 字节。',"",
                f'引擎 SHA-256 `{m["software"]["engine"]}`。根目录和两组目录中 JSON 及两组 PT 文件按路径排序，每行相对路径（正斜杠）、空格、文件 SHA-256、LF，合并 SHA-256 `{h}`。'])
    (OUT/"EVIDENCE.md").write_bytes(("\n".join(out)+"\n").encode("utf8"))
    chart(curves)


if __name__=="__main__":
    main()
