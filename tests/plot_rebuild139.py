"""Offline inspector. All predictions and outcomes come from the frozen evaluation."""
import json
import numpy as np

from report_rebuild139 import load,check_models,TEST,ROOT,DATA,prev,read_catalog,NAMES,SEEDS

PAGE = """<!doctype html><html lang="zh-CN"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Agent-D 位置学习 · REBUILD139</title>
<style>
*{box-sizing:border-box}body{margin:0 auto;padding:24px 16px;max-width:1080px;background:#f4f7fa;color:#1d3548;font:16px/1.55 system-ui,"Microsoft YaHei",sans-serif}
h1{font-size:clamp(23px,4vw,33px);margin:8px 0}h2{font-size:20px;margin:0 0 8px}small{color:#11695e;letter-spacing:.1em;font-weight:bold}
section{background:white;margin:14px 0;border:1px solid #d8e1e8;padding:18px;border-radius:12px}
nav{display:flex;gap:14px;flex-wrap:wrap;align-items:center}
p{color:#496071;margin:6px 0 12px}button,select{padding:6px;color:#164a56;background:white;border:1px solid #9ab1c1;font:inherit;border-radius:6px}
button{cursor:pointer}.row{display:grid;grid-template-columns:minmax(6em,1fr) 3fr 6em;align-items:center;gap:8px;margin:10px 0;font-variant-numeric:tabular-nums}
.bar{height:14px;border-radius:3px;background:#e9eff5;position:relative}.bar:after{content:'';position:absolute;left:50%;width:2px;height:22px;top:-4px;background:#425567}
.bar div{height:100%;border-radius:3px}b{text-align:right}table{border-collapse:collapse;min-width:630px;width:100%;text-align:right;font-variant-numeric:tabular-nums}
th,td{padding:8px;border-bottom:1px solid #deebf1}td:first-child,th:first-child{text-align:left}.scroll{overflow:auto}
#pairhead{color:#11695e}#counter{font-size:14px;color:#466071}#inline{background:#eaf4f4;padding:12px;border-radius:6px}
</style>
<small>REBUILD139　 /　 384 个独立场景</small>
<h1>固定副本数量后，能选中较快的部署吗？</h1>
<p>每个场景共用一张起图 A，分别与四张交换图 B 比较。两图各走两小时。所有概率按初始化等权平均，竖线标出等概率选择。</p>
<section><nav><label>查看 <select id="subset"><option>双方走满</option><option>双方低于一秒</option><option>仅一方严重</option><option>双方严重</option></select></label>
<span id="counter"></span></nav><div id="whole"></div><p>横条显示选快概率。各子集依据事后结果划分，推理时无法预知分组。</p></section>
<section><h2>逐对查看</h2><nav><label>场景与交换 <select id="pick"></select></label><button id="prev">上一对</button><button id="next">下一对</button></nav>
<p>按两图时延差绝对值从大到小排列。节点与阶段从 1 编号。</p>
<h2 id="pairhead"></h2><div id="inline"></div><div id="local"></div></section>
<section><h2>哪处资源的驻留时间变化最大？</h2>
<p id="resource"></p><div class="scroll"><table><thead><tr><th>指标</th><th>A 预测</th><th>A 实测</th><th>B 预测</th><th>B 实测</th><th>预测 B−A</th><th>实测 B−A</th></tr></thead><tbody id="detail"></tbody></table></div>
<p>预测来自流量与共享监督组。负载为每秒送入的工作量与容量之比，共享比例为至少两个请求同时使用该资源的时间占比。最大变化资源按实测结果定位，仅供事后检查。</p></section>
<script>
const {rows,labels}=DATAHERE, el=id=>document.getElementById(id),fmt=n=>n.toFixed(3);
let list=[];
function bars(values){
 return values.map((p,j)=>'<div class="row"><span>'+labels[j]+'</span><div class="bar"><div style="width:'+p*100+'%;background:'+(p>=.5?'#198473':'#c5633e')+'"></div></div><b>'+(p*100).toFixed(2)+'%</b></div>').join('')
}
function detail(){
 let r=list[el('pick').selectedIndex];if(!r)return;
 el('pairhead').textContent=r.move;
 el('inline').textContent='每名到达请求分摊的已发生时延　A '+fmt(r.ms[0])+' ms　 /　 B '+fmt(r.ms[1])+' ms　 ·　以下为选择较快图 '+(r.ms[0]<r.ms[1]?'A':'B')+' 的概率';
 el('local').innerHTML=bars(r.hit);
 el('resource').textContent=r.who+'，在该资源上每名到达请求分摊的驻留时间由 '+fmt(r.stay[0])+' ms 变为 '+fmt(r.stay[1])+' ms。';
 el('detail').innerHTML=r.items.map(([a,b,c,d],i)=>'<tr><td>'+['负载','共享比例'][i]+'</td>'+[a,b,c,d,c-a,d-b].map(x=>'<td>'+fmt(x)+'</td>').join('')+'</tr>').join('')
}
function show(){
 let idx=el('subset').selectedIndex;list=rows.filter(r=>!idx||r.cat==idx);
 el('counter').textContent=list.length+' 对，'+new Set(list.map(r=>r.id.split(' ')[0])).size+' 个场景';
 el('whole').innerHTML=bars(labels.map((_,j)=>list.reduce((sum,r)=>sum+r.hit[j],0)/list.length));
 el('pick').innerHTML=list.map(r=>'<option>'+r.id+'</option>').join('');
 el('pick').selectedIndex=0;detail()
}
el('pick').onchange=detail;el('subset').onchange=show;
function move(k){el('pick').selectedIndex=(el('pick').selectedIndex+k+list.length)%list.length;detail()}
el('prev').onclick=()=>move(-1);el('next').onclick=()=>move(1);show()
</script></html>"""


def main():
    t = load()
    group,_,_ = check_models(t)
    p = np.stack([np.mean([a.expected for a in v],0) for v in group.values()],-1)
    labels = [NAMES[arm] for arm in group]
    cat = read_catalog(prev.configure())
    data = []
    for seed in SEEDS:
        with np.load(ROOT/f"{seed}-sharing/predict.npz") as f:
            data.append([f["load"],f["shared"]])
    model = np.mean(data,0)
    rows = []
    for i,s in enumerate(TEST):
        d = prev.read(DATA/f"{s}-0.json")
        x = [prev.unpack(r["steps"][0]["packed"]).astype(int) for r in d["rows"]]
        with np.load(DATA/f"{s}-0.npz") as f:
            stay = f["residence"]*1000/t.n[i,0,0]
        for j in range(4):
            if not t.full[i,j] or not t.gap[i,j]:
                continue
            k = int(abs(stay[0]-stay[j+1]).argmax())
            if k<32:
                who = f"节点 {k+1} 的 CPU"
            else:
                u,v,_ = cat.links[k-32]
                who = f"有向链路 {int(u)+1} → {int(v)+1}"
            hit = p[i,j] if t.gap[i,j]>0 else 1-p[i,j]
            delta = x[j+1]-x[0]
            moves = [f"阶段 {h+1} 从节点 {delta[h].argmin()+1} 到 {delta[h].argmax()+1}"
                     for h in np.where(delta.any(1))[0]]
            items = [[float(v) for a in (0,j+1) for v in (model[l,i,a,k],t.labels[l+1][i,a,k])]
                     for l in range(2)]
            rows.append(dict(id=f"{s} · 第 {j+1} 对",who=who,ms=t.ms[i,j].tolist(),hit=hit.tolist(),
                             move="，".join(moves),stay=stay[[0,j+1],k].tolist(),items=items,
                             cat=1 if t.low[i,j] else 2 if t.cross[i,j] else 3 if t.bad[i,j].all() else 4))
    rows.sort(key=lambda r:-abs(r["ms"][0]-r["ms"][1]))
    assert all(any(r["cat"]==k for r in rows) for k in [1,2,3])
    data = json.dumps(dict(rows=rows,labels=labels),ensure_ascii=False,allow_nan=False)
    (ROOT/"flows.html").write_text(PAGE.replace("DATAHERE",data),encoding="utf8")


if __name__=="__main__":
    main()
