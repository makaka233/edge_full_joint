"""Render measured deployment changes, no network calls."""
import json
from pathlib import Path

PAGE = """<!doctype html><html lang="zh-CN"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>REBUILD138 · 同一位置与四条请求流</title>
<style>
*{box-sizing:border-box}body{background:#f1f5f7;color:#143245;margin:auto;max-width:1090px;padding:28px 20px;font:16px/1.55 system-ui,'Microsoft YaHei',sans-serif}
small{letter-spacing:.1em;color:#126654;font-weight:700}h1{font-size:clamp(22px,3vw,32px);margin:7px 0}h2{font-size:20px;margin:0 0 8px}
p{margin:6px 0 15px;color:#496071}section{margin:15px 0;padding:20px;border-radius:12px;background:white;border:1px solid #dfe7ea}
nav,.buttons{display:flex;flex-wrap:wrap;gap:10px;margin:10px 0}select,button{background:white;border-radius:7px;border:1px solid #a7bac6;color:inherit;padding:6px;font:inherit}
button{cursor:pointer;color:#146458}table{width:100%;text-align:right;min-width:650px;border-collapse:collapse;font-variant-numeric:tabular-nums}
th,td{padding:9px 6px;border-bottom:1px solid #e2e8ec}td:first-child,th:first-child{text-align:left}
.scroll{overflow-x:auto}tr.active{background:#e5f6f2}.selected{color:#0b665c}label{white-space:nowrap}
#why{padding:10px;background:#f0f6fa;border-radius:7px;margin:12px 0}svg{min-width:680px;display:block;width:100%}.note{font-size:14px}
</style><small>REBUILD138　/　固定首装观测</small>
<h1>同一次换址，换条请求流还会更快吗？</h1>
<p>每个场景固定五张图与算力。A 是起图，B 只交换两个阶段各一份副本。四条流中，A 和 B 使用配对请求，分别运行两小时。</p>
<div class="buttons"><button id="large">严重积压 · 076</button><button id="chain">下游改派 · 068</button><button id="normal">低时延对照 · 030</button><button id="flip">快慢翻转示例</button></div>
<nav><label>场景 <select id="seed"></select></label><label>交换 <select id="pair"></select></label><label>详查请求流 <select id="flow"></select></label></nav>
<section><h2 id="heading"></h2><div id="why"></div><div class="scroll"><table>
<thead><tr><th>请求流</th><th>A 分摊 ms</th><th>B 分摊 ms</th><th>快方</th><th>A 期末在途</th><th>B 期末在途</th></tr></thead><tbody id="streams"></tbody></table></div></section>
<section><h2>时延差来自哪个过程？</h2><p class="note">单位为毫秒。正数表示 B 更快。各项共用一条线性刻度，具体数值在右侧。</p>
<div id="chart" class="scroll"></div>
<p id="resource" class="selected"></p><div class="scroll"><table><thead><tr><th>图</th><th>阶段次数</th><th>全资源需时 s</th><th>忙碌 s</th><th>共享 s</th><th>分摊驻留 ms</th></tr></thead><tbody id="local"></tbody></table></div>
<p class="note">先比较较慢图与较快图，找驻留减少最多的资源，再找其上工作量降幅最大的阶段。阶段次数是 CPU 派发或实际进入该链路的次数。全资源需时按各阶段提交的工作合计除以容量。每期 7200 秒，提交工作可以超过这一容量。行号和节点号从 1 开始。</p>
</section>
<section><h2>改变参考输入，模型如何选？</h2><p>只看两种输入下选择 B 的概率。四条未来请求流在首装时不可见，因而概率相同。</p>
<div class="scroll"><table><thead><tr><th>初始化与读出</th><th>输入 A</th><th>输入 B</th><th>平均</th></tr></thead><tbody id="scores"></tbody></table></div>
<p class="note">本页仅为旧场景诊断。独立检验和完整统计见同轮报告。首期分摊包含期末在途已历时间，无法替代长期结清。</p></section>
<script>
const data=PAYLOAD;
const el=x=>document.getElementById(x),fmt=(x,n=3)=>Number(x).toFixed(n);
const options=arr=>arr.map(x=>'<option>'+x+'</option>').join('');
el('seed').innerHTML=options(Object.keys(data));el('pair').innerHTML=options([1,2,3,4]);el('flow').innerHTML=options([0,1,2,3]);
const order=['12401 · 八维','12401 · 逐位置','12402 · 八维','12402 · 逐位置'];
function row(arr,cls=''){return '<tr class="'+cls+'"><td>'+arr.join('</td><td>')+'</td></tr>'}
function plot(a){
 const labels=['CPU 服务','CPU 共享','有线服务','有线共享','无线接入'];
 const max=Math.max(...a.map(Math.abs),1e-10);
 let g='<svg viewBox="0 0 810 190" role="img" aria-label="分摊时延差分解"><path d="M386 5 V185" stroke="#8397a6"/>';
 a.forEach((v,j)=>{const w=Math.abs(v)/max*255,y=10+36*j;
 g+='<rect x="'+(v>=0?386:386-w)+'" y="'+y+'" height="18" width="'+w+'" fill="'+(v>=0?'#087a69':'#c96329')+'"/>';
 g+='<g font-size="15" fill="#143245"><text x="8" y="'+(y+15)+'">'+labels[j]+'</text><text text-anchor="end" x="800" y="'+(y+15)+'">'+fmt(v,4)+'</text></g>';});
 el('chart').innerHTML=g+'</svg>';
}
function show(){
 let seed=el('seed').value,j=+el('pair').value-1,i=+el('flow').value;
 const item=data[seed][j],flows=item.flows,x=flows[i];
 el('heading').textContent=seed+' · 第 '+(j+1)+' 次交换';
 el('why').textContent=item.move.join('　');
 el('streams').innerHTML=flows.map((f,h)=>row([h,fmt(f.a),fmt(f.b),f.a>f.b?'B':f.a<f.b?'A':'平',f.pa,f.pb],i===h?'active':'')).join('');
 plot(x.parts);
 const u=x.local[0];
 el('resource').textContent='请求流 '+i+'　资源 '+u[0]+'　阶段 '+u[2]+'　（链路括号内为 Mbps）';
 el('local').innerHTML=x.local.map((r,k)=>row([k?'B':'A',r[3],...r.slice(5).map(y=>fmt(y))])).join('');
 el('scores').innerHTML=item.prob.map(([a,b],k)=>row([order[k],fmt(100*a)+'%',fmt(100*b)+'%',fmt(50*(a+b))+'%'])).join('');
}
function pick(s,j){el('seed').value=String(s);el('pair').value=String(j);el('flow').value='0';show()}
for(let k of ['seed','pair','flow'])el(k).onchange=show;
el('large').onclick=()=>pick(137791076,2);el('chain').onclick=()=>pick(137791068,1);el('normal').onclick=()=>pick(137791030,3);
el('flip').onclick=()=>{for(let s in data){let j=data[s].findIndex(x=>x.flows.some(a=>a.a<a.b)&&x.flows.some(a=>a.a>a.b));if(j>=0){pick(s,j+1);return}}};
pick(137791076,2);
</script></html>"""


def write_chart(root,data):
    assert len(data)==96 and all(len(g)==4 for g in data.values())
    (Path(root)/"positions.html").write_text(
        PAGE.replace("PAYLOAD",json.dumps(data,allow_nan=False,ensure_ascii=False)),encoding="utf8")

def main():
    import numpy as np
    from report_rebuild138_physics import (ROOT,OLD,REPLAY,LIB,load_library,read_catalog,
                                           unpack,read,load,contributions,bottleneck,checked)
    cat = read_catalog(load_library(LIB))
    preds = []
    for m in (12401,12402):
        for folder,tag in ((OLD,"eight"),(ROOT,"position")):
            preds.append({r["seed"]:r["p"] for r in read(folder/f"{m}-{tag}/eval-4.json")})
    data = {}
    for seed in REPLAY:
        data[seed] = []
        scenarios = [load(seed,i) for i in range(4)]
        for i,(d,r) in enumerate(scenarios):
            checked(d,r,seed,i)
        xs = [unpack(t["steps"][0]["packed"]) for t in scenarios[0][0]["rows"]]
        for j in range(1,5):
            change = xs[j].astype(int)-xs[0]
            move = [f"第 {h+1} 行　节点 {change[h].argmin()+1} → {change[h].argmax()+1}"
                    for h in np.where(change.any(1))[0]]
            assert len(move)==2
            prob = [[p[seed][k][j-1] for k in range(2)] for p in preds]
            flows = []
            for d,r in scenarios:
                a,b = d["rows"][0],d["rows"][j]
                assert a["n"]==b["n"] and not a["f"] and not b["f"]
                n = a["n"]
                parts = contributions(r,j,n)
                if a["area"]>=b["area"]:
                    loc = bottleneck(d,r,j,cat)
                else:
                    rev = {k:v[[j,0]] for k,v in r.items()}
                    flip = dict(d,rows=[b,a])
                    loc = bottleneck(flip,rev,1,cat)[::-1]
                flows.append(dict(a=a["area"]*1000/n,b=b["area"]*1000/n,
                                  pa=a["pending"],pb=b["pending"],parts=parts.tolist(),local=loc))
            data[seed].append(dict(move=move,prob=prob,flows=flows))
    write_chart(ROOT,data)


if __name__=="__main__":
    main()
