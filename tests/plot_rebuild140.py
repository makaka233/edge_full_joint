"""Read measured placements and show which cells changed on the path."""
import json

import numpy as np

from report_rebuild140 import ROOT,prev,TEST,SEEDS,unpack,key,LABELS

PAGE = """<!doctype html><html lang="zh-CN"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>REBUILD140 · 部署矩阵逐轮检查</title>
<style>
*{box-sizing:border-box}body{margin:auto;padding:24px 16px 50px;max-width:1120px;color:#183647;background:#f2f5f8;font:16px/1.5 system-ui,'Microsoft YaHei',sans-serif}
small{font-weight:700;color:#116d66;letter-spacing:.12em}h1{font-size:clamp(23px,3.3vw,34px);margin:5px 0}
h2{font-size:19px;margin:0 0 12px}section{margin:16px 0;padding:18px;border:1px solid #d8e1e6;border-radius:10px;background:#fff}
nav{display:flex;gap:12px;flex-wrap:wrap;align-items:center}select,button{background:white;color:inherit;font:inherit;padding:6px;border-radius:6px;border:1px solid #afbec9}
button{cursor:pointer}p{color:#52687a;margin:6px 0 14px}table{text-align:right;border-collapse:collapse;min-width:695px;width:100%;font-variant-numeric:tabular-nums}
td,th{border-bottom:1px solid #e0e7eb;padding:8px}td:first-child,th:first-child{text-align:left}.sel{background:#e5f5f2}
.scroll{overflow-x:auto}svg{min-width:760px;width:100%;display:block}svg text{fill:#435e71;font-size:13px}
#status{padding:11px 14px;background:#edf4f7;margin:12px 0;border-radius:7px}i{display:inline-block;width:13px;height:13px;margin-right:5px;border-radius:3px}label{white-space:nowrap}
</style><small>AGENT-D　/　REBUILD140</small>
<h1>从起图到第五轮，哪些副本换了位置？</h1>
<p>同一场景中，所有方法共享起图、算力和请求。五轮是一次部署生成中的内部步骤。灰色格为空，彩色格表示相对起图的位置变化。</p>
<nav><label>场景 <select id="scene"></select></label><button id="back">上一个</button><button id="forward">下一个</button>
<label>初始化 <select id="model"></select></label></nav>
<section><h2>独立测量结果</h2><div class="scroll"><table>
<thead><tr><th>方案</th><th>完成均值 ms</th><th>分摊均值 ms</th><th>期末在途</th><th>移动副本</th><th>状态</th></tr></thead>
<tbody id="stats"></tbody></table></div>
<p>分摊均值含未完成请求截至期末已发生的时间。停算不填补剩余时间。严重包括停算或分摊达到十秒。</p></section>
<section><nav><label>生成路径 <select id="arm"></select></label>
<label>第 <select id="depth"></select> 轮</label>
<span><i style="background:#43667f"></i>原位</span><span><i style="background:#0b947e"></i>新增位置</span><span><i style="background:#ce734a"></i>移出位置</span></nav>
<div id="status"></div><div class="scroll" id="matrix"></div>
<p>列为节点，行为服务阶段，最右侧为该阶段不变的副本数。每行新增与移出数量一致。独立测量仅覆盖起图、各方案的第五轮，以及冻结流量模型的第一轮。</p></section>
<script>
const data=DATAHERE;
const e=id=>document.getElementById(id),names=Object.keys(data.rows),arms=['random','return','flow','trained'],all=['base','random','return','first','flow','trained'];
function fill(id,arr){e(id).innerHTML=arr.map(a=>'<option>'+a+'</option>').join('');e(id).selectedIndex=0}
fill('scene',names);fill('model',data.models);fill('arm',arms.map(a=>data.labels[a]));fill('depth',[1,2,3,4,5]);
e('arm').selectedIndex=2;e('depth').selectedIndex=4;
function bits(s){return s.split('').flatMap(c=>[3,2,1,0].map(k=>(parseInt(c,16)>>k)&1))}
function show(){
 const item=data.rows[names[e('scene').selectedIndex]],m=data.models[e('model').selectedIndex],arm=arms[e('arm').selectedIndex],depth=e('depth').selectedIndex+1;
 const tag=a=>a=='base'||a=='random'?a:m+'-'+(a=='first'?'flow-first':a);
 const b=bits(item.base),x=bits(item.paths[tag(arm)][depth-1]);
 const active=depth==5?arm:arm=='flow'&&depth==1?'first':'';
 e('stats').innerHTML=all.map(a=>{
  const [f,d,t,n,h]=item.stats[tag(a)];
  return '<tr class="'+(a==active?'sel':'')+'"><td>'+data.labels[a]+'</td><td>'+(f?'—':d.toFixed(2))+'</td><td>'+(f?'—':t.toFixed(2))+'</td><td>'+n+'</td><td>'+h+'</td><td>'+(f?'停算':t>=10000?'严重':'走满')+'</td></tr>'
 }).join('');
 let s='<svg viewBox="0 0 896 556" role="img" aria-label="部署位置变化">';
 function label(x,y,t){s+='<text x="'+x+'" y="'+y+'" text-anchor="middle">'+t+'</text>'}
 for(let j=0;j<32;j++)label(72+j*25,19,j+1);label(870,19,'副本');
 let move=0,changed=0;
 for(let i=0;i<22;i++){
  let count=0,diff=0;label(29,i*23+44,data.stages[i]);
  for(let j=0;j<32;j++){
   let k=i*32+j,color=b[k]?(x[k]?'#43667f':'#ce734a'):(x[k]?'#0b947e':'#eef2f5');
   count+=x[k];if(x[k]&&!b[k])diff++;
   s+='<rect x="'+(61+j*25)+'" y="'+(29+i*23)+'" width="22" height="20" rx="3" fill="'+color+'"><title>阶段 '+(i+1)+' · 节点 '+(j+1)+'　'+b[k]+' → '+x[k]+'</title></rect>'
  }
  label(870,i*23+44,count);move+=diff;if(diff)changed++;
 }
 e('status').textContent='相对起图共移动 '+move+' 份副本，涉及 '+changed+' 个阶段。'+(active?'上表高亮为该矩阵的测量结果。':'本中间矩阵未单独测量时延。');
 e('matrix').innerHTML=s+'</svg>'
}
for(let id of ['scene','arm','depth','model'])e(id).onchange=show;
function shiftScene(n){e('scene').selectedIndex=(e('scene').selectedIndex+n+names.length)%names.length;show()}
e('forward').onclick=()=>shiftScene(1);e('back').onclick=()=>shiftScene(-1);show()
</script></html>"""


def main():
    rows = {}
    for seed in TEST:
        d = prev.read(ROOT/f"test/{seed}.json")
        base = d["rows"]["base"]["base"]
        stats = {}
        for arm,r in d["rows"].items():
            q = r["steps"][0]["report"]
            moved = int((unpack(base)!=unpack(r["steps"][0]["packed"])).sum()//2)
            stats[arm] = [r["f"],1000*q["delay"]/max(1,q["completed"]),1000*r["area"]/r["n"],
                          r["pending"],moved]
        layers = {a:t["layers"] for a,t in d["paths"].items()}
        for path in layers.values():
            for frame in path:
                assert np.array_equal(unpack(frame).sum(1),unpack(base).sum(1))
        rows[seed] = dict(base=base,paths=layers,stats=stats)
    stages = [f"S{i}.{j+1}" for i,n in enumerate([2,3,3,3,3,3,3,2],1) for j in range(n)]
    data = json.dumps(dict(rows=rows,models=SEEDS,stages=stages,labels=LABELS),ensure_ascii=False,
                      allow_nan=False,separators=(",",":"))
    (ROOT/"joint.html").write_text(PAGE.replace("DATAHERE",data),encoding="utf8")


if __name__=="__main__":
    main()
