"""Local standalone view of the recorded placements and their delays."""
import json

PAGE = """<!doctype html><html lang="zh-CN"><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>固定副本数后的选址 · REBUILD134</title>
<style>
body{max-width:1080px;margin:auto;padding:2vw 3vw;color:#143349;background:#f8fafb;font:16px/1.55 system-ui}
header{font-size:13px;letter-spacing:1px;color:#147061;font-weight:700}
h1{font-size:clamp(23px,3vw,33px);margin:8px 0 12px}
select,button{font:inherit;padding:5px 8px;border:1px solid #b5c7d2;border-radius:5px;background:white;color:inherit;cursor:pointer}
nav{display:flex;flex-wrap:wrap;gap:12px;margin:14px 0}
section{background:white;border:1px solid #dce5e9;border-radius:9px;overflow:auto;padding:12px;margin:10px 0}
table{border-collapse:collapse;width:100%;text-align:right;font-variant-numeric:tabular-nums}
th,td{padding:5px 12px;border-bottom:1px solid #e9edf0;white-space:nowrap}
th:first-child,td:first-child{text-align:left}th{font-size:14px}
button{font-variant-numeric:tabular-nums;border-color:transparent;font-size:15px}
button:hover{background:#e8eff2}button[aria-pressed=true]{background:#15384e;color:white}
.bad{color:#aa3318}article{min-width:680px}
.grid{display:grid;grid-template-columns:76px repeat(32,1fr) 58px 58px;gap:2px;font-size:12px;text-align:center}
.cell{background:#edf1f3;border-radius:2px}
.same{background:#526f84}.add{background:#009881}.del{background:#e89848}
i{display:inline-block;width:12px;height:12px;margin-right:5px;border-radius:2px}small{color:#4c6576}
</style>
<header>REBUILD134　/　Agent-D　/　首装两小时</header>
<h1>每个阶段的副本数不变，哪些位置变了？</h1>
<nav><label>训练编号 <select id="model"></select></label><label>场景 <select id="seed"></select></label></nav>
<small>点击下表中的分摊时延，查看对应部署与起图的差异。单位为毫秒，红字表示严重。起图只执行一次。</small>
<section><table><thead><tr><th>条件</th><th>抽样 1</th><th>抽样 2</th><th>抽样 3</th><th>抽样 4</th></tr></thead><tbody id="table"></tbody></table></section>
<strong id="note"></strong>
<section><article>
<p><i class="same"></i>位置不变　<i class="add"></i>新位置　<i class="del"></i>原位置已移出　<small>列为节点编号。可选数按该行实际处理时的空余资源计算。</small></p>
<div id="map" class="grid"></div></article></section>
<small>分摊时延为完成请求时延与在途已历时间的合计除以到达数。停算没有完整时延。各条件共用随机数起点，分支改变会影响后续抽样。这里只展示观测结果，不按结果选图。</small>
<script>
const data=DATASET
const names={base:'七参数起图',zero:'等概率',node:'公共节点',rank:'一维交互',full:'完整交互',cross:'跨状态基线',topology:'错配路径',chain:'错配前后继'}
const id=s=>document.getElementById(s),range=n=>Array.from({length:n},(_,i)=>i)
let tag='full',rep=0
const bit=(s,i)=> (parseInt(s[Math.floor(i/4)],16)>>(3-i%4))&1
const delay=r=>r[0]==null?'停算':r[0].toFixed(2)
function options(key,arr){id(key).innerHTML=arr.map(v=>'<option>'+v+'</option>').join('');id(key).onchange=render}
function render(){
 const d=data[id('model').value][id('seed').value],a=d.base[0],b=d[tag][rep]
 const lines=[]
 for(const [t,n] of Object.entries(names)){
  const cells=d[t].map((r,j)=>'<td><button class="'+(r[0]==null||r[0]>=10000?'bad':'')+'" aria-pressed="'+(t===tag&&rep===j)+'" data-t="'+t+'" data-j="'+j+'">'+delay(r)+'</button></td>')
  lines.push('<tr><td>'+n+'</td>'+cells.join('')+(t==='base'?'<td colspan="3"></td>':'')+'</tr>')
 }
 id('table').innerHTML=lines.join('')
 const labels=[]
 ;[2,3,3,3,3,3,3,2].forEach((m,s)=>range(m).forEach(j=>labels.push('S'+(s+1)+' · '+(j+1))))
 let cells=['阶段',...range(32).map(j=>j+1),'副本','可选'].map(v=>'<b>'+v+'</b>'),moves=0
 for(let i=0;i<22;i++){
  cells.push('<b>'+labels[i]+'</b>')
  let k=0
  for(let j=0;j<32;j++){
   const x=bit(a[1],i*32+j),y=bit(b[1],i*32+j)
   k+=y
   if(!x&&y)moves++
   cells.push('<span class="cell '+(x?(y?'same':'del'):(y?'add':''))+'" title="'+labels[i]+' / 节点 '+(j+1)+'"></span>')
  }
  cells.push('<b>'+k+'</b>','<span>'+(b[2]?b[2][i]:'—')+'</span>')
 }
 id('map').innerHTML=cells.join('')
 id('note').textContent=names[tag]+' · 第 '+(rep+1)+' 次　'+delay(b)+(b[0]==null?'':' ms')+'　移动 '+moves+' 份　终点在途 '+b[3]+' 个'
}
id('table').onclick=e=>{if(e.target.dataset.t){tag=e.target.dataset.t;rep=Number(e.target.dataset.j);render()}}
options('model',Object.keys(data))
options('seed',Object.keys(Object.values(data)[0]))
render()
</script></html>"""


def plot(root,ev):
    data = {}
    for (model,tag),rows in ev.items():
        for r in rows:
            state = data.setdefault(model,{}).setdefault(r["seed"],{})
            state.setdefault(tag,[]).append([None if r["f"] else 1000*r["area"]/r["n"],
                                              r["steps"][0]["packed"],r.get("options"),r["pending"]])
    (root/"locations.html").write_text(PAGE.replace("DATASET",json.dumps(data,allow_nan=False)),encoding="utf8")
