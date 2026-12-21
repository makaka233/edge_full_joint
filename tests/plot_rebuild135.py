"""Generate the local joint placement viewer from verified recorded deployments."""
import json

PAGE = """<!doctype html><html lang="zh-CN"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>REBUILD135 · 联合选址</title>
<style>
body{font:16px/1.6 system-ui;color:#16354b;background:#f5f8fa;max-width:1080px;padding:2vw 4vw;margin:auto}
header{color:#136f63;letter-spacing:.1em;font-size:13px}h1{font-size:clamp(22px,3vw,32px);margin:8px 0}
nav,.legend{display:flex;flex-wrap:wrap;gap:12px;align-items:center}
section{padding:16px;margin:18px 0;border-radius:10px;background:white;border:1px solid #d6e2ea;overflow:auto}
select,button{font:inherit;background:white;border:1px solid #b5c7d1;border-radius:5px;cursor:pointer;padding:5px 10px;color:inherit}
button[aria-pressed=true]{background:#194054;color:white}button:hover{border-color:#158e7a}
#matrix{display:grid;grid-template-columns:74px repeat(32,1fr) 52px 52px;gap:3px;min-width:780px;font-size:13px;text-align:center}
span{border-radius:2px}.none{background:#edf1f4}.old{background:#536d83}.add{background:#0d967e}.del{background:#df8b36}
i{display:inline-block;width:12px;height:12px;margin-right:6px}
small{color:#516777}.legend{font-size:14px;margin:0 0 16px}table{width:100%;font-variant-numeric:tabular-nums;text-align:right;white-space:nowrap}
td,th{padding:4px 12px;border-bottom:1px solid #e2e9ec}td:first-child,th:first-child{text-align:left}
</style><header>REBUILD135　/　固定逐阶段副本数</header><h1>哪些阶段通过联合分配改变了位置？</h1>
<nav><label>场景 <select id="seed"></select></label><label>抽样 <select id="rep"><option>1</option><option>2</option><option>3</option><option>4</option></select></label></nav>
<section><table><thead><tr><th>点击选择</th><th>变动阶段</th><th>移动副本</th><th>分摊时延 (ms)</th><th>期末在途</th></tr></thead><tbody id="summary"></tbody></table></section>
<small>轮数是生成部署矩阵时的内部步骤。三个轮数对应同一路径，但每张图都从空系统单独推进两小时。逐行和受阻对照为单独抽样。</small>
<section><div class="legend"><strong id="title"></strong><span><i class="old"></i>保留</span><span><i class="add"></i>移入</span><span><i class="del"></i>移出</span><small>颜色均与起图比较，列为节点编号</small></div><div id="matrix"></div></section>
<small>受阻对照只改变一对节点，所有被改变的阶段均无法从起图单独完成这次移动。时延包含完成时延与在途请求已历时间，按到达数分摊。四次抽样仅用于观察。</small>
<script>
const data=PAYLOAD
const names=['起图','逐行对照','联合 1 轮','联合 5 轮','联合 31 轮','受阻对照']
const el=k=>document.getElementById(k),range=n=>Array.from({length:n},(_,i)=>i)
const bit=(s,i)=>(parseInt(s[Math.floor(i/4)],16)>>(3-i%4))&1
let selected=2
function view(){
 const a=data[el('seed').value],r=Number(el('rep').value)-1,b=a[0][0][0]
 el('summary').innerHTML=names.map((label,t)=>{
  const [x,ms,pending]=a[t][t?r:0]
  const cells=['阶段',...range(32).map(i=>i+1),'副本','移动'].map(v=>'<b>'+v+'</b>')
  let moves=0,rows=0
  for(let i=0;i<22;i++){
   let count=0,add=0
   cells.push('<b>行 '+(i+1)+'</b>')
   for(let j=0;j<32;j++){
    const u=bit(b,i*32+j),v=bit(x,i*32+j)
    count+=v
    if(v&&!u)add++
    cells.push('<span class="'+(u?(v?'old':'del'):(v?'add':'none'))+'" title="行 '+(i+1)+' / 节点 '+(j+1)+'"></span>')
   }
   if(add)rows++
   moves+=add
   cells.push('<b>'+count+'</b>','<b>'+add+'</b>')
  }
  if(t===selected){el('title').textContent=label;el('matrix').innerHTML=cells.join('')}
  return '<tr><td><button data-key="'+t+'" aria-pressed="'+(selected===t)+'">'+label+'</button></td><td>'+rows+'</td><td>'+moves+'</td><td>'+(ms==null?'停算':ms.toFixed(2))+'</td><td>'+pending+'</td></tr>'
 }).join('')
}
el('seed').innerHTML=Object.keys(data).map(s=>'<option>'+s+'</option>').join('')
el('seed').onchange=el('rep').onchange=view
el('summary').onclick=e=>{if(e.target.dataset.key!=null){selected=Number(e.target.dataset.key);view()}}
view()
</script></html>"""


def plot(root,ev,tags,seeds):
    data = {}
    for i,s in enumerate(seeds):
        data[s] = []
        for t in tags:
            rows = ev[t][i:i+1] if t=="base" else ev[t][4*i:4*i+4]
            data[s].append([[r["steps"][0]["packed"],None if r["f"] else 1000*r["area"]/r["n"],
                             r["pending"]] for r in rows])
    (root/"placements.html").write_text(PAGE.replace("PAYLOAD",json.dumps(data,allow_nan=False)),encoding="utf8")
