"""Self-contained browser view of paired held-out results. No additional forward calls."""
import json

PAGE = """<!doctype html><html lang="zh-CN"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>REBUILD137 · 位置选择</title>
<style>
*{box-sizing:border-box}body{margin:auto;padding:28px 20px 48px;max-width:1040px;background:#f3f5f7;color:#172c3d;font:16px/1.55 system-ui,"Microsoft YaHei",sans-serif}
h1{font-size:clamp(23px,4vw,33px);margin:5px 0}h2{margin:0 0 10px;font-size:20px}
p{margin:7px 0 13px;color:#465969}small{color:#136359;font-weight:700;letter-spacing:1px}
section{background:white;border:1px solid #dfe5e9;padding:20px;border-radius:14px;margin:16px 0}
.controls{display:flex;flex-wrap:wrap;align-items:center;gap:12px}
select{background:#fff;color:inherit;font:inherit;padding:5px;border:1px solid #a0acb9;border-radius:6px}
.chart{overflow:auto}svg{width:100%;min-width:615px;display:block}
table{width:100%;min-width:600px;text-align:right;border-collapse:collapse;font-variant-numeric:tabular-nums}
th,td{padding:9px 5px;border-bottom:1px solid #e4e8ec}th:first-child,td:first-child{text-align:left}
.hi{color:#08776b}.lo{color:#ae4414}.muted{color:#506477;font-size:14px}
</style>
<small>REBUILD137　/　96 个独立检验场景</small>
<h1>固定副本数量后，能否选到更快的位置？</h1>
<p>A 是未经筛选的起图，B 只交换两阶段各一份副本。两个节点各自使用的 RAM 和 SSD 完全相同。每对都实测两小时，无后续换址。</p>
<div class="controls"><label>初始化 <select id="model"><option>12401</option><option>12402</option></select></label>
<label>纵轴 <select id="metric"><option>选中较快者的概率（%）</option><option>均衡判对率（%）</option>
<option>期望分摊节省（毫秒）</option><option>全部配对的期望分摊节省（毫秒）</option></select></label></div>
<section><h2>训练进程</h2><div class="chart" id="chart"></div><p class="muted" id="note"></p>
<div class="chart"><table><thead><tr><th>训练批次</th><th>0</th><th>96</th><th>192</th><th>288</th><th>384</th></tr></thead><tbody id="numbers"></tbody></table></div>
<p class="muted">均衡判对率对 A 快和 B 快各赋一半权重。零分差视为打平，没有判对。节省相对于等概率，按到达请求数合并。实线连接五个已测点。</p></section>
<section><h2>末批逐对检查</h2>
<div class="controls"><label>场景 <select id="seed"></select></label><label>交换编号 <select id="rep"><option>1</option><option>2</option><option>3</option><option>4</option></select></label></div>
<p id="actual"></p>
<div class="chart"><table><thead><tr><th>读出与反馈</th><th>输入 A 时选 B</th><th>输入 B 时选 B</th><th>平均选快概率</th><th>单次抽样</th></tr></thead><tbody id="pair"></tbody></table></div>
<p class="muted">前两列固定比较方向，越高越偏向 B。单次抽样使用预先分配的参考与随机数。分摊时延包括尚未完成请求已历时间，两小时记录不能证明长期承载。</p></section>
<script>
const data=PAYLOAD;
const el=x=>document.getElementById(x);
const names=['一维 · 原回报','八维 · 原回报','八维 · 快慢方向'],colors=['#2872be','#098171','#ba5116'];
const svg=(tag,attrs,content='')=>'<'+tag+' '+attrs+'>'+content+'</'+tag+'>';
const fmt=(x,d=3)=>Number(x).toFixed(d);
function curves(){
 const mid=el('model').value,k=el('metric').selectedIndex,ref=k<2?50:0;
 const series=data.series[mid].map(a=>a.map(v=>v[k]));
 const low=Math.min(ref,...series.flat()),high=Math.max(ref,...series.flat()),pad=Math.max((high-low)*.12,.0005);
 const y=z=>212-(z-low+pad)/(high-low+2*pad)*190;
 const x=i=>90+170*i;
 let s='';
 function label(px,py,v,anchor='middle',c='#425866'){
   return svg('text','x="'+px+'" y="'+py+'" text-anchor="'+anchor+'" fill="'+c+'" font-size="13"',v);
 }
 for(let i=0;i<5;i++){
   let t=low-pad+i*(high-low+2*pad)/4;
   s+=svg('line','x1="85" x2="779" y1="'+y(t)+'" y2="'+y(t)+'" stroke="#e5e9ed"');
   s+=label(78,y(t)+4,fmt(t,k<2?2:4),'end')+label(x(i),233,i*96);
 }
 s+=svg('line','x1="85" x2="779" y1="'+y(ref)+'" y2="'+y(ref)+'" stroke-dasharray="6 5" stroke="#84939f"');
 series.forEach((v,j)=>{
   s+=svg('polyline','points="'+v.map((z,i)=>x(i)+','+y(z)).join(' ')+'" fill="none" stroke="'+colors[j]+'" stroke-width="2.5"');
   v.forEach((z,i)=>s+=svg('circle','cx="'+x(i)+'" cy="'+y(z)+'" r="4.5" fill="'+colors[j]+'"',svg('title','',names[j]+' · '+fmt(z,5))));
 });
 el('chart').innerHTML=svg('svg','viewBox="0 0 820 248" role="img" aria-label="五个检验时间点的训练曲线"',s);
 el('numbers').innerHTML=series.map((v,j)=>'<tr><td style="color:'+colors[j]+'">'+names[j]+'</td>'+v.map(z=>'<td>'+fmt(z,k<2?3:5)+'</td>').join('')+'</tr>').join('');
 el('note').textContent=(k===3?'全部两图走满的配对':'仅双方分摊低于一秒的配对')+'。虚线为'+(k<2?'50% 机会水平。':'零节省。');
}
function pair(){
 let entry=data.scenes[el('seed').value][Number(el('rep').value)-1],v=entry.ms;
 let detail=v.map((x,j)=>(j?'B':'A')+' '+(x===null?'风险停算':fmt(x,3)+' 毫秒')).join('　');
 el('actual').textContent=detail+'　抽样参考 '+(entry.ref?'B':'A')+'　抽样随机数 '+fmt(entry.u,5);
 el('pair').innerHTML=entry.policy[el('model').value].map(([a,b,r],j)=>{
   let p=(a+b)/2,fast=v.includes(null)||v[0]===v[1]?null:(v[0]>v[1]?p:1-p);
   return '<tr><td>'+names[j]+'</td><td>'+fmt(100*a)+'%</td><td>'+fmt(100*b)+'%</td><td class="'+(fast>.5?'hi':'lo')+'">'+(fast===null?'—':fmt(100*fast)+'%')+'</td><td>'+(r?'B':'A')+'</td></tr>';
 }).join('');
}
el('seed').innerHTML=Object.keys(data.scenes).map(s=>'<option>'+s+'</option>').join('');
function refresh(){curves();pair()}
for(const key of ['model','seed','metric','rep'])el(key).onchange=refresh;
refresh();
</script></html>"""


def plot(path,t,models,learning):
    keys = sorted({k for k,a in models})
    arms = list(dict.fromkeys(a for k,a in models))
    series = {k:[[[float(r[j]) for j in (5,4,6,7)] for r in learning if r[:2]==[k,a]]
                 for a in arms] for k in keys}
    scenes = {}
    for i,s in enumerate(t.seeds):
        group = []
        for j in range(4):
            probs = {k:[[*(models[k,a].p[i,j].tolist()),int(models[k,a].draw[i,j])]
                        for a in arms] for k in keys}
            ms = [None if f else x for f,x in zip(t.stop[i,j],t.ms[i,j])]
            group.append(dict(ms=ms,ref=int(t.refs[i,j]),u=t.u[i,j],policy=probs))
        scenes[s] = group
    data = json.dumps(dict(series=series,scenes=scenes),allow_nan=False)
    path.write_text(PAGE.replace("PAYLOAD",data),encoding="utf8")
