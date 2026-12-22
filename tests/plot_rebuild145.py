"""Self-contained offline plots of the audited sample, generated without simulators."""
import json
from report_rebuild145 import (ROOT,SEEDS,TEST,ARMS,MS,F,BAD,N,weighted,
                               np,verify,report)


def plot_data(log,data,low):
    stages = ["s0","s16","s48","s72","s96","linear","expanded"]
    x = [0,16,48,72,96,144]
    a = [str(m)+" "+mode for m in SEEDS for mode in ("原输出","扩展输出")]
    b = [str(m) for m in SEEDS]
    curves = []

    def panel(name,note,axis,keys,values):
        assert all(len(axis)==len(line) for line in values) and len(keys)==len(values)
        curves.append([name,note,axis,keys,values])

    # Always use the same scenarios and random draws within a curve.
    z = np.stack([np.stack([data[f"{m}-{s}"][:,0] for s in stages]) for m in SEEDS])
    common = ((z[...,F]==0)&(z[...,MS]<1000)).all(axis=(0,1))
    for metric in ("共同低于一秒的分摊时延（毫秒）","全部走满轨迹的分摊时延（毫秒）","严重失败次数"):
        y = []
        for j in range(2):
            line = [int(t[:,BAD].sum()) if metric.startswith("严重") else
                    weighted(t,common if metric.startswith("共同") else t[:,F]==0) for t in z[j]]
            y.extend([line[:5]+[last] for last in line[5:]])
        note = "各时点在同一组 64 个新场景各抽一次。两条续训曲线在第 96 批及之前重合。"
        if metric.startswith("共同"):
            note += f"只取两编号所有时点均低于一秒的 {common.sum()} 个场景。"
        panel(metric,note,x,a,y)
    n = [1,2,4,8,16]
    y = []
    for m in SEEDS:
        t = data[f"{m}-s96"]
        mask = ((t[...,F]==0)&(t[...,MS]<1000)).all(1)
        y.append([np.average(t[mask,:k,MS].min(1),weights=t[mask,0,N]) for k in n])
    panel("第 96 批事后最快值（毫秒）","横轴为每处抽样张数。只比较本编号 16 张全低于一秒的场景。推理仍只交一张。",n,b,y)
    for key,name in [("half","两个半批梯度方向余弦"),("share","单场景最大绝对优势份额"),
                     ("Hq","副本增减选择熵（归一化）"),("Hp","位置选择熵（归一化）"),
                     ("reward","训练平均回报"),("severe","训练严重失败次数"),("kl","每条路径平均 KL 散度")]:
        y = [[np.mean([s[key] for s in log[arm][j:j+4]]) for j in range(0,48,4)] for arm in ARMS]
        panel(name,"续训每四批取平均，横轴为该段最后一批。训练场景随批次改变。",list(range(100,145,4)),a,y)
    records = {str(m):[[None if t[F] else float(t[MS]) for t in row]
                       for row in data[f"{m}-s96"]] for m in SEEDS}
    return dict(curves=curves,samples=records,seeds=TEST,low=low.sum(1).tolist())


PAGE = """<!doctype html><html lang="zh-CN"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Agent-D · REBUILD145</title>
<style>
body{font:16px/1.65 system-ui,"Microsoft YaHei",sans-serif;color:#132b40;background:#f2f6f8;margin:auto;padding:3vw;max-width:1100px}
h1,h2{line-height:1.3;margin:.45em 0}h1{font-size:clamp(24px,3vw,36px)}h2{font-size:22px}
small{font-weight:700;letter-spacing:.13em;color:#076b62}
section{margin:24px 0;background:white;border:1px solid #d4e0e6;padding:2.2vw;border-radius:12px}
svg{width:100%;min-width:565px}select{font:inherit;color:#123956;padding:6px;border:1px solid #b3c9d2;border-radius:5px;max-width:100%}
p{color:#496277;margin:10px 0}table{border-collapse:collapse;width:100%;white-space:nowrap}td,th{padding:4px 12px;border-bottom:1px solid #e5ecf0;font-variant-numeric:tabular-nums;text-align:right}
.scroll{overflow:auto;margin-top:12px}span{display:inline-block;margin-right:18px;font-weight:650}
</style>
<small>REBUILD145 · AGENT-D</small><h1>第 96 批以后，部署还在改善吗？</h1>
<p>首个两小时，从空系统开始。分摊时延计入在途请求已经历的时间。全部图表仅使用本地实测记录。</p>
<section><label>指标　<select id="metric"></select></label><p id="note"></p><div id="key"></div>
<div class="scroll" id="plot"></div><details><summary>查看数值</summary><div id="table" class="scroll"></div></details></section>
<section><h2>同一场景的 16 次独立抽样</h2>
<label>场景　<select id="seed"></select></label><p id="summary"></p>
<div class="scroll" id="sample"></div><p>单位为毫秒。最低值只能事后确认。物理下界放宽了通信、部署和共享约束。</p></section>
<script>
const d=__DATA__;
const e=id=>document.getElementById(id),color=['#006e63','#275bac','#ae4b1b','#824788'];
const fmt=x=>x===null?'停算':x.toFixed(3);
function table(h,r){return '<table><thead><tr>'+h.map(x=>'<th>'+x+'</th>').join('')+'</tr></thead><tbody>'+r.map(t=>'<tr>'+t.map(x=>'<td>'+x+'</td>').join('')+'</tr>').join('')+'</tbody></table>'}
function render(){
const [name,note,x,keys,y]=d.curves[e('metric').selectedIndex];
e('note').textContent=note;
e('key').innerHTML=keys.map((s,i)=>'<span style="color:'+color[i]+'">● '+s+'</span>').join('');
let lo=Math.min(...y.flat()),hi=Math.max(...y.flat()),pad=(hi-lo)*.12||.1;
lo-=pad;hi+=pad;
const X=t=>90+830*(t-x[0])/(x[x.length-1]-x[0]),Y=v=>310-280*(v-lo)/(hi-lo);
let lines='<svg viewBox="0 0 960 366" role="img" aria-label="'+name+'">';
for(let j=0;j<=5;j++){
let v=lo+j*(hi-lo)/5;
lines+='<path d="M90 '+Y(v)+' H920" stroke="#d9e3ea"/><text x="82" y="'+(Y(v)+5)+'" text-anchor="end">'+Number(v.toPrecision(4))+'</text>'}
x.forEach(t=>lines+='<text text-anchor="middle" x="'+X(t)+'" y="342">'+t+'</text>');
y.forEach((a,i)=>{
lines+='<polyline fill="none" stroke-width="3" stroke="'+color[i]+'" points="'+a.map((v,j)=>X(x[j])+','+Y(v)).join(' ')+'"/>';
a.forEach((v,j)=>lines+='<circle fill="'+color[i]+'" cx="'+X(x[j])+'" cy="'+Y(v)+'" r="4.5"><title>'+keys[i]+' · '+x[j]+' · '+fmt(v)+'</title></circle>')});
e('plot').innerHTML=lines+'</svg>';e('table').innerHTML=table(['横轴',...keys],x.map((t,i)=>[t,...y.map(a=>fmt(a[i]))]))}
function show(){
let j=e('seed').selectedIndex,ks=Object.keys(d.samples);
e('summary').textContent='两小时分摊时延的乐观物理下界约 '+fmt(d.low[j])+' 毫秒。';
e('sample').innerHTML=table(['编号',...Array.from({length:16},(_,i)=>i+4),'最快'],ks.map(k=>{
let a=d.samples[k][j],b=a.filter(Number.isFinite);return [k,...a.map(fmt),b.length?fmt(Math.min(...b)):'—']}))}
e('metric').innerHTML=d.curves.map(a=>'<option>'+a[0]+'</option>').join('');
e('seed').innerHTML=d.seeds.map(s=>'<option>'+s+'</option>').join('');
e('metric').onchange=render;e('seed').onchange=show;render();show();
</script></html>"""


if __name__=="__main__":
    verified = verify()
    report(verified)
    meta,log,data,low,_,_ = verified
    raw = json.dumps(plot_data(log,data,low),allow_nan=False,ensure_ascii=False)
    (ROOT/"learning.html").write_text(PAGE.replace("__DATA__",raw),encoding="utf-8")
    print(meta["digest"])
