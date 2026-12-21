"""Interactive view of the new scenarios and matched equal-occupancy pairs."""
import json

PAGE = """<!doctype html><html lang="zh-CN"><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>REBUILD136 · 交互与信用分配</title>
<style>
body{max-width:1080px;padding:24px max(16px,3vw);margin:auto;font:16px/1.6 system-ui;color:#173449;background:#f7f9fa}
header{font-size:14px;font-weight:bold;color:#127264}h1{font-size:clamp(22px,3vw,31px);margin:6px 0 12px}h2{font-size:20px;margin-bottom:5px}
select,button{background:white;border:1px solid #adbdc6;border-radius:5px;padding:6px 10px;cursor:pointer;color:inherit;font:inherit}
nav{display:flex;flex-wrap:wrap;gap:12px;align-items:center;position:sticky;top:0;background:#f7f9fa;padding:8px 0}
section{background:white;border-radius:9px;overflow:auto;margin:12px 0;padding:14px;border:1px solid #d7e3ea}
table{width:100%;text-align:right;border-collapse:collapse;font-variant-numeric:tabular-nums}td,th{padding:6px 10px;white-space:nowrap;border-bottom:1px solid #edf0f1}
th:first-child,td:first-child{text-align:left}th,small{font-size:14px;color:#425e6e}
.bad{color:#a82d16}.win{color:#00715a}tr:hover{background:#f3f8f7}button:hover{background:#eaf1f6}
#gain{font-weight:bold}#pairs{display:flex;gap:10px;flex-wrap:wrap}
.bar{display:block;height:10px;border-radius:2px;background:#c9d5df;width:145px}i{background:#137f71;display:block;height:10px;border-radius:2px}
</style>
<header>REBUILD136　/　Agent-D　/　首装两小时</header>
<h1>能否辨别优质位置，并在联合决策中选到它？</h1>
<nav><label>训练编号 <select id="model"></select></label><label>场景 <select id="seed"></select></label>
<label>等资源交换 <select id="rep"><option>1</option><option>2</option><option>3</option><option>4</option></select></label></nav>
<h2>32 个新场景的整体表现</h2>
<small>完成均值按已完成请求数合并。分摊均值按到达数合并，包含在途请求已历时间。只计算走满样本。严重含停算或分摊至少十秒。</small>
<section><table><thead><tr><th>方法</th><th>完成 ms</th><th>分摊 ms</th><th>中位 ms</th><th>严重</th><th>低于一秒</th><th>低于一秒占比</th></tr></thead><tbody id="stats"></tbody></table></section>
<h2>同一场景，五轮联合决策的实际结果</h2>
<small>下表为分摊时延，单位毫秒。红色表示严重。相同抽样编号共用配对顺序和随机数起点，部署只执行一次。</small>
<section><table><thead><tr><th>方法</th><th>抽样 1</th><th>抽样 2</th><th>抽样 3</th><th>抽样 4</th></tr></thead><tbody id="local"></tbody></table></section>
<h2>同一场景，只交换两个阶段的位置</h2>
<small>固定所有阶段的副本数、各节点副本总数、RAM 和 SSD 占用。下表检验打分能力，未将交换结果提供给策略选图。</small>
<section><div id="pairs"></div><p id="gain"></p>
<table><thead><tr><th>方法</th><th>起图输入分差</th><th>换后输入分差</th><th>起图判断</th><th>双向均正确</th></tr></thead><tbody id="order"></tbody></table>
<p><small>正分差倾向换后部署，负分差倾向起图。分差绝对值不超过 10⁻⁹ 计作平分。双向均正确要求输入起图或换后部署时，均更偏好实测时延较低者。编号从 1 起。</small></p></section>
<script>
const data=PAYLOAD
const names={base:'起图',zero:'等概率',node:'公共 · 整图',eight:'八维 · 整图',node_cf:'公共 · 反事实',one_cf:'一维 · 反事实',eight_cf:'八维 · 反事实'}
const id=k=>document.getElementById(k)
const fmt=x=>x==null?'停算':x.toFixed(2)
function view(){
 const m=data[id('model').value],state=m.scenes[id('seed').value],j=Number(id('rep').value)-1
 const summary=[],local=[],order=[]
 const [a,b,p,q,u,v]=state.exchange[j]
 id('pairs').textContent='阶段行 '+p+' 和 '+q+' 在节点 '+u+'、'+v+' 之间交换'
 id('gain').textContent='起图 '+fmt(a)+' ms　→　换后 '+fmt(b)+' ms'+(a==null||b==null?'':'　节省 '+fmt(a-b)+' ms')
 for(const [t,name] of Object.entries(names)){
  const [n,stop,bad,low,complete,area,median]=m.stats[t]
  summary.push('<tr><td>'+name+'</td><td>'+fmt(complete)+'</td><td>'+fmt(area)+'</td><td>'+fmt(median)+'</td><td>'+bad+'/'+n+'</td><td>'+low+'/'+n+'</td><td><span class="bar"><i style="width:'+100*low/n+'%"></i></span></td></tr>')
  local.push('<tr><td>'+name+'</td>'+state.values[t].map(x=>'<td class="'+(x==null||x>=10000?'bad':'')+'">'+fmt(x)+'</td>').join('')+(t==='base'?'<td colspan="3"></td>':'')+'</tr>')
  if(t in state.score){
   const [x,y]=state.score[t][j],side=s=>Math.abs(s)<=1e-9?0:Math.sign(s)
   const actual=a==null||b==null?0:Math.sign(a-b)
   const result=actual===0?'无标签':!side(x)?'平分':actual===side(x)?'正确':'错误'
   order.push('<tr><td>'+name+'</td><td>'+x.toPrecision(4)+'</td><td>'+y.toPrecision(4)+'</td><td class="'+(result==='正确'?'win':result==='错误'?'bad':'')+'">'+result+'</td><td>'+(actual&&actual===side(x)&&actual===side(y)?'是':'否')+'</td></tr>')
  }
 }
 id('stats').innerHTML=summary.join('');id('local').innerHTML=local.join('');id('order').innerHTML=order.join('')
}
function setup(k,keys){id(k).innerHTML=keys.map(v=>'<option>'+v+'</option>').join('');id(k).onchange=view}
setup('model',Object.keys(data));setup('seed',Object.keys(Object.values(data)[0].scenes))
id('rep').onchange=view;view()
</script></html>"""


def plot(path,models,ev,groups,probe,stats,matrix):
    def delay(r):
        return None if r["f"] else 1000*r["area"]/r["n"]
    data = {}
    for k in models:
        tags = [t for mk,t in ev if mk==k]
        scenes = {}
        for i,g in enumerate(probe):
            values = {t:[delay(r) for r in (ev[k,t][i:i+1] if t=="base" else ev[k,t][4*i:4*i+4])]
                      for t in tags}
            score = {t:groups[k,t][i]["diag"]["margins"] for t in tags if t not in ("base","zero")}
            exchange = []
            a = g["rows"][0]
            for b in g["rows"][1:]:
                x = matrix(a)!=matrix(b)
                indices = [int(v)+1 for ax in (1,0) for v in x.any(ax).nonzero()[0]]
                assert len(indices)==4
                exchange.append([delay(a),delay(b),*indices])
            scenes[g["seed"]] = dict(values=values,score=score,exchange=exchange)
        data[k] = dict(stats={t:stats(ev[k,t]) for t in tags},scenes=scenes)
    path.write_text(PAGE.replace("PAYLOAD",json.dumps(data,allow_nan=False)),encoding="utf8")
