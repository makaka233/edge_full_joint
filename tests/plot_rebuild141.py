"""Self-contained development curves. Computed only from saved evaluation records."""
import json
from report_rebuild141 import (ROOT, ARMS, STEPS, prev, probes,
                               entropy, unpack, np)

PAGE = """<!doctype html><html lang="zh-CN"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>REBUILD141 · 学习过程</title>
<style>
*{box-sizing:border-box}body{margin:auto;padding:22px 16px;max-width:1090px;color:#163345;background:#f3f6f8;font:16px/1.6 system-ui,"Microsoft YaHei",sans-serif}
small{color:#116d63;font-weight:700;letter-spacing:.1em}h1{margin:5px 0;font-size:clamp(23px,3vw,34px)}
p{color:#4c6576;margin:6px 0 14px}section{background:white;border:1px solid #dce5ec;padding:18px;margin:12px 0;border-radius:10px}
nav{display:flex;flex-wrap:wrap;gap:10px}select{color:inherit;background:white;padding:6px;border:1px solid #9caeba;border-radius:5px;font:inherit}
svg{width:100%;min-width:650px}svg text{font:14px system-ui;fill:#344f60}
.scroll{overflow:auto}table{text-align:right;min-width:635px;width:100%;border-collapse:collapse;font-variant-numeric:tabular-nums}
th,td{border-bottom:1px solid #e3ebf0;padding:9px}td:first-child,th:first-child{text-align:left}
#legend{display:flex;gap:16px;flex-wrap:wrap;margin:14px 0}i{width:13px;height:13px;border-radius:3px;display:inline-block;margin-right:6px}
#notice{background:#edf3f7;padding:10px;border-radius:6px}
</style><small>AGENT-D　/　REBUILD141</small><h1>快速改善后，策略还在变化吗？</h1>
<p>固定的 16 个开发场景，每处两次抽样。按真实训练批次绘点，连线只帮助阅读。继承组在第 0 批前已经做过 960 次位置学习更新。此图不使用独立检验集。</p>
<section><nav><label>指标 <select id="metric"></select></label><label>显示 <select id="which"><option>四条曲线</option><option>随机起步</option><option>继承模型</option></select></label></nav>
<div id="legend"></div><div class="scroll" id="plot"></div><p id="notice"></p></section>
<section><div class="scroll"><table id="numbers"></table></div>
<p>曲线相近时可切换分组核对数字。普通阶段的表现需结合失败数与按到达请求合并的时延判断。同一场景重复抽样不等于新增独立样本。</p></section>
<script>
const d=DATAHERE;
const e=id=>document.getElementById(id),cols=['#2564ae','#7146a5','#098373','#c65a2d'];
const names=['随机 12401','随机 12402','继承 12401','继承 12402'];
const labels=['分摊时延中位数 ms','合并分摊时延 ms','严重次数','停算次数','平均副本总数','平均单副本阶段数','增减选择熵 bit','换址选择熵 bit','增减选项高概率占比 %','换址选项高概率占比 %','相邻终图改变率 %','同一场景两图不同单元数','增减采纳概率起点差 百分点','换址采纳概率起点差 百分点'];
const notes=['只对走满图取中位数，少数严重积压可能被掩盖。','已完成时延与在途请求已历时间相加，再除以到达数。停算另列。','风险停算或走满后分摊时延至少十秒。','风险停算没有完整两小时时延。','总副本数相近仍可能有不同的阶段分配。','统计每张终图仅有一份副本的阶段数量。','相同候选上的二元选择熵，1 比特表示等概率。它没有包含提议随机性。','相同位置候选上的二元选择熵。','在固定的增减提议中，至少一侧概率达到 99% 的比例。','在固定的换址提议中，至少一侧概率达到 99% 的比例。','相对上一检查点，同一随机数下终图发生变化的比例。起点记为零。','同一场景下两次抽样的矩阵差异，含配对和提议本身的随机性。','相同增减候选下相对第 0 批的接受概率平均绝对差。','相同位置候选下相对第 0 批的接受概率平均绝对差。'];
e('metric').innerHTML=labels.map(l=>'<option>'+l+'</option>').join('');
function render(){
 let k=e('metric').selectedIndex,w=e('which').selectedIndex;
 let rows=[0,1,2,3].filter(j=>!w||Math.floor(j/2)+1==w),values=rows.flatMap(j=>d.v[j].map(r=>r[k]));
 const top=([6,7].includes(k)?1:[8,9,10].includes(k)?100:Math.max(1,...values)*1.06);
 const x=b=>100+8.45*b,y=v=>330-292*v/top;
 let svg='<svg viewBox="0 0 945 390" role="img" aria-label="'+labels[k]+'">';
 for(let i=0;i<=4;i++){let t=top*i/4;svg+='<line x1="100" y1="'+y(t)+'" x2="915" y2="'+y(t)+'" stroke="#dfe9ee"/><text x="92" text-anchor="end" y="'+(y(t)+5)+'">'+t.toFixed(top>200?0:2)+'</text>'}
 for(let t of d.steps)svg+='<text x="'+x(t)+'" y="352" text-anchor="middle">'+t+'</text>';
 svg+='<text x="490" y="382" text-anchor="middle">训练批次</text>';
 for(let j of rows){
  let pts=d.steps.map((s,i)=>[x(s),y(d.v[j][i][k])]);
  svg+='<polyline stroke="'+cols[j]+'" fill="none" stroke-width="2.6" points="'+pts.map(v=>v.join(',')).join(' ')+'"/>';
  pts.forEach((pt,i)=>svg+='<circle r="4.2" fill="'+cols[j]+'" cx="'+pt[0]+'" cy="'+pt[1]+'"><title>'+names[j]+' · '+d.steps[i]+' 批 · '+d.v[j][i][k].toFixed(4)+'</title></circle>')
 }
 e('legend').innerHTML=rows.map(j=>'<span><i style="background:'+cols[j]+'"></i>'+names[j]+'</span>').join('');
 e('plot').innerHTML=svg+'</svg>';e('notice').textContent=notes[k];
 e('numbers').innerHTML='<tr><th>批次</th>'+rows.map(j=>'<th>'+names[j]+'</th>').join('')+'</tr>'+d.steps.map((s,i)=>'<tr><td>'+s+'</td>'+rows.map(j=>'<td>'+d.v[j][i][k].toFixed(3)+'</td>').join('')+'</tr>').join('')
}
e('metric').onchange=render;e('which').onchange=render;render()
</script></html>"""


def main():
    p,kinds = probes()
    values = []
    for arm in sorted(ARMS,key=lambda name:name.split("-")[1]):
        line = []
        last = None
        for k in STEPS:
            rows = [r for j in (0,8) for r in prev.read(ROOT/f"dev/{k:03}-{j}.json")["rows"][arm]]
            x = np.stack([unpack(r["steps"][0]["packed"]) for r in rows])
            good = [r for r in rows if not r["f"]]
            v = [np.median([1000*r["area"]/r["n"] for r in good]),
                 1000*sum(r["area"] for r in good)/sum(r["n"] for r in good),
                 sum(bool(r["f"] or r["area"]>=10*r["n"]) for r in rows),len(rows)-len(good),
                 x.sum((1,2)).mean(),(x.sum(2)==1).sum(1).mean()]
            ids = [kinds==s for s in ("count","position")]
            v.extend(entropy(p[arm,k][m]).mean() for m in ids)
            v.extend(100*(np.abs(p[arm,k][m]-.5)>=.49).mean() for m in ids)
            v.extend([0 if last is None else 100*(last!=x).any((1,2)).mean(),
                      (x[::2]!=x[1::2]).sum((1,2)).mean()])
            v.extend(100*np.abs(p[arm,k][m]-p[arm,0][m]).mean() for m in ids)
            line.append(list(map(float,v)))
            last = x
        values.append(line)
    data = json.dumps(dict(v=values,steps=STEPS),allow_nan=False)
    (ROOT/"learning.html").write_text(PAGE.replace("DATAHERE",data),encoding="utf8")


if __name__=="__main__":
    main()
