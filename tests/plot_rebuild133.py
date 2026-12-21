"""Self-contained local tables and logarithmic interval plots."""
from math import log10

HEAD = """<!doctype html><html lang="zh-CN"><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>REBUILD133 · 首装部署</title><style>
body{max-width:1040px;margin:auto;padding:3vw;font:16px/1.6 system-ui;color:#143349;background:#fafafa}
header{font-size:13px;color:#00685e;letter-spacing:1px;font-weight:bold}h1{margin:8px 0}h2{font-size:21px}
label,summary{cursor:pointer;padding:6px}small{color:#596975}
table{font-variant-numeric:tabular-nums;width:100%;text-align:right;border-collapse:collapse}
th,td{padding:8px;border-bottom:1px solid #dae2e7}td:first-child,th:first-child{text-align:left;white-space:nowrap}
td.dis{width:39%;min-width:250px}svg{display:block;width:100%}tr:hover{background:#ecf5f4}section{overflow:auto}
tr.focus{background:#deeeeb}th{font-size:14px;color:#405563}details td{min-width:56px}
article{display:none}#a:checked~.a,#b:checked~.b{display:block}input:checked+label{color:#00685e;font-weight:bold}
</style><header>REBUILD133　/　AGENT-D　/　首装两小时</header>
<h1>简单规律能解释多少收益？</h1>
<p>每次只部署一张图。先看停算和严重次数，再看走满样本的典型时延。点击编号切换独立训练。</p>
<input id="a" type="radio" name="k" checked><label for="a">12401</label>
<input id="b" type="radio" name="k"><label for="b">12402</label>
"""
START = """<h2>相同的 16 个新场景，每处两次</h2>
<small>圆点为分摊时延中位数，线段为中间一半。横轴为对数刻度，单位为毫秒。停算没有完整时延，计入严重。严重还包括走满但分摊至少十秒。</small>
<section><table><tr><th>策略</th><th>停算</th><th>严重</th><th>&lt;1s</th><th>中位</th>
<th><div style="display:flex;justify-content:space-between"><span>100</span><span>1千</span><span>1万</span><span>10万</span><span>100万</span></div></th>
<th>副本</th></tr>"""
MID = """</table></section>
<p><small>副本列为每图副本总数均值。A 至 C 共用同一等分数起点。最后四行分别单独改动训练后的 E。</small></p>
<h2>训练中实际抽到的部署</h2>
<p><small>每 8 批合并 64 张图。表头为末批编号，每列场景不同，不能作为固定检验集的学习曲线。浅色到深色表示同一列数值从低到高。</small></p>"""
NAMES = dict(A0="A–C 起点",D0="D 起点",E0="E 起点",A="A 全局",B="B 加阶段",C="C 加固定节点",
             D="D 局部网络",E="E 完整图网络",add="仅可加项",rank1="另加一维交互",topology="错配路径",chain="错配前后继")


def strip(q,m,r):
    def x(v):
        return max(2,min(398,(log10(v)-2)*100))
    ticks = ''.join(f'<path d="M{p} 0v24" stroke="#bdcbd1"/>' for p in [2,100,200,300,398])
    return (f'<svg viewBox="0 0 400 24" role="img"><title>{q:.1f} / {m:.1f} / {r:.1f} ms</title>{ticks}'
            f'<path d="M{x(q)} 12H{x(r)}" stroke="#479991" stroke-width="5"/>'
            f'<circle cx="{x(m)}" cy="12" r="6" fill="#143349"/></svg>')


def plot(root,models,arms,ev,train,stats):
    html = [HEAD]
    for k,code in zip(models,"ab"):
        html.append(f'<article class="{code}">'+START)
        for t,name in NAMES.items():
            f,s,u,m,q,r,_,_,_,c,*rest = stats(ev[k,t])
            html.append(('<tr class="focus">' if t=="E" else '<tr>')+
                        f'<td>{name}</td><td>{f}</td><td>{s}</td><td>{u}</td><td>{m:.1f}</td>'
                        f'<td class="dis">{strip(q,m,r)}</td><td>{c:.1f}</td></tr>')
        html.append(MID)
        tr = {t:[stats(sum([b["rows"] for b in train[k,t][i:i+8]],[]))
                 for i in range(0,96,8)] for t in arms}
        for j,label in [(3,"中位数 (ms)"),(1,"严重次数"),(2,"低于一秒次数"),(9,"平均副本数"),(10,"平均单副本阶段数")]:
            html.append(('<details open>' if j==3 else '<details>')+f'<summary>{label}</summary><section><table>')
            html.append('<tr><th>策略</th>'+''.join(f'<th>{i}</th>' for i in range(8,97,8))+'</tr>')
            for t in arms:
                html.append(f'<tr><td>{NAMES[t]}</td>')
                for i,row in enumerate(tr[t]):
                    v = [g[i][j] for g in tr.values()]
                    a = (row[j]-min(v))/(max(v)-min(v) or 1)*.34
                    value = str(row[j]) if j in (1,2) else f'{row[j]:.1f}'
                    html.append(f'<td style="background:rgba(35,142,135,{a:.3f})">{value}</td>')
                html.append('</tr>')
            html.append('</table></section></details>')
        html.append('</article>')
    html.append('<p>分摊时延为完成请求时延加在途请求已历时间之和除以到达数。低于一秒不能证明长期承载。来源为 REBUILD133 及 REBUILD132 的原始记录。</p></html>')
    (root/"comparison.html").write_text("\n".join(html),encoding="utf8")
