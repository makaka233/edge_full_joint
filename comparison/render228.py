"""Render audited, request-weighted evidence as a standalone local report."""
from html import escape
from comparison.report228 import read
from training.physical228 import ROOT

TITLES={'jointsearch':'联合搜索','portfolio':'强组合','entire':'优化整服','fillfit':'计算适配后补阶段',
        'fillbalance':'均衡后补阶段','wholefit':'计算适配整服','wholebalance':'均衡整服',
        'summary':'简化信息','jointsearchzero':'联合搜索无试算','portfoliozero':'强组合无试算'}
COLORS=['#99a8b9','#4a93d0','#14786f','#dd8734']
KEYS=['uploadMS','ingressMS','computeMS','interMS']


def view(tag,title):
    d=ROOT/tag
    a=read(d/'audit.json')
    z=a['summary']
    h=z['jointsearch']
    order=['jointsearch','portfolio','entire','fillfit','fillbalance','wholefit','wholebalance','summary',
           'jointsearchzero','portfoliozero']
    out=f'<section><h2>{title}</h2><p>每种方法 {h["q"]:,.0f} 个请求 · {a["manifest"]["count"]} 个系统 · 每系统 3 小时到达后结清</p>'
    out+='<p>'+''.join(f'<i style="background:{c}"></i>{k}　' for c,k in zip(COLORS,['上传','入口','计算','阶段间']))+'</p>'
    out+='<table><tr><th>部署方法</th><th>分项时间</th><th>总计 ms</th><th>有线占比</th><th>联合搜索节省 ms</th></tr>'
    peak=max(v['delayMS'] for v in z.values())
    for m in order:
        v=z[m]
        parts=''.join(f'<span style="background:{c};width:{100*v[k]/peak:.6f}%" title="{label} {v[k]:.3f} ms"></span>'
                      for c,k,label in zip(COLORS,KEYS,['上传','入口','计算','阶段间']))
        delta=v['delayMS']-h['delayMS']
        out+=f'<tr><td>{TITLES[m]}</td><td><div>{parts}</div></td><td>{v["delayMS"]:.2f}</td><td>{100*v["wired"]:.2f}%</td><td>{delta:+.2f}</td></tr>'
    out+='</table><p>每组横条按组内最长总时延等比例显示。悬停查看分项。正值表示联合搜索更快。各批独立判断。</p>'
    out+='<details open><summary>每个系统的请求量及平均时延（ms）</summary><table><tr><th>系统种子</th><th>请求数</th>'
    out+=''.join('<th>'+escape(TITLES[m])+'</th>' for m in order[:4])+'<th>联合搜索最长请求</th></tr>'
    for row in read(d/'diagnosis.json')['systems']:
        out+=f'<tr><td>{row["seed"]}</td><td>{row["q"]:,.0f}</td>'
        for m in order[:4]:
            v=read(d/str(row['seed'])/(m+'.json'))
            out+=f'<td>{v["ms"]:.2f}</td>'
            if m=='jointsearch':tail=v['max_delay']
        out+=f'<td>{tail:.2f} s</td></tr>'
    out+='</table></details></section>'
    return out


def render():
    body="""<!doctype html><html lang="zh-CN"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>协同边缘计算 · 物理验证</title>
<style>body{font:15px/1.55 system-ui;color:#132c3b;background:#f1f4f5;margin:4vw auto;max-width:1060px;padding:0 16px}
section{border:1px solid #cfdbdf;background:white;padding:24px;margin:24px 0;overflow:auto;border-radius:12px}
h1,h2{line-height:1.2;margin:0}p{color:#475e70}table{font-variant-numeric:tabular-nums;border-collapse:collapse;width:100%;min-width:740px}
td,th{text-align:right;padding:8px 6px;border-bottom:1px solid #e4eaeb}td:first-child,th:first-child{text-align:left}
th{color:#496272;font-weight:500}td div{display:flex;width:100%;min-width:220px;height:17px}
i{display:inline-block;width:12px;height:12px;margin-right:5px}summary{cursor:pointer;color:#14786f}
b{color:#9f401f}tr:hover{background:#f2f8fa}</style>
<h1>分阶段部署能节省多少时延？</h1><p><b>联合验收未通过</b>　所有请求按数量加权，保留积压与排空时间。部署采用监督评分和物理试算，未训练强化学习策略。</p>"""
    body+=view('evaluation','独立评价')+view('transfer','设备配置与订阅群体变化后的迁移评价')
    body+=view('risk','加入局部承载预估后的未见系统')+view('recovery','积压系统复测（不计入未见系统）')
    return body+'</html>'
