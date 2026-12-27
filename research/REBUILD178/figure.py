"""Generate a self-contained SVG from completed audited REBUILD178 reports."""
from html import escape
import json
from math import log10
from pathlib import Path
from research.REBUILD178.report import evaluate
from training.assess178 import compare_runs

ROOT = Path(__file__).resolve().parents[2] / 'runs' / 'results' / 'REBUILD178'
SERIES = [('178001_a','#59697b'),('178002_b','#08766a'),('178003_b','#b45726')]


def run():
    reports=[]
    for key,color in SERIES:
        obj=json.loads((ROOT/f'report_{key}'/'report.json').read_text('utf8'))
        if (obj['preview'] or obj['source']!='F_'+key or obj['training']['steps']!=96 or
                not obj['ind']['96']['paired']['inputs_match']):
            raise ValueError(f'{key} incomplete')
        reports.append((key[-1].upper()+' · '+key[:6],color,obj))
    shared = []
    for _,_,obj in reports[1:]:
        source = ROOT / obj['source']
        directory = ROOT / ('shared'+obj['source'][1:]+'_s96')
        shared.append(evaluate(directory,source,96,obj['dll_sha256']))
    between = compare_runs(ROOT/shared[0]['run'],ROOT/shared[1]['run'],96,96)
    (ROOT/'shared_178002_178003.json').write_text(json.dumps(
        dict(panels=shared,paired=between),indent=2,allow_nan=False)+'\n','utf8')
    for p in shared:
        a=p['aggregate']
        print(p['run'],a['arrived'],a['mean_s'],a['pending_gt_10000'],a['peak_pending'],
              a['replica_mean'],[v['mean_s'] for v in p['scenarios']])
    doc=['<svg xmlns="http://www.w3.org/2000/svg" width="1140" height="742" viewBox="0 0 1140 742">',
         '<rect width="1140" height="742" rx="12" fill="#fbfcff"/>',
         '<g font-family="Microsoft YaHei UI, Microsoft YaHei, Noto Sans CJK SC, sans-serif" fill="#172d42">']

    def text(x,y,v,size=16,color='#172d42',align='start',weight=400):
        doc.append(f'<text x="{x}" y="{y}" font-size="{size}" fill="{color}" '
                   f'text-anchor="{align}" font-weight="{weight}">{escape(str(v))}</text>')

    text(44,46,'REBUILD178    从零训练与独立连续评估',26,weight=700)
    text(44,79,'真实请求平均端到端时延（秒）  ·  每点汇总 16 次更新，按请求数加权  ·  纵轴为对数刻度',16)
    for i,(name,color,_) in enumerate(reports):
        text(606+171*i,45,name,17,color,weight=600)

    def y(v):
        return round(383-65*log10(v/.1),2)

    def x(i):
        return 175+i*167

    for v in (.1,1,10,100,1000):
        doc.append(f'<path d="M103 {y(v)} H1089" stroke="#d1dce5"/>')
        text(88,y(v)+5,v,15,'#577083','end')
    for i in range(6):
        text(x(i),411,f'{i*16+1} – {i*16+16}',16,'#455e70','middle')
    for name,color,obj in reports:
        points=[(x(i),y(b['mean_s'])) for i,b in enumerate(obj['training']['blocks'])]
        coords=' '.join(f'{u},{v}' for u,v in points)
        doc.append(f'<polyline fill="none" stroke="{color}" stroke-width="3" points="{coords}"/>')
        for u,v in points:
            doc.append(f'<circle cx="{u}" cy="{v}" r="5" fill="{color}" stroke="white"/>')

    text(44,459,'固定初末策略，同一训练种子内逐周期配对',21,weight=700)
    cols=[49,327,493,690,885,1068]
    titles=['训练种子','初始时延（秒）','末次时延（秒）','过万边界数 / 504','末次峰值积压','训练分钟']
    doc.append('<rect x="36" y="478" width="1067" height="36" rx="4" fill="#e7eef4"/>')
    for i,v in enumerate(titles):
        text(cols[i],502,v,15,align='end' if i else 'start',weight=600)
    for j,(name,color,obj) in enumerate(reports):
        a,b=[obj['ind'][s]['aggregate'] for s in ('0','96')]
        vals=[name,f"{a['mean_s']:,.2f}",f"{b['mean_s']:,.4f}",
              f"{a['pending_gt_10000']} → {b['pending_gt_10000']}",
              f"{b['peak_pending']:,}",f"{obj['training']['elapsed_s']/60:.1f}"]
        for i,v in enumerate(vals):
            text(cols[i],546+41*j,v,18,color if i==0 else '#172d42',
                 'end' if i else 'start',600 if i in (0,2) else 400)
    text(46,683,'每行独立检验 3 条未见请求流，每条连续部署 168 次，全部请求自然结清。各行的请求流不同。',16)
    text(46,712,'“过万边界数”统计部署周期末未完成请求超过 10,000 的次数。该指标只用于报告。训练时间不含独立评估。',15,'#4d6477')
    doc.append('</g></svg>')
    path=ROOT/'training_and_evaluation.svg'
    path.write_text('\n'.join(doc),'utf8')
    print(path)


if __name__=='__main__':
    run()
