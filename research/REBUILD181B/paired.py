"""Render independent panels only after audited, naturally settled runs."""
import json
import math
from pathlib import Path

from PIL import Image, ImageDraw

from research.REBUILD180.plot import INK, SOFT, GRID, COLORS, SCALE, font, training, aggregate
from research.REBUILD180 import plot

ROOT = Path(__file__).resolve().parents[2]/'runs/results/REBUILD181B'
plot.ROOT = ROOT


def read(name):
    return json.loads((ROOT/name).read_text('utf8'))


def load_panels():
    a = read('audit_0512_G1_L1_G2_L2.json')
    b = read('audit_1280_G2_L2.json')
    if a['input_signatures'] != b['input_signatures']:
        raise ValueError('different evaluation inputs')
    rows = {}
    for name in ('G1','L1','G2','L2'):
        values = {32:a[name]['early'],512:a[name]['main']}
        if name.endswith('2'):
            if b[name]['early']!=values[32] or b[name]['main']!=values[512]:
                raise ValueError(name)
            values.update({k:b[name][f'main_{k}'] for k in (1000,1280)})
        rows[name] = values
    ns = {v['n'] for row in rows.values() for v in row.values()}
    if len(ns)!=1:
        raise ValueError('different request volume')
    return rows,ns.pop()


def render(rows,n):
    w,h=1650,1090
    im=Image.new('RGB',(w*SCALE,h*SCALE),'white')
    d=ImageDraw.Draw(im)
    def xy(x,y): return round(x*SCALE),round(y*SCALE)
    def text(x,y,s,size=22,color=INK,bold=False,anchor='lm'):
        d.text(xy(x,y),s,font=font(size,bold),fill=color,anchor=anchor)
    def line(x,y,u,v,color=GRID,width=1):
        d.line([xy(x,y),xy(u,v)],fill=color,width=round(width*SCALE))
    text(62,52,'Agent-D    /    REBUILD181B',23,COLORS[0],True)
    text(1588,52,'随机初始化    ·    仅训练种子 181002 跑到第 1,280 次',22,SOFT,anchor='rm')
    text(60,114,'训练回报与未见场景时延',42,INK,True)
    text(62,174,'01   从零训练的批次回报',28,INK,True)
    text(1588,174,'G2 图注意力和 L2 共享系数各 15,360 次计分部署。失败批次全部保留。',21,SOFT,anchor='rm')
    data={key:training(key) for key in ('G2','L2')}
    if any(len(r)!=1280 for r in data.values()):
        raise ValueError('incomplete training')
    # Nonoverlapping windows. No drawing connections across checkpoints in the test panel.
    steps=list(range(32,1281,32))
    series={k:[aggregate(r[i-32:i]) for i in steps] for k,r in data.items()}
    def tr(v): return v/.30 if v<=.30 else 1+math.log10(v/.30)
    cap=max(max(v) for v in series.values())
    ticks=[.20,.25,.30]+[float(10**i) for i in range(max(0,math.ceil(math.log10(cap)))+1)]
    def X(k): return 178+(1558-178)*(k-32)/(1280-32)
    def Y(v): return 235+279*(tr(v)-tr(.175))/(tr(ticks[-1])-tr(.175))
    for t in ticks:
        if t==.25 or (t==.30 and abs(Y(t)-Y(.2))<24):
            continue
        line(169,Y(t),1569,Y(t))
        text(148,Y(t),'−'+(f'{t:.2f}' if t<1 else f'{t:,.0f}'),18,SOFT,anchor='rm')
    for step in (32,256,512,768,1024,1280):
        line(X(step),228,X(step),519,'#EEF2F6')
        text(X(step),540,f'{step:,}',18,SOFT,anchor='mm')
    for j,(key,ys) in enumerate(series.items()):
        color=COLORS[j]
        text(68,306+j*34,key,21,color,True)
        for i,v in enumerate(ys):
            x,y=X(steps[i]),Y(v)
            if i:
                line(X(steps[i-1]),Y(ys[i-1]),x,y,color,2)
            d.ellipse((xy(x-3,y-3),xy(x+3,y+3)),fill=color)
    text(62,580,'纵轴为负时延（秒），−0.30 秒以下为对数刻度。横轴为更新次数，每点汇总不重叠的 32 批，按请求量加权。',20,SOFT)
    line(62,617,1588,617)
    text(62,662,'02   独立长流评价',28,INK,True)
    text(1588,662,f'每格均为相同的 {n:,} 个请求。时延越低越好。',21,SOFT,anchor='rm')
    text(66,716,'模型',20,SOFT,True)
    for i,k in enumerate((32,512,1000,1280)):
        text(460+315*i,716,f'第 {k:,} 次更新后',21,SOFT,True,'mm')
    for i,(key,values) in enumerate(rows.items()):
        y=769+i*55
        line(62,y-26,1588,y-26)
        text(68,y,key+'    '+('图注意力' if key.startswith('G') else '共享系数'),22,COLORS[i%2],True)
        for j,k in enumerate((32,512,1000,1280)):
            s='未安排' if k not in values else f"{values[k]['mean_s']*1000:,.2f} ms   /   {values[k]['severe']} 次"
            text(460+j*315,y,s,22,INK if k in values else SOFT,False,'mm')
    line(62,972,1588,972)
    text(62,1008,'各格为全请求平均端到端时延 / 周期末积压过万次数。每个检查点均含 3 个场景 × 168 周期，最后自然结清。',20,SOFT)
    text(62,1048,'第 32 次沿用第 512 次的评估温度。其余使用各检查点实际推理温度。训练轨迹、开发集与独立评价分别统计。',20,SOFT)
    return im.resize((w,h),Image.Resampling.LANCZOS)


if __name__ == '__main__':
    render(*load_panels()).save(ROOT/'learning_and_long_runs.png',dpi=(180,180))
