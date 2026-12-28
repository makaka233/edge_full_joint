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
    matched = read('matched_0768.json')
    if a['input_signatures'] != b['input_signatures']:
        raise ValueError('different evaluation inputs')
    rows = {}
    for name in ('G1','L1','G2','L2'):
        values = {32:a[name]['early'],512:a[name]['main']}
        if name.endswith('2'):
            if b[name]['early']!=values[32] or b[name]['main']!=values[512]:
                raise ValueError(name)
            for k in (32,512):
                if matched[name][str(k)]['mean_s']!=values[k]['mean_s']:
                    raise ValueError('unmatched anchor')
            values.update({k:matched[name][str(k)] for k in (128,256,768)})
            values.update({k:b[name][f'main_{k}'] for k in (1000,1280)})
        rows[name] = values
    ns = {v['n'] for row in rows.values() for v in row.values()}
    if len(ns)!=1:
        raise ValueError('different request volume')
    return rows,ns.pop()


def render(rows,n):
    w,h=1650,1510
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
    # Nonoverlapping windows. Each evaluation point is a full independent replay.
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
    text(62,662,'02   第 128 次更新以后的长流时延',28,INK,True)
    text(1588,662,'单位为毫秒，越低越好。每个点均为单独仿真，连线仅标明相邻观测。',21,SOFT,anchor='rm')
    marks = (128,256,512,768,1000,1280)
    means = [[1000*rows[key][k]['mean_s'] for k in marks] for key in data]
    lo=10*math.floor((min(map(min,means))-2)/10)
    hi=10*math.ceil((max(map(max,means))+2)/10)
    def X2(k): return 178+(1558-178)*(k-128)/(1280-128)
    def Y2(v): return 720+244*(hi-v)/(hi-lo)
    for v in range(lo,hi+1,10*max(1,math.ceil((hi-lo)/70))):
        line(169,Y2(v),1569,Y2(v))
        text(143,Y2(v),str(v),18,SOFT,anchor='rm')
    for k in marks:
        line(X2(k),715,X2(k),968,'#EEF2F6')
        text(X2(k),991,f'{k:,}',18,SOFT,anchor='mm')
    for j,(key,ys) in enumerate(zip(data,means)):
        color=COLORS[j]
        text(54,790+j*35,key,21,color,True)
        for i,v in enumerate(ys):
            x,y=X2(marks[i]),Y2(v)
            if i:
                line(X2(marks[i-1]),Y2(ys[i-1]),x,y,color,3)
            d.ellipse((xy(x-6,y-6),xy(x+6,y+6)),fill=color)
    line(62,1037,1588,1037)
    text(62,1082,'03   主场景的全部检查点',28,INK,True)
    text(1588,1082,f'每格均为相同的 {n:,} 个请求。第 128、256、768 次为补测。',21,SOFT,anchor='rm')
    text(66,1136,'模型',20,SOFT,True)
    for i,k in enumerate((32,*marks)):
        text(349+191*i,1136,f'第 {k:,} 次',20,SOFT,True,'mm')
    for i,(key,values) in enumerate(rows.items()):
        y=1189+i*55
        line(62,y-26,1588,y-26)
        text(68,y,key+'    '+('图注意力' if key.startswith('G') else '共享系数'),22,COLORS[i%2],True)
        for j,k in enumerate((32,*marks)):
            s='未安排' if k not in values else f"{values[k]['mean_s']*1000:,.2f}  /  {values[k]['severe']}"
            text(349+j*191,y,s,20,INK if k in values else SOFT,False,'mm')
    line(62,1392,1588,1392)
    text(62,1428,'各格为全请求平均端到端时延（毫秒） / 周期末积压过万次数。每个检查点均含 3 个场景 × 168 周期，最后自然结清。',20,SOFT)
    text(62,1468,'第 32 至 768 次统一采用第 512 次的温度。第 1,000 和 1,280 次保留各自实际推理温度。训练轨迹与独立评价分别统计。',20,SOFT)
    return im.resize((w,h),Image.Resampling.LANCZOS)


if __name__ == '__main__':
    render(*load_panels()).save(ROOT/'learning_and_long_runs.png',dpi=(180,180))
