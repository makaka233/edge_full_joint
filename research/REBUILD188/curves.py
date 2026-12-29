"""Build figures exclusively from recorded REBUILD188 updates and completed evaluations.

python -B research/REBUILD188/curves.py --sources G1 T1 --limit 128
python -B research/REBUILD188/curves.py --sources G1 T1 G2 T2 --limit 2048

Linear axes, full extremes, disjoint blocks. No rollout, fitting or selection
of checkpoints. A comparison only displays evaluations actually completed.
"""
import argparse
from functools import lru_cache
import json
import math
from pathlib import Path
import re
from statistics import median

from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[2]/'runs'/'results'/'REBUILD188'
PANEL = {'dev': (12, [188811,188812,188813]), 'main': (168, [188921,188922,188923])}
INK, MUTED, GRID, FAINT = '#162F46', '#445D72', '#DDE5EC', '#90A9BA'
COLORS = {'G1':'#006F73', 'T1':'#AC5600', 'G2':'#374AA3', 'T2':'#983B77'}
ALERT = '#AE3837'
WIDTH, LEFT, RIGHT = 2380, 178, 2296
FACTOR = 2


def require(ok, message):
    if not ok:
        raise ValueError(f'Invalid REBUILD188 curve input: {message}')


def updates(source, limit):
    path = ROOT/source/'updates.jsonl'
    require(path.resolve().parent.parent == ROOT.resolve(), path)
    result = []
    with path.open('rb') as log:
        for index,line in enumerate(log,1):
            if not line.endswith(b'\n'):
                break  # a live writer can still be publishing this record
            r = json.loads(line)
            extra = r.get('extra',r.get('check',{}).get('extra'))
            require(r['step'] == index and r['deployments'] == index*9 and extra in (0,1)
                    and r['arrivals'] > 0 and math.isfinite(r['total_delay_s']) and r['mean_s'] > 0.
                    and r['reward'] == -r['mean_s']
                    and math.isclose(r['mean_s'],r['total_delay_s']/r['arrivals'],rel_tol=3.e-8)
                    and 0 <= r['pending_10k'] <= 9 and (r['pending_peak'] > 10000) == (r['pending_10k']>0)
                    and r.get('mode',14) == 14 and math.isfinite(r['elapsed']) and r['elapsed'] >= 0
                    and (not result or r['elapsed'] >= result[-1]['elapsed']), (source,index))
            row = {k:r[k] for k in ('step','mean_s','reward','arrivals','total_delay_s','pending_10k',
                                     'pending_peak','elapsed','mean_k','deployments')}
            row['extra'] = int(extra)
            result.append(row)
            if index == limit:
                break
    require(result and (not limit or len(result) == limit), (source,len(result),limit))
    return result


def block(rows):
    n = sum(r['arrivals'] for r in rows)
    total = math.fsum(r['total_delay_s'] for r in rows)
    delays = [1000*r['mean_s'] for r in rows]
    severe = sum(r['pending_10k'] for r in rows)
    return dict(first=rows[0]['step'],last=rows[-1]['step'],size=len(rows),
                scored_requests=n,total_delay_s=total,weighted_reward=-total/n,
                weighted_ms=1000*total/n,median_ms=median(delays),
                min_ms=min(delays),max_ms=max(delays),above_2s=sum(x>2000 for x in delays),
                pending_10k=severe,peak=max(r['pending_peak'] for r in rows),
                boundaries=9*len(rows),severe_rate=severe/(9*len(rows)),
                extra=sum(r['extra'] for r in rows),elapsed_s=rows[-1]['elapsed'],
                mean_k=math.fsum(r['mean_k'] for r in rows)/len(rows))


def panel(source, tag, limit, registry):
    periods, seeds = PANEL[tag]
    points = []
    for path in sorted(ROOT.glob(f'{tag}_{source}_[0-9][0-9][0-9][0-9]/summary.json')):
        step = int(path.parent.name[-4:])
        if step > limit:
            continue
        h = json.loads(path.read_text('utf8'))
        if not h.get('complete'):
            continue
        cfg = h['config']
        require(cfg['source'] == source and cfg['step'] == step and cfg['periods'] == periods
                and cfg['seeds'] == seeds and cfg['modes'] == [14] and not cfg['fixed']
                and cfg['ablate'] == 'none' and cfg['run'] == path.parent.name, path)
        flows = sorted(h['flows'],key=lambda f:f['seed'])
        require([f['seed'] for f in flows] == seeds, path)
        series = []
        for f in flows:
            require(f['mode'] == 14 and f['periods'] == periods and f['completed'] == f['n'] > 0,
                    (path,f['seed'],'settlement'))
            key = (tag,f['seed'])
            identity = (f['inputs'],f['n'])
            require(f['inputs'] and identity == registry.setdefault(key,identity),
                    (path,f['seed'],'unmatched external inputs'))
            series.append(dict(seed=f['seed'],n=f['n'],ms=1000*f['request_s']/f['n'],
                               peak=f['peak'],severe=f['severe'],inputs=f['inputs']))
        n = sum(f['n'] for f in flows)
        value = math.fsum(f['request_s'] for f in flows)/n
        a = h['aggregate']['14']
        require(math.isfinite(value) and value > 0 and math.isclose(value,a['mean_s'],rel_tol=3.e-8)
                and n == a['n'] and a['severe'] == sum(f['severe'] for f in flows), path)
        baseline = points[0]['ms'] if points else value*1000
        points.append(dict(step=step,ms=1000*value,n=n,severe=a['severe'],peak=a['peak'],
                           gain_from_first_ms=baseline-1000*value,flows=series,summary=str(path.relative_to(ROOT))))
    return points


@lru_cache(None)
def font(size,bold=False):
    for name in ('msyhbd.ttc' if bold else 'msyh.ttc','NotoSansSC-VF.ttf',
                 '/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc'):
        try:
            return ImageFont.truetype(name,size*FACTOR)
        except OSError:
            continue
    raise RuntimeError('Need a Chinese font (Microsoft YaHei or Noto Sans CJK)')


def extent(value):
    unit = 10**(math.floor(math.log10(max(value,1e-6)))-1)
    return math.ceil(value/unit)*unit


class Figure:
    def __init__(self,height):
        self.height = height
        self.image = Image.new('RGB',(WIDTH*FACTOR,height*FACTOR),'white')
        self.draw = ImageDraw.Draw(self.image)

    @staticmethod
    def pt(x,y):
        return round(x*FACTOR), round(y*FACTOR)

    def label(self,x,y,text,size=24,color=INK,bold=False,anchor='lm',width=None):
        text = str(text)
        while width and size > 12 and font(size,bold).getlength(text)>width*FACTOR:
            size -= 1
        self.draw.text(self.pt(x,y),text,font=font(size,bold),fill=color,anchor=anchor)

    def path(self,points,color,width):
        if len(points)>1:
            self.draw.line([self.pt(*v) for v in points],fill=color,width=max(1,round(width*FACTOR)),joint='curve')

    def line(self,x0,y0,x1,y1,color=GRID,width=1):
        self.path([(x0,y0),(x1,y1)],color,width)

    def dot(self,x,y,color,r=4):
        self.draw.ellipse([self.pt(x-r,y-r),self.pt(x+r,y+r)],fill=color)

    def axes(self,x0,x1,top,height,horizon,scale,*,negative=False,fraction=False,ticks=8):
        def X(v):
            return x0+(x1-x0)*v/horizon
        def Y(v):
            return top+height*(-v/scale if negative else 1-v/scale)
        bottom=top+height
        for k in sorted({round(horizon*j/ticks) for j in range(ticks+1)}):
            self.line(X(k),top,X(k),bottom)
            self.label(X(k),bottom+26,k,22,MUTED,anchor='mm')
        for j in range(6):
            v = scale*j/5*(-1 if negative else 1)
            txt = '0' if not j else (f'{v:.0%}' if fraction else
                  f'{v:,.3f}' if scale<10 else f'{v:,.2f}' if scale<100 else f'{v:,.1f}')
            self.line(x0,Y(v),x1,Y(v),GRID if j else '#7C8D99',1.1)
            self.label(x0-14,Y(v),txt.replace('-','−'),22,MUTED,anchor='rm',width=135)
        return X,Y

    def save(self,path):
        with self.image.resize((WIDTH,self.height),Image.Resampling.LANCZOS) as result:
            result.save(path,dpi=(180,180))
        self.image.close()


def color(name):
    return COLORS.get(name,'#197468')


def draw_training(source,entry,limits,path):
    rows, blocks, total = entry['rows'],entry['blocks'],entry['total']
    n = len(rows)
    f = Figure(1880)
    text = f.label
    c = color(source)
    text(75,49,f'Agent-D    /    REBUILD188      ·      {source}',30,c,True)
    text(RIGHT,49,f'{n:,} 次更新     ·     {9*n:,} 次计分部署     ·     {total["extra"]:,} 次承接     ·     {total["elapsed_s"]/60:,.1f} 分钟',
         26,INK,True,'rm')
    text(73,118,'全请求训练表现',47,INK,True)
    text(RIGHT,120,'横轴为实际更新次数，纵轴均为线性。同次生成的各组图使用相同量程。',26,MUTED,anchor='rm')
    f.line(74,171,RIGHT,171,width=2)

    def heading(y,title,detail):
        text(74,y,title,30,INK,True)
        text(RIGHT,y,detail,24,MUTED,anchor='rm',width=1500)

    heading(212,'01    原始 Reward（秒）',
            f'浅色为每批负平均时延，深色横线为每 {entry["block_size"]} 批按计分请求数加权的结果。全部批次加权 Reward 为 {total["weighted_reward"]:,.4f} 秒。')
    X,Y = f.axes(LEFT,RIGHT,267,317,n,limits['reward_s'],negative=True)
    pts = [(X(r['step']),Y(r['reward'])) for r in rows]
    f.path(pts,FAINT,1.6)
    for x,y in pts:
        f.dot(x,y,FAINT,min(3.,1060/n))
    for b in blocks:
        f.line(X(b['first']-.7),Y(b['weighted_reward']),X(min(n,b['last']+.2)),Y(b['weighted_reward']),c,4)
    heading(686,'02    逐批平均时延的分块中位数（毫秒）',
            f'每块纳入全部批次，末块按实际批数计算。全程中位数 {total["median_ms"]:,.2f} 毫秒，末块 {blocks[-1]["median_ms"]:,.2f} 毫秒。')
    X,Y = f.axes(LEFT,RIGHT,741,206,n,limits['median_ms'])
    for b in blocks:
        a,z = X(b['first']-.7), X(min(n,b['last']+.2))
        f.line(a,Y(b['median_ms']),z,Y(b['median_ms']),c,5)
    heading(1049,'03    0 至 2 秒放大图（毫秒）',
            f'显示逐批平均值。顶端三角标出超界的 {total["above_2s"]:,} 批。此图仅作放大，不判定单次部署是否正常。')
    X,Y = f.axes(LEFT,RIGHT,1104,214,n,2000.)
    line=[]
    for row in rows:
        x = X(row['step'])
        ms=1000*row['mean_s']
        if ms <= 2000:
            line.append((x,Y(ms)))
            f.dot(x,Y(ms),c,min(3.7,1200/n))
        else:
            f.path(line,c,1.5)
            line=[]
            y = Y(2000)
            w = min(5.,1000/n)
            f.draw.polygon([f.pt(x-w,y-2),f.pt(x+w,y-2),f.pt(x,y-11)],fill=ALERT)
    f.path(line,c,1.5)
    heading(1420,'04    每批严重积压边界占比',
            f'每批 9 个实际计分边界，期末在途超过 10,000 记一次。共 {total["pending_10k"]:,} / {9*n:,} 次，峰值 {total["peak"]:,} 条。')
    X,Y=f.axes(LEFT,RIGHT,1473,181,n,1.,fraction=True)
    for r in rows:
        if r['pending_10k']:
            x=X(r['step'])
            f.line(x,Y(0.),x,Y(r['pending_10k']/9),ALERT,min(16.,1660/n))
    if not total['pending_10k']:
        text((LEFT+RIGHT)/2,Y(.5),'未出现过万计分边界',24,MUTED,anchor='mm')
    f.line(75,1739,RIGHT,1739,width=2)
    text(75,1781,'每批 4 条轨迹各含 3 次部署，共享已执行的前缀。计分包括期初在途请求的历史等待和最终自然结清。',24,INK,True)
    text(75,1829,'计分请求按轨迹累计，共享前缀会重复计入。图 04 按实际执行去重，不计额外承接。分块中位数只作诊断。',23,MUTED)
    f.save(path)

def draw_evaluation(data,tag,path):
    periods,seeds = PANEL[tag]
    selected = {name:r[tag] for name,r in data.items() if r[tag]}
    if not selected:
        return
    keys = sorted({p['step'] for series in selected.values() for p in series})
    top = max(32,max(keys))
    y_cap = extent(max(p['ms'] for series in selected.values() for p in series))
    chunks = [keys[i:i+11] for i in range(0,len(keys),11)]
    height = 964+sum(104+82*len(selected) for part in chunks)
    f = Figure(height)
    text=f.label
    mode = '开发集' if tag=='dev' else '独立长流'
    text(76,44,f'Agent-D    /    REBUILD188       ·       {mode}',28,INK,True)
    text(RIGHT,44,f'固定外部流 {seeds[0]} 至 {seeds[-1]}      ·      各 {periods} 个连续周期      ·      自然结清',
         25,MUTED,anchor='rm')
    text(73,113,'全请求平均端到端时延（毫秒）',44,INK,True)
    for j,name in enumerate(selected):
        x=RIGHT-195*(len(selected)-j)
        f.line(x,116,x+42,116,color(name),4)
        f.dot(x+21,116,color(name),7)
        text(x+61,116,name,27,color(name),True,width=105)
    f.line(75,169,RIGHT,169,width=2)
    text(75,213,'横轴为真实更新次数，纵轴为线性时延。每个点合并三条外部流的全部请求。缺少评估的位置不补值。',25,MUTED)
    X,Y=f.axes(LEFT,RIGHT,275,472,top,y_cap)
    for j,(name,series) in enumerate(selected.items()):
        shade=color(name)
        # Steps are quantitative on the axis, so 0 and 32 can be close.
        # The table below shows every point with its exact checkpoint label.
        points=[(X(v['step']),Y(v['ms'])) for v in series]
        f.path(points,shade,3)
        for x,y in points:
            if j%2:
                f.draw.rectangle([f.pt(x-5,y-5),f.pt(x+5,y+5)],fill=shade)
            else:
                f.dot(x,y,shade,7)
    y=850
    for part in chunks:
        col = (RIGHT-330)/len(part)
        text(75,y,'更新次数',23,MUTED,True)
        for i,k in enumerate(part):
            text(330+col*(i+.5),y,k,23,MUTED,True,'mm')
        f.line(75,y+26,RIGHT,y+26,width=2)
        y+=57
        for source,series in selected.items():
            by_k={v['step']:v for v in series}
            text(75,y,f'{source}  平均时延',24,color(source),True)
            text(75,y+34,'过万边界数',21,MUTED)
            for i,k in enumerate(part):
                v=by_k.get(k)
                xx=330+col*(i+.5)
                text(xx,y,'—' if not v else f'{v["ms"]:,.2f}',24,color(source),True,'mm',col-10)
                text(xx,y+34,'—' if not v else str(v['severe']),21,ALERT if v and v['severe'] else MUTED,
                     anchor='mm')
            f.line(75,y+56,RIGHT,y+56)
            y+=82
        y+=47
    text(75,height-88,f'每个点覆盖 {periods*len(seeds)} 个周期边界。期末在途请求超过 10,000 记一次，结清前计数。',24,INK,True)
    text(75,height-42,'三条流按实际请求数加权。每条流的原值、各检查点相对首个可用评估点的改善量和输入指纹见配套 JSON。',23,MUTED)
    f.save(path)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--sources',nargs='+',required=True)
    p.add_argument('--limit',type=int,help='Require this many updates. Default: longest shared completed prefix.')
    p.add_argument('--block-size',type=int,default=32)
    p.add_argument('--training-only',action='store_true')
    p.add_argument('--tag',help='Optional suffix to separate alternative renderings')
    args=p.parse_args()
    if (len(set(args.sources))!=len(args.sources) or len(args.sources)>4 or
            any(not re.fullmatch('[a-zA-Z0-9_-]{1,32}',s) for s in args.sources) or
            (args.tag and not re.fullmatch('[a-zA-Z0-9_-]{1,32}',args.tag))):
        p.error('Use 1 to 4 distinct local source names and an optional simple tag.')
    if args.block_size < 1 or (args.limit is not None and args.limit<1):
        p.error('Specify positive update and block counts.')
    logs={s:updates(s,args.limit) for s in args.sources}
    n=min(map(len,logs.values()))
    data,registry={},{}
    size=args.block_size
    for name,raw in logs.items():
        rows=raw[:n]
        data[name]=entry=dict(rows=rows,total=block(rows),block_size=size,
                              blocks=[block(rows[j:j+size]) for j in range(0,n,size)])
        for tag in PANEL:
            entry[tag]=[] if args.training_only else panel(name,tag,n,registry)
        print(name, n, 'updates',9*n,'deployments',entry['total']['extra'],'carry',
              'reward',entry['total']['weighted_reward'],'median_ms',entry['total']['median_ms'],
              'severe',entry['total']['pending_10k'],flush=True)
    limits=dict(reward_s=extent(max(-r['reward'] for d in data.values() for r in d['rows'])),
                median_ms=extent(max(b['median_ms'] for d in data.values() for b in d['blocks'])))
    suffix=(f'_b{size}' if size!=32 else '')+(f'_{args.tag}' if args.tag else '')
    group=f'{n:04d}_'+'_'.join(args.sources)+suffix
    report=dict(sources=args.sources,limit=n,block_size=size,training_axes=limits,results=data,
                costs='The 4 paths share prefixes. Scored arrivals are counted per full trajectory, '
                      'not distinct arrivals on the physical carrier. No deletion or clipping.',
                incidence='9 unique scored executions per batch. Independent carry excluded.',
                detail='The 2 s view is a batch-level zoom, not the paired normal-period subset.',
                evaluation='Aggregate request seconds divided by total arrivals in three complete streams. '
                           'Gains are positive when delay falls relative to the first available point.')
    payload=json.dumps(report,allow_nan=False,indent=2)
    for source,r in data.items():
        path=ROOT/f'reward_{source}_{n:04d}{suffix}.png'
        draw_training(source,r,limits,path)
        print(path,flush=True)
    for tag in PANEL:
        if any(entry[tag] for entry in data.values()):
            path=ROOT/f'latency_{tag}_{group}.png'
            draw_evaluation(data,tag,path)
            print(path,flush=True)
    phase='train_' if args.training_only else ''
    path=ROOT/f'curves_{phase}{group}.json'
    path.write_text(payload,encoding='utf8')
    print(path,flush=True)


if __name__=='__main__':
    main()
