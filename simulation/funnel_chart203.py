"""P23 descriptive panels. Read only existing simulation outcomes, never call a planner."""
import json
from pathlib import Path
from functools import lru_cache
import sys
import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT=Path('runs/results/REBUILD203')


def describe(d,data):
    # The 18-second outcomes are independent of admission to the contender set.
    # Within a system these are paired observations, not independent replicates.
    rec=[]
    for row in data['systems']:
        seed=row['seed']
        base=d/f'trace_{seed}'
        with np.load(base.with_suffix('.generated.npz')) as f:
            ids,level,epoch=f['ids'],f['level'],f['epoch']
        with np.load(base.with_suffix('.npz')) as f:
            probe=f['rescore'].mean(axis=1)
            subset=f['contenders']
            chosen=f['locked']
            confirm=f['confirm']
        with np.load(base.with_suffix('.estimate.npz')) as f:
            scores=f['predicted']
        winner=chosen[0]
        delta=confirm-confirm[subset==winner]
        opp=(delta.max(axis=1)<-2.)
        wrong=(delta.min(axis=1)>2.)
        def row_stats(mask):
            return dict(n=int(mask.sum()),faster=int((opp&mask).sum()),slower=int((wrong&mask).sum()))
        x={str(i):row_stats((level[subset]==i)&(subset!=winner)) for i in range(4)}
        sort={}
        for k,v in [('own',scores[:,0]),('joint',scores[:,1]),('short',probe)]:
            top=np.argsort(v[subset],kind='stable')
            sort[k]=dict(faster=int((opp&(v[subset]<v[winner])).sum()),
                         slower=int((wrong&(v[subset]<v[winner])).sum()),
                         first_ms=float(-delta[top[0]].mean()),top4=int(opp[top[:4]].sum()))
        e=[0,48,96,144,192]
        # Same 3 s probes for each visited matrix, not the original optimization score.
        trace=[float(probe[ids[t,0]]) for t in e[:-1]]
        opportunity=[float(probe[ids[j:j+48]].min()) for j in e[:-1]]
        # Score the P22 winner using the exact same pre-deployment price function.
        # Diagnostic only. It was never offered to the independent P23 planners.
        simple=json.loads((d/f'{seed}_proxy23.json').read_text())['open_probe_ms']
        light=json.loads((d/f'{seed}_light23.json').read_text())['open_probe_ms']
        joint=np.asarray(simple['scores'])[:,1]
        top=np.asarray(simple['top'])
        assert len(top)==12 and int(top[0])==simple['selected']
        assert int(light['selected']) in top
        price=scores[winner,1]
        dist=joint-price
        rivals=row['arms']
        with np.load(d/f'{seed}_proxy23.npz') as f:
            area=f['target'][-1]
        with np.load(d/f'{seed}_light23.npz') as f:
            bits=int(np.count_nonzero(f['target'][-1]!=area))
        cross=dict(n=len(joint),p22=float(price),proxy=float(joint.min()),
                   gap_ms=float(rivals['proxy23']['ms']-rivals['linked192']['ms']),
                   beats=int((dist< -1.e-7).sum()),ties=int((np.abs(dist)<=1.e-7).sum()),
                   tied_first=int((np.abs(joint-joint.min())<=1.e-7).sum()),
                   spread=float(np.ptp(joint[top])),changes=bits,rerank=int(np.flatnonzero(top==light['selected'])[0])+1)
        rec.append(dict(seed=seed,n=row['n'],levels=x,ranking=sort,cross=cross,trace_probe=trace,
                        round_minimum=opportunity,selected_depth=level[chosen].tolist(),
                        selected_first=epoch[chosen].tolist()))
    def counts(key,sub):
        return {k:sum(t[key][sub][k] for t in rec) for k in rec[0][key][sub]}
    levels={str(i):counts('levels',str(i)) for i in range(4)}
    rank={k:counts('ranking',k) for k in rec[0]['ranking']}
    for k,v in rank.items():
        v['first_ms']=float(np.average([t['ranking'][k]['first_ms'] for t in rec],
                                      weights=[t['n'] for t in rec]))
    by_group={}
    for name,items in [('first',rec[:8]),('second',rec[8:]),('total',rec)]:
        def mean(field):
            return np.average([t[field] for t in items],axis=0,weights=[t['n'] for t in items]).tolist()
        by_group[name]=dict(trace_probe=mean('trace_probe'),round_minimum=mean('round_minimum'))
    note='Conditional on independent 3 s screening. Counts exclude the incumbent. first_ms is weighted gain vs incumbent on 18 s only. Not full returns.'
    (d/'selection.json').write_text(json.dumps(dict(note=note,levels=levels,ranking=rank,
        by_group=by_group,systems=rec),indent=2,allow_nan=False)+'\n',encoding='utf8')


@lru_cache(None)
def font(size,bold):
    return ImageFont.truetype('C:/Windows/Fonts/msyh'+('bd' if bold else '')+'.ttc',size)


def chart(d,data):
    rows=data['systems']
    groups=data['groups']
    ink,dim,good,bad='#102E43','#405C70','#006958','#AB401D'
    canvas=Image.new('RGB',(1570,1200),'#FFFFFF')
    pen=ImageDraw.Draw(canvas)
    def text(x,y,t,size=22,c=ink,bold=False,anchor='lm'):
        pen.text((x,y),t,font=font(size,bold),fill=c,anchor=anchor)
    text(42,48,'P23    被淘汰的部署有多好？只看部署前信息能省多少时延？',36,ink,True)
    text(44,102,'每个系统独立运行四小时并自然结清。各列为左侧参照的时延减去该方案的时延，正值表示改善，单位为毫秒。',22,dim)
    pen.rectangle((34,144,755,247),fill='#E8F1F6')
    pen.rectangle((763,144,1536,247),fill='#E5F3F1')
    text(52,170,'落选复核    相对 P22 原赢家',24,ink,True)
    text(786,170,'低试算方案    相对 P21 直接负荷规则',24,ink,True)
    cols=[(160,'系统'),(340,'原赢家时延'),(532,'从未入围'),(730,'入围后落选'),
          (935,'负荷规则时延'),(1130,'分业务估价'),(1326,'跨业务估价'),(1512,'再试算 24 次')]
    for x,k in cols:text(x,221,k,21,dim,True,'rm')
    def line(j,tag,arms,summary=False):
        y=277+44*j
        if summary or j%2==1:pen.rectangle((34,y-21,1536,y+21),fill='#E6EEF6' if summary else '#F5F8FA')
        def m(k):return arms[k]['ms']
        a,b=m('linked192'),m('direct_load')
        vals=[a,a-m('early23'),a-m('late23'),b,b-m('dual23'),b-m('proxy23'),b-m('light23')]
        text(cols[0][0],y,tag,21,ink,summary,'rm')
        for i,v in enumerate(vals):
            ref=i in [0,3]
            s=f'{v:.2f}' if ref else f'{v:+.2f}'
            text(cols[i+1][0],y,s,23,ink if ref else (good if v>=0 else bad),summary,'rm')
    for j,r in enumerate(rows):line(j,str(r['seed']),r['arms'])
    for j,(key,t) in enumerate([('first','前八'),('second','后八'),('total','全部')]):
        line(j+16,t,groups[key]['arms'],True)
    text(44,1130,'汇总按实际请求数加权。分业务与跨业务估价使用同一批解析生成的候选，均无事件试算，候选生成已用联合信息。',21,dim)
    text(44,1169,'每系统只复核两张预先锁定的落选矩阵。数据来自开发系统，本图不包含任何学习或训练结果。',21,dim)
    canvas.save(d/'selection.png')


if __name__=='__main__':
    folder=ROOT/sys.argv[1]
    report=json.loads((folder/'ledger.json').read_text())
    describe(folder,report)
    chart(folder,report)
