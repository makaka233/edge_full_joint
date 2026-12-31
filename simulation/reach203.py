"""Check capacity barriers between the matched start and each final deployment.

Uses the stored endpoints only. No cost estimate, control signal, training or
additional simulations. Paths are retrospective existence certificates.
"""
import json
import sys
import numpy as np
from training.physical203 import ROOT,make,save
from simulation.control203 import verify


def sequence(w,initial,target):
    resources=np.stack([w['r'],w['s']])
    limits=np.stack([w['ram'],w['ssd']])
    x=initial.copy()
    steps=[]
    verify(w,x)
    while (x!=target).any():
        room=limits-resources@x
        candidates=[]
        for i in np.flatnonzero((x!=target).any(1)):
            for trim in (False,True):
                y=x[i]*target[i] if trim else target[i]
                if not y.any() or (x[i]==y).all():continue
                change=resources[:,i,None]*(y-x[i])
                if (change<=room+1.e-10).all():
                    candidates.append((trim,np.sum(change/limits),int(i)))
        if not candidates:return dict(reached=False,steps=steps)
        trim,_,i=min(candidates)
        x[i]=x[i]*target[i] if trim else target[i]
        verify(w,x)
        steps.append([i,trim])
    return dict(reached=True,steps=steps)


def review(label):
    f=ROOT/label
    ledger=json.loads((f/'attribution.json').read_text())
    paths=dict(search='p16',row='p16row',linked=label,parallel=label,easy='p14',
               layers='p14',pooled='p15',separate='p15')
    records=[]
    for system in ledger['systems']:
        seed=system['seed']
        w=make(seed,1,'diverse')
        def get(arm):
            with np.load(ROOT/paths[arm]/f'{seed}_{arm}.npz') as z:return z['target'][0]
        initial=get(system['start'])
        for arm in ['row','search','parallel','linked']:
            result=sequence(w,initial,get(arm))
            records.append(dict(seed=seed,arm=arm,**result))
    save(f/'row_paths.json',dict(records=records))
    for arm in ['row','search','parallel','linked']:
        s=[a for a in records if a['arm']==arm and a['reached']]
        print(arm,len(s),[len(a['steps']) for a in s])
    return ledger


def sensitivity(label,ledger):
    """Post hoc materiality check, no changes to raw sign-based definitions."""
    d=ROOT/label
    result={}
    for arm in ['linked','parallel']:
        samples=[]
        for row in ledger['systems']:
            seed=row['seed']
            raw=json.loads((d/f'{seed}_{arm}.json').read_text())
            for ch in raw['open_probe_ms']['verification']['changes']:
                if 'costs' not in ch:continue
                samples.append((seed,ch))
        q=np.asarray([c['costs'] for _,c in samples])
        u,a,b,j=np.moveaxis(q,2,0)
        assert q.shape==(len(samples),2,4)
        margin=np.minimum.reduce([a-u,b-u,u-j])
        effects=a+b-u-j
        info={}
        for eps in [0.,1.e-6,1.]:
            strict=(margin>eps).all(1)
            net=(u-j>eps).all(1)
            better=(np.minimum.reduce([u,a,b])-j>eps).all(1)
            neutral=(np.abs(a-u)<=eps).all(1)|(np.abs(b-u)<=eps).all(1)
            info[str(eps)]=dict(n=len(samples),strict=int(strict.sum()),net=int(net.sum()),
                better=int(better.sum()),neutral=int(neutral.sum()),complement=int((effects>eps).all(1).sum()),
                negative=int((effects< -eps).all(1).sum()),
                cases=[dict(seed=s,**c) for (s,c),yes in zip(samples,strict) if yes])
        result[arm]=info
    save(d/'interaction_sensitivity.json',result)


def plot(label,ledger):
    from PIL import Image, ImageDraw, ImageFont
    canvas=Image.new('RGB',(1680,1116),'#fafaf7')
    draw=ImageDraw.Draw(canvas)
    def write(x,y,content,size=23,color='#172636',bold=False,anchor='lm'):
        ft=ImageFont.truetype('C:/Windows/Fonts/msyh'+('bd' if bold else '')+'.ttc',size)
        draw.text((x,y),content,font=ft,fill=color,anchor=anchor)
    write(56,64,'一次改变多行，能多节省多少时延？',41,bold=True)
    write(56,129,'每组对比均使用同一系统和同一外源。正值代表右侧方法更快，负值代表更慢。',25)
    heads=['P16 逐阶段 → P16 联合','P16 逐阶段 → P17 联合','P17 并行合并 → P17 联合']
    comparisons=[('row','search'),('row','linked'),('parallel','linked')]
    rows=ledger['systems']
    data=np.array([[a['arms'][k]['ms']-a['arms'][j]['ms'] for a in rows] for k,j in comparisons])
    scale=max(5,np.ceil(abs(data).max()/5)*5)
    write(55,204,'系统编号',23,bold=True)
    for i,s in enumerate(heads):
        write(437+490*i,204,s,25,bold=True,anchor='mm')
    for j in range(17):
        y=260+44*j
        if j==16:
            draw.rectangle((38,y-20,1640,y+25),fill='#e5ecec')
            name='请求加权'
        else:name=str(rows[j]['seed'])
        write(55,y,name,22,bold=j==16)
        for i,(a,b) in enumerate(comparisons):
            x=437+490*i
            val=data[i,j] if j<16 else ledger['summary']['total']['differences'][b+'_vs_'+a]['ms']
            color='#007469' if val>0 else '#ac4936'
            w=147*val/scale
            draw.rectangle((min(x,x+w),y-10,max(x,x+w),y+10),fill=color)
            write(x+w+(8 if val>=0 else -8),y,f'{val:+.2f}',20,color,True,'lm' if val>=0 else 'rm')
            draw.line((x,y-22,x,y+22),fill='#97a4a5',width=2)
        if j==7:draw.line((38,y+22,1640,y+22),fill='#c9cfcf',width=2)
    write(55,1055,'单位为毫秒。16 个开发系统，每系统一次四小时部署，全请求自然结清。每种方法使用 1,070 次规划评分。',22)
    canvas.save(ROOT/label/'paired_ms.png')


if __name__=='__main__':
    label=sys.argv[1]
    ledger=review(label)
    sensitivity(label,ledger)
    plot(label,ledger)
