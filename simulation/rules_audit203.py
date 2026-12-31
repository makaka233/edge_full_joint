"""Whole-system policy comparisons only. No training, no retrospective selection."""
import json
import numpy as np
from training.physical203 import ROOT,make,save,observation
from simulation.envelope203 import ledger,SEEDS
from simulation.joint203 import distribute

SOURCES=dict(easy='p14',row='p16row',search='p16',parallel='p17',linked='p17',
             scalar='p18',family='p18')
COMPONENTS='ms cpu wire middle solo_cpu solo_wire wait_cpu wait_net ingress upload copies cpu_pct ram_pct'.split()

def system(seed):
    w=make(seed,1,'diverse')
    ref,_,lib=ledger(seed,w,'easy','p14')
    arms={}
    for arm,label in SOURCES.items():
        rec,x,dll=ledger(seed,w,arm,label)
        assert lib==dll
        np.testing.assert_array_equal(ref['meta'][6:8],rec['meta'][6:8])
        np.testing.assert_array_equal(ref['seen'],rec['seen'])
        np.testing.assert_array_equal(ref['stats'][:,[0,3,22,23]],rec['stats'][:,[0,3,22,23]])
        np.testing.assert_allclose(ref['stats'][:,10],rec['stats'][:,10],rtol=1.e-12)
        assert rec['meta'][1]==0
        x['service_time_s']=rec['stats'][:,2].tolist()
        x['selected']=int(x['selected'])
        if label=='p18':
            src=json.loads((ROOT/label/f'{seed}_{arm}.json').read_text())['open_probe_ms']
            assert len(x['sha'])==40
            if arm=='scalar':
                assert src['probes']==0
                obs=observation(w)
                expected=dict(obs,cpu=.8*w['nominal_cpu'],bw=.8*w['nominal_bw'])
                fixed=distribute(expected,False,True)
                np.testing.assert_array_equal(rec['target'],fixed)
                if arms['easy']['selected']==0:np.testing.assert_array_equal(fixed,ref['target'])
            else:
                assert len(src['scores'])==528 and src['probes']==1070
                assert len(src['choices'])==len(src['confirmation'])==7
                assert src['choices'][int(np.argmin(src['confirmation']))]==x['selected']
                if x['selected']==0:np.testing.assert_array_equal(fixed,rec['target'])
                x['fixed_delta']=int((rec['target']!=fixed).sum())
                x['weights']=src['scores'][x['selected']]['weights']
        arms[arm]=x
    return dict(seed=seed,requests=int(ref['seen'].sum()),arms=arms,
                counts=ref['stats'][:,0].astype(int).tolist(),dll=lib)

def group(rows):
    n=np.array([r['requests'] for r in rows])
    ix=np.random.default_rng(3203).integers(len(rows),size=(20000,len(rows)))
    counts=np.concatenate([r['counts'] for r in rows])
    assert n.sum()==counts.sum()
    g=dict(requests=int(n.sum()),arms={},diff={})
    times={}
    for arm in SOURCES:
        z=[r['arms'][arm] for r in rows]
        times[arm]=np.concatenate([a['service_time_s'] for a in z])*1000
        a={k:float(np.average([v[k] for v in z],weights=n)) for k in COMPONENTS}
        assert abs(a['ms']-times[arm].sum()/n.sum())<1.e-6
        a['share']=100*a['wire']/a['ms']
        a['missed']=[r['seed'] for r,v in zip(rows,z) if not (200<=v['ms']<=400 and 15<=100*v['wire']/v['ms']<=40)]
        for k in 'plan wall stable ge1 ge10'.split():a[k]=float(sum(v[k] for v in z))
        for k in 'error gap drain peak boundary'.split():a[k]=float(max(v[k] for v in z))
        g['arms'][arm]=a
    for challenger in ('scalar','family','easy'):
        for target in ('family','row','search','parallel','linked'):
            if target==challenger:continue
            b=np.array([r['arms'][challenger]['ms'] for r in rows])
            a=np.array([r['arms'][target]['ms'] for r in rows])
            delta=(b-a)
            ms=float(np.average(delta,weights=n))
            pct=float(100*(delta@n)/(b@n))
            diff=(delta*n)[ix].sum(1)
            dm=times[challenger]-times[target]
            meaningful=(dm>=.15*times[challenger])&(dm>=30*counts)
            g['diff'][target+'_vs_'+challenger]=dict(ms=ms,pct=pct,wins=int((delta>1.e-6).sum()),
                both=int(((delta>=30)&(delta>=.15*b)).sum()),
                ms_ci=np.percentile(diff/n[ix].sum(1),[2.5,97.5]).tolist(),
                pct_ci=np.percentile(100*diff/(b*n)[ix].sum(1),[2.5,97.5]).tolist(),
                service_improved_request_share=float(counts[dm>0].sum()/n.sum()),
                service_large_request_share=float(counts[meaningful].sum()/n.sum()),
                saved_ms=float(dm[dm>0].sum()/n.sum()),lost_ms=float(-dm[dm<0].sum()/n.sum()),
                remaining_ms=max(0.,float((a@n)/n.sum()-min(.85*(b@n)/n.sum(),(b@n)/n.sum()-30))))
    return g

def main():
    rows=[system(seed) for seed in SEEDS]
    groups={k:group(part) for k,part in [('first',rows[:8]),('second',rows[8:]),('total',rows)]}
    save(ROOT/'p18'/'rules.json',dict(systems=rows,summary=groups))
    for k,g in groups.items():
        print(k,g['requests'],{a:round(t['ms'],3) for a,t in g['arms'].items()})
    chart(rows,groups['total'])

def chart(rows,g):
    from PIL import Image,ImageDraw,ImageFont
    img=Image.new('RGB',(1640,1100),'#f8f9fa')
    pen=ImageDraw.Draw(img)
    def label(x,y,s,size=23,color='#183340',bold=False,anchor='lm'):
        font=ImageFont.truetype('C:/Windows/Fonts/msyh'+('bd' if bold else '')+'.ttc',size)
        pen.text((x,y),s,font=font,anchor=anchor,fill=color)
    label(56,60,'简单部署规则在完整系统上能达到什么水平？',40,bold=True)
    label(56,121,'全请求平均时延（毫秒）　｜　每个系统连续四小时，全部请求结清　｜　同一外源、调度与连续资源分配',24)
    label(56,190,'系统',24,bold=True)
    arms=['scalar','easy','family','row','search','linked']
    heads=['固定规则','P14 六选一','规则族选优','逐阶段搜索','P16 联合','P17 联合']
    for i,head in enumerate(heads):
        label(292+222*i,190,head,24,bold=True,anchor='mm')
    for j,r in enumerate(rows+[g]):
        y=242+44*j
        if j==16:pen.rectangle((42,y-20,1590,y+24),fill='#d9eae9')
        label(56,y,str(r.get('seed','请求加权')),23,bold=j==16)
        for i,arm in enumerate(arms):
            a=r['arms'][arm]
            label(292+222*i,y,f"{a['ms']:.2f}",23,color='#185a61' if i<3 else '#394978',bold=j==16,anchor='mm')
        if j==7:pen.line((45,y+22,1590,y+22),fill='#b5cad0',width=2)
    label(56,1015,'固定规则不做物理试算。规则族、逐阶段搜索与两项联合搜索各有 1,070 次选取用的物理评分。',22)
    label(56,1055,'这些数据只反映可执行部署的成本。没有训练，不能推断强化学习进入平台的时间。',22)
    img.save(ROOT/'p18'/'rules.png')

if __name__=='__main__':
    main()
