"""Physical panel reconciliation. Does not call D or a learning routine."""
import sys,json,hashlib
import numpy as np
from simulation.envelope203 import SEEDS,ledger,marks,floor,static_prices
from simulation.fabric_audit203 import equal_tape
from training.physical203 import ROOT,make,save

PANEL=('whole_service','direct_load','family','linked','slate48','linked192','slate192')
NEW=PANEL[-3:]


def check(seed,label):
    w=make(seed,1,'association')
    ref,x0,lib=ledger(seed,w,'linked','p20/site','association')
    n=x0['n']
    records={}
    arms={}
    plans={}
    for k in PANEL:
        src='p20/site' if k in ('whole_service','family','linked') else 'p21' if k=='direct_load' else label
        info=json.loads((ROOT/src/f'{seed}_{k}.json').read_text())
        rec,v,dll=ledger(seed,w,k,src,'association')
        equal_tape(ref,rec)
        assert lib==dll and v['n']==n
        records[k]=rec
        a=info['open_probe_ms']
        plans[k]=a
        target=rec['target']
        sha=hashlib.sha256(target.tobytes()).hexdigest()
        v.update(matrix=sha,wire_pct=100*v['wire']/v['ms'],
            by_service=rec['stats'][:,2].tolist(),
            changed=int(np.count_nonzero(target!=ref['target'])),
            assigned_tv=.5*float(np.abs(rec['visits'].astype(float)-ref['visits']).sum()/ref['visits'].sum()),
            peak_cpu_ratio=float((rec['offered']/(300*w['cpu'][:48].sum(0))).max()),
            peak_wire_ratio=float((rec['traffic']/(300*w['bw'][:48].sum(0))).max()),
            ssd_pct=100.*float(w['s']@target.sum(1))/w['ssd'].sum())
        if k=='linked' or k in NEW:
            rounds=192 if '192' in k else 48
            assert len(a['steps'])==rounds and all(row[0]==16 for row in a['steps'])
            assert len(a['candidates'])==rounds//8+1
            assert a['probes']==48+rounds*21+len(a['candidates'])*2
            assert a['selected']==int(np.argmin(a['candidates']))
            if k in NEW:
                assert sha==a['hashes'][a['selected']]
                assert a['prefix_sha']==a['hashes'][a['prefix_pick']]
            v.update(probe_score=float(min(a['candidates'])),round=8*a['selected'],
                     probes=a['probes'],prefix_score=float(min(a['candidates'][:7])))
        arms[k]=v
    for low,high in [('linked','linked192'),('slate48','slate192')]:
        a,b=plans[low],plans[high]
        assert a['initial_sha']==b['initial_sha']==plans['linked']['initial_sha']
        np.testing.assert_allclose(a['steps'],b['steps'][:48],atol=1.e-9,rtol=1.e-10)
        np.testing.assert_allclose(a['candidates'],b['candidates'][:7],atol=1.e-9,rtol=1.e-10)
        assert arms[low]['matrix']==b['prefix_sha'] and a['selected']==b['prefix_pick']
        if a['selected']==b['selected']:
            np.testing.assert_array_equal(records[low]['stats'],records[high]['stats'])
        if low=='slate48':assert a['hashes']==b['hashes'][:7]
    weights=marks(seed,w,ref['stats'],ref['seen'])
    for k in ('linked',*NEW):
        x=records[k]['target']
        price=static_prices(w,x,resident=True)
        val,_=floor(w,weights,[x],price,ref['stats'][:,3].sum(),resident=True)
        arms[k]['layout_floor']=float(val[0]*1.e3/n)
        assert arms[k]['layout_floor']<=arms[k]['ms']+1.e-6
    return dict(seed=seed,n=n,counts=ref['stats'][:,0].tolist(),dll=lib,arms=arms)


def group(rows):
    n=np.array([r['n'] for r in rows])
    def avg(x):return float(np.average(x,weights=n))
    def vec(k,f='ms'):return np.array([r['arms'][k][f] for r in rows])
    boot=np.random.default_rng(32203).integers(len(n),size=(20000,len(n)))
    def bs(x):return (x*n)[boot].sum(1)/n[boot].sum(1)
    def ci(x):return np.percentile(x,[2.5,97.5]).tolist()
    arms={}
    for k in PANEL:
        a={f:avg(vec(k,f)) for f in ('ms upload cpu wire solo_cpu solo_wire middle wait_cpu wait_net '
             'assigned_tv cpu_pct ram_pct ssd_pct copies changed').split()}
        a['wire_pct']=100*a['wire']/a['ms']
        for f in ('ge1','ge10','plan','wall','stable'):a[f]=float(vec(k,f).sum())
        for f in ('drain','boundary','error','gap','peak','peak_cpu_ratio','peak_wire_ratio'):
            a[f]=float(vec(k,f).max())
        a['missed']=[r['seed'] for r in rows if not(200<=r['arms'][k]['ms']<=400 and
                    15<=r['arms'][k]['wire_pct']<=40)]
        if k=='linked' or k in NEW:
            a['after48']=int((vec(k,'round')>48).sum())
            a['layout_floor']=avg(vec(k,'layout_floor'))
            a['probe_delta']=avg(vec(k,'prefix_score')-vec(k,'probe_score'))
        arms[k]=a
    diff={}
    for old,new in [(l,h) for l in PANEL[:3] for h in PANEL[3:]]+[
            ('linked','slate48'),('linked','linked192'),('slate48','slate192'),
            ('linked192','slate192'),('linked','slate192')]:
        a,b=vec(old),vec(new)
        x=a-b
        shift=np.concatenate([np.subtract(r['arms'][old]['by_service'],
            r['arms'][new]['by_service']) for r in rows])
        counts=np.concatenate([r['counts'] for r in rows])
        assert abs(shift.sum()*1.e3/n.sum()-avg(x))<1.e-6
        pct=100*avg(x)/avg(a)
        diff[old+'__'+new]=dict(ms=avg(x),pct=pct,ci=ci(bs(x)),pct_ci=ci(bs(x)/bs(a)*100),
              wins=int((x>1.e-7).sum()),losses=int((x< -1.e-7).sum()),
              large=int(((x>=30)&(x>=.15*a)).sum()),scale=avg(x)>=30 and pct>=15,
              improved_group_pct=100.*float(counts[shift>1.e-8].sum()/n.sum()))
    interaction=(vec('linked192')-vec('slate192'))-(vec('linked')-vec('slate48'))
    g=dict(systems=len(rows),n=int(n.sum()),arms=arms,deltas=diff,
           interaction=avg(interaction),interaction_ci=ci(bs(interaction)),
           oracle=avg(np.minimum.reduce([vec(k) for k in PANEL])),
           stable=all(a['stable']==len(rows) for a in arms.values()))
    for k in ['family','direct_load']:
        g['target_'+k]=min(.85*arms[k]['ms'],arms[k]['ms']-30.)
    for name in ('old','new','share15'):
        g[name+'_lower']=avg([r['bounds'][name][0] for r in rows])
    return g


def finish(rows,label):
    assert tuple(r['seed'] for r in rows)==SEEDS
    bounds=json.loads((ROOT/label/'certificates.json').read_text())
    for r,z in zip(rows,bounds):
        assert z['seed']==r['seed'] and z['n']==r['n']
        r['bounds']=z
        for v in r['arms'].values():
            assert v['ms']+1.e-6>=z['new'][0]
            if v['wire_pct']>=15:assert v['ms']+1.e-6>=z['share15'][0]
    groups={k:group(g) for k,g in [('first',rows[:8]),('second',rows[8:]),('total',rows)]}
    save(ROOT/label/'ledger.json',dict(systems=rows,groups=groups))
    for k,g in groups.items():
        print(k,g['n'],g['stable'],[round(g['arms'][a]['ms'],3) for a in PANEL],flush=True)


if __name__=='__main__':
    label=sys.argv[1]
    finish([check(s,label) for s in SEEDS],label)
