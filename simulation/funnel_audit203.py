"""Reconcile P23 with P22. No rollout, fitting or policy selection here."""
from pathlib import Path
import sys, json, hashlib
import numpy as np
from training.physical203 import make,ROOT,save
from simulation.envelope203 import ledger,SEEDS
from simulation.control203 import verify
from simulation.funnel203 import stage_selection
from simulation.fabric_audit203 import equal_tape
from simulation.forecast203 import models,LIB,ARMS,pool

CARRY={'whole_service':'p20/site','direct_load':'p21','family':'p20/site',
       'linked':'p20/site','linked192':'p22'}
DISCARD=('early23','late23')
NEW=(*DISCARD,*ARMS)
KEYS=(*CARRY,*NEW)


def digest(a):
    return hashlib.sha256(a.tobytes()).hexdigest()


def arrays(path):
    with np.load(path) as f:return {k:f[k] for k in f.files}


def reconcile(folder,w,seed,targets):
    file=folder/f'trace_{seed}'
    meta=json.loads(file.with_suffix('.json').read_text())
    data=arrays(file.with_suffix('.generated.npz'))
    data.update(arrays(file.with_suffix('.npz')))
    ids,top,win,layout=(data[k] for k in ('ids','top','winner','layout'))
    assert ids.shape==(192,17) and len(layout)==meta['unique']==len(set(digest(x) for x in layout))
    for x in layout:verify(w,x)
    idx=np.arange(192)
    np.testing.assert_array_equal(np.argsort(data['pilot'][:,1:],kind='stable')[:,:3]+1,top[:,1:])
    cost=np.take_along_axis(data['pilot'],top,1)+data['validation']
    np.testing.assert_array_equal(top[idx,cost.argmin(1)],win)
    path=ids[idx,win]
    np.testing.assert_array_equal(path[:-1],ids[1:,0])
    np.testing.assert_array_equal(data['checkpoint'],np.r_[ids[0,0],path[7::8]])
    ref=json.loads((ROOT/'p22'/f'{seed}_linked192.json').read_text())['open_probe_ms']
    assert [digest(layout[k]) for k in data['checkpoint']]==ref['hashes']
    final=int(data['checkpoint'][ref['selected']])
    assert final==meta['original']
    ix=data['contenders']
    np.testing.assert_array_equal(ix,stage_selection(data,final))
    level=data['level']
    assert np.bincount(level).tolist()==meta['status']
    assert (data['rescore']>0.).all() and np.isfinite(data['rescore']).all()
    for j,arm in enumerate(('linked192',*DISCARD)):
        k=int(data['locked'][j])
        np.testing.assert_array_equal(layout[k],targets[arm])
        if j:
            mask=(level[ix]==0) if j==1 else ((level[ix]>0)&(ix!=final))
            best=ix[mask][data['confirm'][mask].mean(1).argmin()]
            assert k==best==meta['selection'][arm]
    # Additional analysis uses two analytical observers after every outcome is locked.
    ms=models(w)
    predicted=np.array([[m.compute(x,k)[0] for k in (False,True)] for x in layout for m in ms])
    predicted=predicted.reshape(len(layout),len(ms),2).mean(1)
    np.savez_compressed(file.with_suffix('.estimate.npz'),predicted=predicted)
    held=data['rescore'].mean(1)[ids]
    minimum=held.min(1)
    screened=np.take_along_axis(held,top,axis=1).min(1)
    realized=held[idx,win]
    rejected=screened-minimum
    final_loss=realized-screened
    np.testing.assert_allclose(rejected+final_loss,realized-minimum)
    # Costs are on the same independent probes. Minima are noisy, not unbiased regret.
    stats=dict(first_miss=int((rejected>2).sum()),late_miss=int((final_loss>2).sum()),
        missed=int(((realized-minimum)>2).sum()),early=float(rejected.mean()),late=float(final_loss.mean()),
        total=float((realized-minimum).mean()),base=float((held[:,0]-minimum).mean()))
    for i,key in enumerate(('own','joint')):
        score=predicted[:,i][ids]
        best=score.argmin(1)
        v=held[idx,best]-minimum
        delta=held[:,1:]-held[:,0,None]
        signal=score[:,1:]-score[:,0,None]
        stable=(np.abs(delta)>=2.)
        stats[key+'_regret']=float(v.mean())
        stats[key+'_top4']=float((np.take_along_axis(held,np.argsort(score,axis=1,kind='stable')[:,:4],1).min(1)-minimum).mean())
        stats[key+'_sign']=float((np.sign(delta[stable])==np.sign(signal[stable])).mean())
        # Compare with both fresh short tapes where the sign replicates.
        tapes=data['rescore'][ids]
        d=tapes[:,1:]-tapes[:,0:1]
        same=(np.min(d,axis=2)>2)|(np.max(d,axis=2)<-2)
        stats['resolved']=int(same.sum())
        stats['positive']=int(((delta<0)&same).sum())
        for direction,part in [('benefit',delta<0),('harm',delta>0)]:
            use=same&part
            stats[key+'_'+direction]=int(((np.sign(signal)==np.sign(delta))&use).sum())
    f0=int(np.flatnonzero(ix==final)[0])
    other=[int(np.flatnonzero(ix==k)[0]) for k in data['locked'][1:]]
    return dict(meta=meta,levels=level[data['locked']].tolist(),stats=stats,
        confirmation_gain=(data['confirm'][f0].mean()-data['confirm'][other].mean(1)).tolist(),
        audit_gain=(data['holdout'][0].mean()-data['holdout'][1:].mean(1)).tolist())


def audit(seed,label):
    w=make(seed,1,'association')
    folder=ROOT/label
    ref,v,lib=ledger(seed,w,'linked192','p22','association')
    n=v['n']
    arms={}
    targets={}
    details={}
    for k in KEYS:
        src=CARRY.get(k,label)
        rec,a,dll=ledger(seed,w,k,src,'association')
        assert lib==dll and n==a['n']
        equal_tape(ref,rec)
        target=rec['target']
        targets[k]=target
        a.update(wire_pct=100*a['wire']/a['ms'],by_service=rec['stats'][:,2].tolist(),
            matrix=digest(target),changed=int(np.count_nonzero(target!=ref['target'])),
            visits_tv=.5*float(np.abs(rec['visits'].astype(float)-ref['visits']).sum()/ref['visits'].sum()),
            ssd_pct=100.*float(w['s']@target.sum(1))/w['ssd'].sum())
        arms[k]=a
        if k in ARMS:details[k]=json.loads((folder/f'{seed}_{k}.json').read_text())['open_probe_ms']
    # Rebuild independently once to check all three rankings and layouts.
    xs,scores,n0=pool(w,seed)
    for j,k in enumerate(ARMS):
        d=details[k]
        assert digest(xs)==d['pool_sha'] and len(xs)==d['pool_count'] and n0==d['initial']
        assert d['scoring_library']==hashlib.sha256(LIB.read_bytes()).hexdigest()
        np.testing.assert_allclose(scores,d['scores'],atol=1.e-8,rtol=1.e-10)
        top=np.argsort(scores[:,int(j>0)],kind='stable')[:12]
        np.testing.assert_array_equal(top,d['top'])
        assert d['probes']==(24 if j==2 else 0)
        pos=np.argmin(np.mean(d['confirmation'],1)) if j==2 else 0
        assert int(top[pos])==d['selected']
        np.testing.assert_array_equal(xs[top[pos]],targets[k])
    trace=reconcile(folder,w,seed,targets)
    return dict(seed=seed,n=n,arms=arms,trace=trace,counts=ref['stats'][:,0].tolist(),
                analytic_count=len(xs),dll=lib)


def summarize(rows):
    n=np.array([r['n'] for r in rows])
    def v(k,t):return np.array([r['arms'][k][t] for r in rows])
    def m(a):return float(np.average(a,weights=n))
    boot=np.random.default_rng(2303203).integers(len(n),size=(20000,len(n)))
    def ci(a):
        b=(np.asarray(a)*n)[boot].sum(1)/n[boot].sum(1)
        return np.percentile(b,[2.5,97.5]).tolist()
    arms={}
    for k in KEYS:
        a={t:m(v(k,t)) for t in ('ms upload cpu wire middle solo_cpu solo_wire wait_cpu wait_net '
            'ram_pct cpu_pct ssd_pct copies changed visits_tv').split()}
        a['wire_pct']=100*a['wire']/a['ms']
        a['missed']=[r['seed'] for r in rows if not (200<=r['arms'][k]['ms']<=400 and
                                       15<=r['arms'][k]['wire_pct']<=40)]
        for t in ('peak','drain','gap','error','boundary'):a[t]=float(v(k,t).max())
        for t in ('ge1','ge10','stable','wall','plan'):a[t]=float(v(k,t).sum())
        arms[k]=a
    deltas={}
    for a,b in [(k,h) for k in CARRY for h in NEW]+[('dual23','proxy23'),('proxy23','light23'),
                                                 ('early23','late23'),('dual23','light23')]:
        z=v(a,'ms')-v(b,'ms')
        f=100*m(z)/arms[a]['ms']
        cost=np.concatenate([np.subtract(r['arms'][a]['by_service'],r['arms'][b]['by_service']) for r in rows])
        q=np.concatenate([r['counts'] for r in rows])
        assert abs(1000*cost.sum()/n.sum()-m(z))<1.e-6
        deltas[a+'__'+b]=dict(ms=m(z),pct=f,ci=ci(z),wins=int((z>1.e-7).sum()),loss=int((z< -1.e-7).sum()),
            improved_traffic_pct=100*float(q[cost>1.e-8].sum()/q.sum()),
            passed=bool(m(z)>=30 and f>=15))
    f=v('direct_load','ms')-v('linked192','ms')
    recovery={k:m(v('direct_load','ms')-v(k,'ms'))/m(f) for k in ARMS}
    t=[r['trace'] for r in rows]
    stats={k:float(np.mean([d['stats'][k] for d in t])) for k in t[0]['stats']}
    gains={}
    for i,k in enumerate(DISCARD):
        q={f:np.array([a[f][i] for a in t]) for f in ('confirmation_gain','audit_gain')}
        q['full']=v('linked192','ms')-v(k,'ms')
        gains[k]={b:dict(ms=m(a),wins=int((a>1.e-7).sum())) for b,a in q.items()}
        gains[k]['repeat']=int(np.all(np.array(list(q.values()))>1.e-7,axis=0).sum())
    oracle=np.minimum.reduce([v(k,'ms') for k in ('linked192',*DISCARD)])
    return dict(arms=arms,deltas=deltas,recovery=recovery,n=int(n.sum()),systems=len(n),
                stable=all(a['stable']==len(n) for a in arms.values()),stats=stats,gains=gains,
                winner_or_rejected=m(oracle),oracle_gain=m(v('linked192','ms')-oracle),
                trace_counts=np.sum([a['meta']['status'] for a in t],axis=0).tolist(),
                planning_seconds=float(sum(a['meta']['wall_s'] for a in t)))


def finish(rows,label):
    assert tuple(r['seed'] for r in rows)==SEEDS
    groups={k:summarize(rs) for k,rs in [('first',rows[:8]),('second',rows[8:]),('total',rows)]}
    save(ROOT/label/'ledger.json',dict(systems=rows,groups=groups))
    for k,g in groups.items():
        print(k,g['n'],g['stable'],[round(g['arms'][a]['ms'],3) for a in NEW],flush=True)


if __name__=='__main__':
    name=sys.argv[1]
    finish([audit(seed,name) for seed in SEEDS],name)
