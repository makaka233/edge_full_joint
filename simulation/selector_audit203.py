"""Independent, read-only comparison of physical actions. No weights are fit."""
import hashlib
import sys
import json
import numpy as np
from training.physical203 import ROOT,make,save
from simulation.selector203 import DIRECT,ARMS
from simulation.simple203 import simple
from simulation.envelope203 import SEEDS,ledger
from simulation.fabric_audit203 import equal_tape

FIXED=('scalar',*DIRECT)
OLD=('whole_service','scalar','family','linked')
ORDER=(*FIXED,'trial6','own_cost','joint_cost','confirm7','family','linked','whole_service')
COSTS='ms upload cpu wire middle wait_cpu wait_net solo_cpu solo_wire plan'.split()


def check(seed,label):
    w=make(seed,1,'association')
    ref,_,lib=ledger(seed,w,'scalar','p20/site',profile='association')
    pool,weights=simple(w,seed,True,None,proposal_only=True)
    phash=hashlib.sha256(np.stack(pool).tobytes()).hexdigest()
    assert len(pool)==len({a.tobytes() for a in pool})==528
    arms={}
    plans={}
    digest={}
    for arm in OLD+ARMS:
        folder='p20/site' if arm in OLD else label
        raw=json.loads((ROOT/folder/f'{seed}_{arm}.json').read_text())
        data=raw['open_probe_ms']
        record,v,dll=ledger(seed,w,arm,folder,profile='association')
        assert lib==dll
        equal_tape(ref,record)
        assert v['n']==int(ref['seen'].sum())
        x=record['target']
        if arm=='whole_service':calls=12
        else:calls=data['probes']
        assert calls==dict(whole_service=12,family=1070,linked=1070,confirm7=14).get(arm,0)
        v.update(wire_pct=v['wire']*100/v['ms'],calls=calls,by_service=record['stats'][:,2].tolist())
        sha=hashlib.sha256(x.tobytes()).hexdigest()
        if sha in digest:
            np.testing.assert_allclose(digest[sha],record['stats'],rtol=1.e-10,atol=1.e-8)
        digest[sha]=record['stats']
        v['matrix']=sha
        if arm in FIXED:
            idx=0 if arm=='scalar' else weights.index(DIRECT[arm])
            assert idx<24 and not data.get('fallback',False)
            v['index']=idx
            np.testing.assert_array_equal(pool[idx],x)
        elif arm=='family':
            assert [row['weights'] for row in data['scores']]==[list(c) if c else None for c in weights]
            score=[row['ms'] for row in data['scores']]
            top=sorted(range(24),key=score.__getitem__)[:2]+sorted(range(24,528),key=score.__getitem__)[:5]
            assert top==data['choices'] and data['selected']==top[int(np.argmin(data['confirmation']))]
            np.testing.assert_array_equal(pool[v['selected']],x)
        elif arm in ('own_cost','joint_cost','confirm7'):
            assert data['proposal_sha']==phash
            assert data['choices']==np.argsort(data['score'],kind='stable')[:7].tolist()
            win=int(np.argmin(data['confirmation'])) if arm=='confirm7' else 0
            assert v['selected']==data['choices'][win]
            np.testing.assert_array_equal(pool[v['selected']],x)
        arms[arm]=v
        plans[arm]=data
    assert plans['joint_cost']['score']==plans['confirm7']['score']
    assert plans['joint_cost']['choices']==plans['confirm7']['choices']
    # Short probes coincide on finalists common to both selectors.
    common=set(plans['confirm7']['choices'])&set(plans['family']['choices'])
    for k in common:
        a,b=[plans[m]['confirmation'][plans[m]['choices'].index(k)] for m in ('family','confirm7')]
        np.testing.assert_allclose(a,b,rtol=1.e-10)
    six={k:score[arms[k]['index']] for k in FIXED}
    pick=min(six,key=six.get)
    derived=dict(arms[pick],calls=6,source=pick)
    # Actual dual-scenario probes already paid as part of P20, no standalone timing.
    derived['plan']=None
    arms['trial6']=derived
    return dict(seed=seed,n=arms['scalar']['n'],counts=ref['stats'][:,0].astype(int).tolist(),
        arms=arms,six_scores=six,proposal_sha=phash,shared_confirmed=len(common),dll=lib)


def summarize(rows):
    n=np.array([r['n'] for r in rows])
    boot=np.random.default_rng(3203).integers(len(rows),size=(20000,len(rows)))
    def avg(x):return float(np.average(x,weights=n))
    def ci(x):return np.percentile(x,[2.5,97.5]).tolist()
    def means(x):return (x*n)[boot].sum(1)/n[boot].sum(1)
    v={k:np.array([r['arms'][k]['ms'] for r in rows]) for k in ORDER}
    best=min(FIXED,key=lambda k:avg(v[k]))
    v['oracle']=np.min([v[k] for k in FIXED],axis=0)
    v['best_fixed']=v[best]
    g=dict(n=int(n.sum()),systems=len(rows),best=best,oracle=avg(v['oracle']),arms={},deltas={})
    for k in ORDER:
        a=[r['arms'][k] for r in rows]
        q={t:avg([s[t] for s in a]) for t in COSTS if t!='plan'}
        q['calls']=a[0]['calls']
        q['share']=100*q['wire']/q['ms']
        q['plan']=sum(s['plan'] for s in a) if k!='trial6' else None
        q['wall']=sum(s['wall'] for s in a) if k!='trial6' else None
        q['missed']=[r['seed'] for r,s in zip(rows,a) if not (200<=s['ms']<=400 and 15<=s['wire_pct']<=40)]
        for t in 'boundary drain peak gap error'.split():q[t]=float(max(s[t] for s in a))
        for t in 'stable ge1 ge10'.split():q[t]=int(sum(s[t] for s in a))
        g['arms'][k]=q
    for l,h in [('best_fixed','trial6'),('best_fixed','family'),('best_fixed','joint_cost'),
                ('best_fixed','own_cost'),('best_fixed','confirm7'),('own_cost','joint_cost'),
                ('joint_cost','confirm7'),('joint_cost','family'),('confirm7','family'),
                ('trial6','family'),('trial6','oracle'),('oracle','family'),
                *[(k,'linked') for k in (*ORDER,'best_fixed','oracle') if k!='linked']]:
        a,b=v[l],v[h]
        p,q=means(a),means(b)
        if l=='best_fixed':p=np.minimum.reduce([means(v[k]) for k in FIXED])
        diff=a-b
        z=dict(ms=avg(diff),pct=100*avg(diff)/avg(a),ci=ci(p-q),pct_ci=ci(100*(p-q)/p),
               wins=int((diff>1.e-7).sum()),loss=int((diff< -1.e-7).sum()),
               large=int(((diff>=30)&(diff>=.15*a)).sum()))
        if l in ORDER and h in ORDER:
            z['same']=sum(r['arms'][l]['matrix']==r['arms'][h]['matrix'] for r in rows)
            x,y=[np.concatenate([r['arms'][k]['by_service'] for r in rows]) for k in (l,h)]
            counts=np.concatenate([r['counts'] for r in rows])
            np.testing.assert_allclose((x-y).sum()*1000/n.sum(),z['ms'],atol=1.e-7)
            z['service_improved_pct']=float(100*counts[x-y>1.e-8].sum()/n.sum())
        g['deltas'][l+'__'+h]=z
    for k in ['best_fixed','family']:
        d=g['deltas'][k+'__linked']
        g[k+'_scale']=bool(d['ms']>=30 and d['pct']>=15)
    g['stable']=all(t['stable']==len(rows) for t in g['arms'].values())
    return g


def finish(label,rows):
    assert tuple(r['seed'] for r in rows)==SEEDS
    groups={name:summarize(part) for name,part in [('first',rows[:8]),('second',rows[8:]),('total',rows)]}
    save(ROOT/label/'ledger.json',dict(systems=rows,groups=groups))
    for k,g in groups.items():
        print(k,g['best'],g['n'],g['best_fixed_scale'],g['family_scale'],g['stable'])


if __name__=='__main__':
    label=sys.argv[1]
    finish(label,[check(seed,label) for seed in SEEDS])
