"""Cross-batch audit: paired external histories and signed full-trajectory differences.

The hindsight envelope over actually executed policies only diagnoses search coverage.
It is never used as an input, a legal controller, or a bound on untried policies.
"""
import json
from pathlib import Path
import sys
import numpy as np

ROOT=Path('runs/results/REBUILD221')


def records(tags):
    ref=None
    by={}
    for tag in tags:
        protocol=json.loads((ROOT/f'{tag}_protocol.json').read_text())
        for method in protocol['methods'].split(','):
            assert method not in by
            paths=[ROOT/f"{tag}_{seed}_{method.replace(':','-')}.json"
                   for seed in range(protocol['seed'],protocol['seed']+protocol['count'])]
            rows=[json.loads(f.read_text()) for f in paths]
            if ref is None:ref=rows
            if len(rows)!=len(ref):raise ValueError('different sample size')
            for r,t in zip(rows,ref):
                assert r['q']==r['done'] and r['q']>0
                assert all(r[k]==t[k] for k in ['seed','q','hash_lo','hash_hi','n','s','variant','physical'])
                assert all(np.isclose(r[k],t[k],rtol=1e-9,atol=0) for k in ('upload','demand','input','logical'))
                if 'excess' in r and 'excess' in t:
                    np.testing.assert_allclose(r['excess'],t['excess'],rtol=1.e-10,atol=1.e-9)
                assert abs(r['area']-r['delay'])<1.e-8*r['delay']
            by[method]=(rows,paths)
    return by,ref


def audit(tags):
    data,ref=records(tags)
    q=np.array([r['q'] for r in ref])
    totals={m:np.array([r['delay'] for r in rows]) for m,(rows,_) in data.items()}
    group_names={'O':[],'P':[],'B':[],'H':[],'extra':[]}
    for m in totals:
        name=m.split(':')[0]
        group_names['O' if name.startswith('O') else name if name in ('P','H') else
                    'extra' if name=='search' else 'B'].append(m)
    ms={m:t.sum()*1000/q.sum() for m,t in totals.items()}
    winner={name:min(options,key=ms.get) for name,options in group_names.items() if options}
    test={m:float(np.sum(1000*np.min([totals[t] for t in names],axis=0))/q.sum())
          for m,names in group_names.items() if names}
    out={'groups':group_names,'q':int(q.sum()),'ms':ms,'best_observed':winner,'hindsight_group':test}
    # Lower bound across *all* controllers sharing these clock trajectories, including
    # counterfactual policies with different queues. Uses no future in decision making.
    if 'excess' in ref[0]:
        grid=np.arange(60,193)
        excess=np.array([r['excess'] for r in ref])
        early=np.array([r['early_work'] for r in ref])
        upload=np.array([r['upload'] for r in ref])
        maxw=np.array([r['max_work'] for r in ref])
        raw=(early[:,None]-excess)/grid
        # For each common slack c, maximize a separate supporting line in every
        # system, then use the aggregate 15% wired share once.
        def bound(c):
            line=np.where(maxw[:,None]/(60*grid)<=c,raw,-np.inf)
            return 1000*(upload+line.max(axis=1)).sum()/q.sum()/(.85+c)
        out['universal_floor_ms']=max(bound(c) for c in np.linspace(.004,.016,121))
    if all(x in winner for x in ('H','B','P','O')):
        H=winner['H']
        t=totals[H]
        hrows,hpaths=data[H]
        rng=np.random.default_rng(6098)
        boot=rng.integers(len(q),size=(5000,len(q)))
        contrasts={}
        for cls in ['O','B','P']:
            m=winner[cls]
            dt=totals[m]-t
            d=1000*dt/q
            delta=dt[boot].sum(1)
            pct=100*delta/totals[m][boot].sum(1)
            absms=1000*delta/q[boot].sum(1)
            xrows,xpaths=data[m]
            pos=neg=0.
            positive=0
            for xp,hp in zip(xpaths,hpaths):
                a,b=(np.load(p.with_suffix('.npy'),mmap_mode='r') for p in (xp,hp))
                for i in range(0,len(a),500000):
                    y=a[i:i+500000]-b[i:i+500000]
                    positive+=int(np.sum(y>0))
                    pos+=np.maximum(y,0).sum()
                    neg+=np.minimum(y,0).sum()
            assert abs(pos+neg-dt.sum())<max(.0001,1.e-7*abs(dt.sum()))
            parts={k:1000*sum(a[k]-b[k] for a,b in zip(xrows,hrows))/q.sum()
                   for k in ['cpu_contention','compute','ingress','inter','upload']}
            contrasts[cls]=dict(against=m,ms=ms[m]-ms[H],pct=100*(1-ms[H]/ms[m]),
                interval_ms=np.percentile(absms,[2.5,97.5]).tolist(),interval_pct=np.percentile(pct,[2.5,97.5]).tolist(),
                per_request_positive=positive/float(q.sum()),positive_ms=1000*pos/q.sum(),negative_ms=1000*neg/q.sum(),
                difference_by_system_ms=d.tolist(),parts=parts)
        out['contrasts']=contrasts
        out['h_wired_share']=sum(r['inter']+r['ingress'] for r in hrows)/t.sum()
        out['limit_ms']=min(400,.8*ms[winner['O']],*(min(.85*ms[winner[t]],ms[winner[t]]-30) for t in ('B','P')))
        out['optimistic_best_observed_ms']=1000*np.min(list(totals.values()),axis=0).sum()/q.sum()
        out['ledgers']={}
        for m,(rows,_) in data.items():
            ledger=[item for row in rows for item in row['extra'].get('ledger',[])]
            if not ledger:continue
            out['ledgers'][m]={v:[float(f([s[v] for s in ledger])) for f in (np.min,np.mean,np.max)]
                for v in ('wall','cpu','limit','proposed','scored','physical_trials')}
    dest=ROOT/('-'.join(tags)+'_audit.json')
    dest.write_text(json.dumps(out,indent=2))
    print('Weighted means',sorted((round(t,3),m) for m,t in ms.items()))
    print('Observed best',winner,'q',q.sum(),'physical floor',out.get('universal_floor_ms'))
    if 'contrasts' in out:
        for cls,c in out['contrasts'].items():
            print(cls,c['against'],round(c['pct'],3),round(c['ms'],3))
        print('Best over observed plans, hindsight',out['optimistic_best_observed_ms'],'limit',out['limit_ms'])


if __name__=='__main__':
    audit(sys.argv[1:])
