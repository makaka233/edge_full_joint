"""All-origin decomposition, with no changes to scoring, S, or workload."""
import sys,json
import numpy as np
from simulation.build205 import ROOT

def attribution(folder):
    d=ROOT/folder
    audit=json.loads((d/'audit.json').read_text())
    seeds=json.loads((d/'run.json').read_text()).get('seeds',list(range(205101,205109)))
    raw=[]
    for seed in seeds:
        for t in [0,7200]:
            data=json.loads((d/f'{seed}_{t}.json').read_text())
            rows=data['rows']
            def pick(kind,by='cold'):
                return min((r for r in rows if r['kind'] in kind.split('+')),key=lambda r:r[by])
            with np.load(d/f'{seed}_{t}.npz') as z:
                v={k:z[k] for k in z.files}
            def pair(h,j):
                # A stage is counted when dispatched. Remaining pre-bound
                # requests cannot be counted twice. Totals do not identify
                # request-wise decisions or exact route sequence.
                x,y=[v[i['uid']] for i in (h,j)]
                a,b=[v[i['uid']+'v'] for i in (h,j)]
                assert a.sum()==b.sum()
                assert not np.any(a[~x]) and not np.any(b[~y])
                return dict(bits=int((x!=y).sum()),removed=int((x&~y).sum()),
                    unused=int(((x&~y)&(a==0)).sum()),removed_visits=float(a[~y].sum()),
                    new_visits=float(b[~x].sum()),visits=float(a.sum()),
                    reallocated=float(abs(a-b).sum()*.5),
                    benefit_ms=1000*(h['test']-j['test']))
            p=pick('portfolio')
            bank='portfolio+exchange+move'
            u={r['uid']:r for r in rows}
            q=p['requests']
            stats=dict(seed=seed,t=t,q=q,open=data['open'],vs_move=pair(p,pick('move')),
                       vs_best=pair(p,pick(bank,'test')),vs_exchange=pair(p,pick('exchange')))
            for tag in ['exchange','move']:
                trials=[pair(u[r['ref']],r) for r in rows if r['tag']==tag]
                stats[tag]=trials
            raw.append(stats)
    out={}
    for k in ['vs_move','vs_best','vs_exchange','exchange','move']:
        v=[(p,r['q']) for r in raw for p in (r[k] if isinstance(r[k],list) else [r[k]])]
        def total(key):return sum(r[key] for r,q in v)
        out[k]=dict(removed=total('removed'),unused_fraction=total('unused')/max(1,total('removed')),
                  observed_removed=total('removed_visits')/total('visits'),
                  observed_added=total('new_visits')/total('visits'),
                  min_reallocated=total('reallocated')/total('visits'),
                  same=sum(not r['bits'] for r,q in v),
                  mean_ms=sum(r['benefit_ms']*q for r,q in v)/sum(q for r,q in v))
    b=audit['banks']
    joint=b['portfolio+exchange+move']
    out['opportunities']=dict(
        portfolio_selection=b['portfolio']['cold']['regret_ms'],
        original_coverage=b['portfolio']['test']['ms']-b['portfolio+exchange']['test']['ms'],
        added_coverage=b['portfolio+exchange']['test']['ms']-joint['test']['ms'],
        budgeted=b['portfolio']['cold']['ms']-b['move']['cold']['ms'],
        oracle=b['portfolio']['cold']['ms']-joint['test']['ms'])
    print(folder)
    for k,r in out.items():print(k,*(f'{i}={x:.5g}' for i,x in r.items()))
    (d/'support.json').write_text(json.dumps(dict(raw=raw,summary=out),indent=1,allow_nan=False))

if __name__=='__main__':attribution(sys.argv[1])
