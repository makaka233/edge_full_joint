"""Post-hoc diagnostics on frozen P20 short probes. No new decisions or fitting."""
import json
import numpy as np
from simulation.envelope203 import SEEDS
from training.physical203 import ROOT,save,make


def open_data(seed,method):
    return json.loads((ROOT/'p20/site'/f'{seed}_{method}.json').read_text())['open_probe_ms']


def common_scores(start,stop):
    # Candidate IDs change when duplicate matrices are skipped. Match by formula.
    maps=[]
    for seed in SEEDS:
        data=open_data(seed,'family')['scores'][start:stop]
        x={tuple(row['weights'] or []):row['ms'] for row in data}
        assert len(x)==stop-start
        maps.append(x)
    shared=sorted(set.intersection(*(set(x) for x in maps)))
    z=np.array([[x[k] for k in shared] for x in maps])
    assert np.isfinite(z).all() and (z>0).all()
    ref=z.min(axis=1)
    relative=z/ref[:,None]-1
    # Optimistic common lower envelope for this finite set on these short marks only.
    fixed=float(z.mean(axis=0).min())
    return dict(common=len(shared),all_min=float(np.mean([min(x.values()) for x in maps])),
                shared_min=float(ref.mean()),fixed_min=fixed,
                shared_gap_pct=100*(1-float(ref.mean())/fixed),
                best_worst_pct=100*float(relative.max(axis=0).min()),
                max_within5=int((relative<=.05).sum(axis=0).max()),
                universal5=int((relative<=.05).all(axis=0).sum()),
                first3=float(z[:,[shared.index(x) for x in [(),(1,1,1,0,0,0),(4,1,1,0,0,0)]]].mean(axis=0).min()) if start==0 else None)


def transitions(seed):
    run=open_data(seed,'linked')
    steps=run['steps'][:run['selected']*8]
    changes=run['verification']['changes']
    assert len(changes)==sum(step[1]>0 for step in steps)
    split=[c for c in changes if 'costs' in c]
    assert 8*len(split)==run['verification']['calls']
    multi=sum(len(c['rows'])>1 for c in changes)
    constrained=sum(c['direct']==0 for c in changes)
    stats=dict(moves=len(changes),multi=multi,no_direct=constrained,split=len(split))
    pair=np.array([c['costs'] for c in split]).reshape(-1,2,4)
    base,a,b,ab=pair.transpose(2,0,1)
    assert np.isfinite(pair).all()
    sy=a+b-base-ab
    strict=(a>base)&(b>base)&(ab<base)
    return dict(seed=seed,**stats,both_interact=int((sy>0).all(1).sum()),
                both_better=int((ab<base).all(1).sum()),
                both_strict=int(strict.all(1).sum()),one_or_more=int(strict.any(1).sum()),
                any_single_both=int((((a<base).all(1))|((b<base).all(1))).sum()),
                interaction_sum=float(sy.mean(axis=1).sum()))


def envelope():
    # Hindsight lower envelope over actually executed staged matrices only.
    rows=json.loads((ROOT/'p21/ledger.json').read_text())['systems']
    pairs=json.loads((ROOT/'p20/paired.json').read_text())['systems']
    assert [r['seed'] for r in rows]==[r['seed'] for r in pairs]==list(SEEDS)
    items=[]
    for row,pair in zip(rows,pairs):
        arms={k:a for k,a in row['arms'].items() if k not in ('whole_service','trial6')}
        new=pair['sides'][1]
        for k in ('swap_family','swap_linked'):
            arms[k]=new['arms'][k]
        assert all(a['stable'] and a['n']==row['n'] for a in arms.values())
        a=arms['linked']
        np.testing.assert_allclose(a['ms'],a['upload']+a['wire']+a['cpu'],atol=1.e-7)
        win=min(arms,key=lambda k:arms[k]['ms'])
        options=[k for k,b in arms.items() if 200<=b['ms']<=400 and 15<=b['wire_pct']<=40]
        ok=min(options,key=lambda k:arms[k]['ms']) if options else None
        # If no slower than linked and wire/T >= 15%, C <= .85*T_linked - U.
        # With every frame above each parallelism cap, the ledger's solo time
        # is an absolute floor for fixed execution sites, even across frames.
        w=make(row['seed'],1,'association')
        assert w['p'].max()<=w['cpu'].min()
        cap=.85*a['ms']-a['upload']
        items.append(dict(seed=row['seed'],n=row['n'],fastest=win,minimum=arms[win]['ms'],
            configured=ok,configured_min=arms[ok]['ms'] if ok else None,
            cpu_ceiling=cap,change_required_ms=max(0.,a['solo_cpu']-cap),
            global_floor=new['bound_ms'][0],fixed_floor=new['bound_ms'][1],
            linked=a['ms'],family=arms['family']['ms']))
    results={}
    for key,part in [('first',items[:8]),('second',items[8:]),('total',items)]:
        def mean(k):return sum(a[k]*a['n'] for a in part)/sum(a['n'] for a in part)
        target=min(.85*mean('family'),mean('family')-30.)
        results[key]=dict(minimum=mean('minimum'),configured=mean('configured_min') if all(
            a['configured'] for a in part) else None,threshold=target,shortfall=mean('minimum')-target,
            global_floor=mean('global_floor'),fixed_floor=mean('fixed_floor'))
    return dict(rows=items,groups=results)


if __name__=='__main__':
    rows=[transitions(s) for s in SEEDS]
    sums={k:sum(r[k] for r in rows) for k in rows[0] if k!='seed'}
    out=dict(short12=common_scores(0,24),short3=common_scores(24,528),
             evidence=sums,systems_with_strict=sum(r['both_strict']>0 for r in rows))
    print(out)
    limits=envelope()
    print(limits['groups'])
    save(ROOT/'p21'/'diagnostic.json',dict(**out,rows=rows,limits=limits))
