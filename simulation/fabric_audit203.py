"""Non-learning P19 reciprocal matched-fabric audit. No selection using results."""
import sys
import json
import numpy as np
from training.physical203 import ROOT,save,make
from simulation.fabric203 import paired
from simulation.envelope203 import SEEDS,ledger,marks,static_prices,floor

ARMS='whole_service scalar family linked swap_family swap_linked'.split()
METRICS='ms upload cpu wire middle wait_net wait_cpu solo_cpu solo_wire cpu_pct ram_pct copies ingress'.split()


def equal_tape(a,b):
    for k in ['meta','stats','seen']:
        ia={'meta':slice(6,8),'stats':(slice(None),[0,3,22,23]),'seen':slice(None)}[k]
        np.testing.assert_array_equal(a[k][ia],b[k][ia])
    np.testing.assert_allclose(a['stats'][:,10],b['stats'][:,10],rtol=1.e-12)


def check(seed,label):
    wa,wb=paired(seed)
    base,_,dll=ledger(seed,make(seed,1,'diverse'),'easy','p14')
    weights=marks(seed,wa,base['stats'],base['seen'])
    requests=int(base['seen'].sum())
    systems=[]
    layouts=[]
    n=len(wa['ram'])
    off=wa['offset'][:-1]
    fits=(np.add.reduceat(wa['r'],off)[:,None]<=wa['ram'])&(np.add.reduceat(wa['s'],off)[:,None]<=wa['ssd'])
    allowed=((wa['r'][:,None]<=wa['ram'])&(wa['s'][:,None]<=wa['ssd'])).astype(np.int32)
    for side,w in enumerate((wa,wb)):
        directory=f'{label}/{side}'
        arms={}
        mat={}
        for arm in ARMS:
            rec,a,lib=ledger(seed,w,arm,directory,profile='fabric'+str(side))
            equal_tape(base,rec)
            assert dll==lib
            assert a['n']==requests
            raw=json.loads((ROOT/directory/f'{seed}_{arm}.json').read_text())
            if arm in ('family','linked'):assert raw['open_probe_ms']['probes']==1070
            if arm=='scalar' or arm.startswith('swap_'):assert raw['open_probe_ms']['probes']==0
            tx=rec['traffic']
            m=2*len(w['leaf_xy'])
            assert np.isclose(tx[2*n:2*n+m].sum(),tx[2*n+m:].sum())
            util=tx/(300*w['bw'][:48].sum(0))
            a.update(uplink_peak=float(util[2*n:].max()),port_peak=float(util[:2*n].max()),
                core_peak=float((rec['offered']/(300*w['cpu'][:48].sum(0))).max()),
                uplink_mib_request=float(tx[2*n:2*n+m].sum()/requests),
                wire_pct=100*a['wire']/a['ms'],active=int(np.count_nonzero(rec['visits'])))
            arms[arm]=a
            mat[arm]=rec['target']
        # Prices need only be non-negative. Use independent mark replay
        # and the actual routing matrix, never feed bounds to a planner.
        price=static_prices(w,allowed)
        val,plain=floor(w,weights,[allowed,mat['linked'],mat['family']],price,base['stats'][:,3].sum())
        ms=1000*val/requests
        assert np.all(val+1e-6>=plain) and min(ms[1:])+1.e-6>=ms[0]
        assert arms['linked']['ms']+1e-6>=ms[1] and arms['family']['ms']+1e-6>=ms[2]
        systems.append(dict(side=side,arms=arms,bound_ms=ms.tolist()))
        layouts.append(mat)
    np.testing.assert_array_equal(layouts[0]['scalar'],layouts[1]['scalar'])
    result={}
    for k in ('family','linked'):
        for j in (0,1):
            np.testing.assert_array_equal(layouts[j][k],layouts[1-j]['swap_'+k])
        d=[v['arms']['swap_'+k]['ms']-v['arms'][k]['ms'] for v in systems]
        changed=layouts[0][k]!=layouts[1][k]
        result[k]=dict(deltas=d,mean=float(np.mean(d)),strict=bool(min(d)>1.e-7),
                       common_cost=min(d)/2,flips=int(changed.sum()),rows=int(changed.any(1).sum()))
    diff=np.any(wa['routes']!=wb['routes'],axis=2)
    return dict(seed=seed,n=requests,dll=dll,sides=systems,cross=result,
        supply=wa['supply_audit'],whole_fits=float(fits.mean()),min_fits=int(fits.sum(0).min()),
        hosts=n,stages=len(allowed),diff_routes=int(diff.sum()),all_routes=n*(n-1))


def group(rows,old):
    n=np.array([r['n'] for r in rows])
    ix=np.random.default_rng(3203).integers(len(n),size=(20000,len(n)))
    def avg(z):return float(n@np.array(z)/n.sum())
    def interval(z):return np.percentile((n*z)[ix].sum(1)/n[ix].sum(1),[2.5,97.5]).tolist()
    def values(k,stat='ms'):
        return np.array([np.mean([a['arms'][k][stat] for a in r['sides']]) for r in rows])
    def ref(k):return np.array([old[r['seed']]['arms'][k]['ms'] for r in rows])
    out=dict(requests=int(len(rows[0]['sides'])*n.sum()),pairs=len(rows),arms={},comparisons={},cross={},
             free_lb=avg([np.mean([s['bound_ms'][0] for s in r['sides']]) for r in rows]))
    arms=out['arms']
    for k in ARMS:
        allcells=[s['arms'][k] for r in rows for s in r['sides']]
        a={key:avg(values(k,key)) for key in METRICS+['uplink_mib_request','active']}
        for key in 'peak gap error boundary drain uplink_peak port_peak core_peak'.split():
            a[key]=max(z[key] for z in allcells)
        for key in ['ge1','ge10','stable','plan','wall']:a[key]=float(sum(z[key] for z in allcells))
        a['share']=100*a['wire']/a['ms']
        a['missed']=[(r['seed'],s['side']) for r in rows for s in r['sides']
                     if not (200<=s['arms'][k]['ms']<=400 and 15<=s['arms'][k]['wire_pct']<=40)]
        arms[k]=a
    y=values('linked')
    for k in ('whole_service','scalar','family'):
        x=values(k)
        pct=100*((x-y)*n)[ix].sum(1)/(x*n)[ix].sum(1)
        out['comparisons'][k]=dict(ms=avg(x-y),ci=interval(x-y),pct=100*avg(x-y)/avg(x),
            pci=np.percentile(pct,[2.5,97.5]).tolist(),wins=int((x>y).sum()),
            strong=int(((x-y>=30)&(x-y>=.15*x)).sum()))
    for k in ('family','linked'):
        stats=[r['cross'][k] for r in rows]
        d=np.array([s['mean'] for s in stats])
        out['cross'][k]=dict(ms=avg(d),ci=interval(d),strict=sum(s['strict'] for s in stats),
            common=avg([s['common_cost'] for s in stats]),
            flips=np.mean([s['flips'] for s in stats]),rows=np.mean([s['rows'] for s in stats]))
    delta=values('family')-y-(ref('family')-ref('linked'))
    out['vs_old']=dict(net_ms=avg(delta),net_ci=interval(delta),family_ms=avg(values('family')-ref('family')),
             linked_ms=avg(y-ref('linked')),old_gap=avg(ref('family')-ref('linked')))
    out['basic']=bool(all(a['stable']==sum(len(r['sides']) for r in rows) for a in arms.values()) and
        200<=avg(y)<=400 and 15<=arms['linked']['share']<=40 and out['comparisons']['whole_service']['pct']>=20)
    f=out['comparisons']['family']
    c=out['cross']['linked']
    out['large']=out['basic'] and f['ms']>=30 and f['pct']>=15
    out['sensitive']=c['ci'][0]>0 and c['strict']>len(rows)/2
    return out


def finish(label,rows):
    assert tuple(r['seed'] for r in rows)==SEEDS
    old={r['seed']:r for r in json.loads((ROOT/'p18/rules.json').read_text())['systems']}
    groups={k:group(part,old) for k,part in [('first',rows[:8]),('second',rows[8:]),('total',rows)]}
    save(ROOT/label/'paired.json',dict(groups=groups,systems=rows))
    for k,g in groups.items():print(k,g['requests'],g['basic'],g['large'],g['sensitive'],g['cross'])


if __name__=='__main__':
    label=sys.argv[1]
    finish(label,[check(seed,label) for seed in SEEDS])
