"""Pair the original and conditionally recomposed complete systems."""
import sys,json
import numpy as np
from training.physical203 import ROOT,save
from simulation.association203 import verify_pair,transport
from simulation.fabric_audit203 import ARMS,group
from simulation.envelope203 import SEEDS,ledger,static_prices,floor,marks

OLD=dict(linked='p17',scalar='p18',whole_service='p14',family='p18')


def check(seed,label):
    a,b=verify_pair(seed)
    ref,_,dll=ledger(seed,a,'scalar','p18')
    n=int(ref['seen'].sum())
    entries=[]
    layouts=[]
    for k,w in enumerate((a,b)):
        arms={}
        xs={}
        nh=len(w['ram'])
        for arm in ARMS:
            source=(label+'/site' if k else OLD.get(arm,label+'/back'))
            profile='association' if k else 'diverse'
            raw,v,lib=ledger(seed,w,arm,source,profile=profile)
            assert lib==dll and v['n']==n
            np.testing.assert_array_equal(ref['seen'],raw['seen'])
            np.testing.assert_array_equal(ref['meta'][6:8],raw['meta'][6:8])
            np.testing.assert_array_equal(ref['stats'][:,[0,3,22]],raw['stats'][:,[0,3,22]])
            np.testing.assert_allclose(ref['stats'][:,10],raw['stats'][:,10],rtol=1.e-12)
            data=json.loads((ROOT/source/f'{seed}_{arm}.json').read_text())['open_probe_ms']
            if arm in ('family','linked'):assert data['probes']==1070
            if arm.startswith('swap_') or arm=='scalar':assert data['probes']==0
            tx=raw['traffic']
            use=tx/(300*w['bw'][:48].sum(0))
            v.update(uplink_peak=float(use[nh*2:].max()),port_peak=float(use[:nh*2].max()),
                core_peak=float((raw['offered']/(300*w['cpu'][:48].sum(0))).max()),
                uplink_mib_request=float(tx[2*nh:].sum()/n),active=int(np.count_nonzero(raw['visits'])),
                wire_pct=100*v['wire']/v['ms'])
            xs[arm]=raw['target']
            arms[arm]=v
        weights=marks(seed,w,raw['stats'],raw['seen'])
        allowed=((w['r'][:,None]<=w['ram'])&(w['s'][:,None]<=w['ssd'])).astype(np.int32)
        val,plain=floor(w,weights,[allowed,xs['linked'],xs['family']],static_prices(w,allowed),raw['stats'][:,3].sum())
        ms=1000*val/n
        assert np.all(val+1e-6>=plain) and min(ms[1:])+1.e-6>=ms[0]
        assert arms['linked']['ms']+1.e-6>=ms[1] and arms['family']['ms']+1.e-6>=ms[2]
        entries.append(dict(side=k,arms=arms,bound_ms=ms.tolist()))
        layouts.append(xs)
    result={}
    for m in ('family','linked'):
        np.testing.assert_array_equal(layouts[1]['swap_'+m],transport(b,layouts[0][m]))
        np.testing.assert_array_equal(layouts[0]['swap_'+m],transport(b,layouts[1][m],True))
        d=[s['arms']['swap_'+m]['ms']-s['arms'][m]['ms'] for s in entries]
        changed=layouts[0][m]!=transport(b,layouts[1][m],True)
        result[m]=dict(deltas=d,mean=float(np.mean(d)),strict=bool(min(d)>1.e-7),
                       common_cost=min(d)/2,flips=int(changed.sum()),rows=int(changed.any(1).sum()))
    return dict(seed=seed,n=n,dll=dll,sides=entries,cross=result,supply=a['supply_audit'],
                machines=b['machine'].tolist(),operators=b['operator'].tolist(),
                moved_hosts=int((b['machine']!=np.arange(nh)).sum()),
                moved_operators=int((b['operator']!=np.arange(len(b['r']))).sum()))


def summarize(rows,old):
    out=group(rows,old)
    def single(k):
        # Standalone reports per side; do not count matched twins as independent.
        g=group([dict(r,sides=[r['sides'][k]]) for r in rows],old)
        g.pop('cross')
        g.pop('sensitive')
        return g
    out['original']=single(0)
    out['recomposed']=single(1)
    # Extra change in sensitivity between the two methods, paired by system.
    t=np.array([r['n'] for r in rows])
    gain=np.array([r['cross']['linked']['mean']-r['cross']['family']['mean'] for r in rows])
    ix=np.random.default_rng(3203).integers(len(rows),size=(20000,len(rows)))
    out['additional']=dict(ms=float(t@gain/t.sum()),
        ci=np.percentile((t*gain)[ix].sum(1)/t[ix].sum(1),[2.5,97.5]).tolist())
    return out


def finish(label,rows):
    assert tuple(r['seed'] for r in rows)==SEEDS
    old={r['seed']:r for r in json.loads((ROOT/'p18/rules.json').read_text())['systems']}
    groups={k:summarize(part,old) for k,part in [('first',rows[:8]),('second',rows[8:]),('total',rows)]}
    save(ROOT/label/'paired.json',dict(groups=groups,systems=rows))
    for k,g in groups.items():print(k,g['requests'],g['recomposed']['basic'],g['recomposed']['large'],g['sensitive'],g['cross'])


if __name__=='__main__':
    label=sys.argv[1]
    finish(label,[check(seed,label) for seed in SEEDS])
