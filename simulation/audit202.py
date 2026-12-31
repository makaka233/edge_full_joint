"""Whole-system supply ledger, including ex-ante unlimited-routing tests."""
from pathlib import Path
import json
import numpy as np
from simulation.usage202 import make
from simulation.control199 import _pack
from simulation.audit201 import audit,_native
from training.physical199 import observation
from training.physical200 import decision
ROOT=Path('runs/results/REBUILD202')
SEEDS=tuple(range(2024101,2024109))
ARMS=('packed','shared')


def supply(seed):
    full=make(seed)
    small=make(seed,profile='nested')
    w=full
    for k in ('r','s','p','data','work','names','subscriptions','call_hz'):
        assert np.array_equal(small[k],w[k][:len(small[k])]) if k!='subscriptions' else np.array_equal(small[k],w[k][:,:8])
    for k in ('cpu','bw','routes','ram','ssd','terminals'):
        assert np.array_equal(small[k],w[k])
    np.testing.assert_allclose(small['demand'],w['demand'][:,:,:8],rtol=1e-13)
    assert (small['demand'].sum((1,2))<w['demand'].sum((1,2))).all()
    demand=w['demand'][:16].sum(1)
    n=len(w['ram'])
    rps=demand.mean(0)
    idx=w['biz']
    cores=w['cpu'][:48].reshape(16,3,n).mean(1)
    def bound(x):
        per_stage=np.where(x,w['work'],np.inf).min(1)
        lower=(demand[:,idx]@per_stage)/cores.sum(1)
        # Necessary per-stage service pressure with all hosts dedicated.
        peak=demand[:,idx]/(cores@(x/w['work']).T)
        return dict(min_work_load=lower.mean(),largest_stage_pressure=peak.max(),
                    mean_stage_pressure=peak.mean(0).max())
    all_hosts=(w['r'][:,None]<=w['ram'])&(w['s'][:,None]<=w['ssd'])
    fits=np.logical_and.reduceat(all_hosts,w['offset'][:-1],axis=0)
    for k,c in [('r','ram'),('s','ssd')]:
        fits&=np.add.reduceat(w[k],w['offset'][:-1])[:,None]<=w[c]
    result=dict(n=n,names=''.join(w['names']),terminals=w['terminals'].sum(),
                subscriptions=w['subscriptions'].sum(),stage_count=len(idx),
                calls_per_subscriber_hz=w['call_hz'],local_subscriptions=w['subscriptions'],
                terminal_counts=w['terminals'],mean_core_supply=cores.sum(1).mean(),
                nested_rps=small['demand'][:16].sum((1,2)).mean(),rps=rps.sum(),rps_by_class=rps,
                ref_core_rate=rps[idx]@w['ref_work'],ref_mid_mib_s=rps[idx]@w['data']-rps@w['data'][w['offset'][1:]-1],
                result_mib_s=rps@w['data'][w['offset'][1:]-1],
                coverage=_pack(w,False) is not None,whole_coverage=_pack(w,True) is not None,
                individually_eligible=all_hosts.sum(1),chain_eligible=fits.sum(1),
                any_stages=bound(all_hosts),chain_unlimited=bound(fits[idx]) if fits.any(1).all() else None)
    return result


def screen():
    ROOT.mkdir(exist_ok=True,parents=True)
    rows={}
    for seed in SEEDS:
        r=rows[seed]=supply(seed)
        print(seed,r['names'],r['terminals'],r['subscriptions'],*(round(r[k],2) for k in
           ['nested_rps','rps','ref_core_rate','mean_core_supply','ref_mid_mib_s','result_mib_s']),
           r['whole_coverage'],r['chain_eligible'].min(),r['any_stages']['min_work_load'])
    (ROOT/'supply.json').write_text(json.dumps(_native(rows),indent=1,allow_nan=False))


def results(label='subscribers',arms=ARMS):
    d=audit(label,SEEDS,arms,rng_seed=202,root=ROOT,factory=make)
    if not d['evidence_valid']:
        raise ValueError(d['issues'])
    (ROOT/(label+'_audit.json')).write_text(json.dumps(d,indent=1,allow_nan=False))
    for a,g in d['groups'].items():
        print(a,g['requests'],g['delay_ms'],g['wire_share'],g['middle_ms'],g['resources']['cpu_load'],g['unstable_seeds'])
    for p in d['pairs']:
        print(p['reference'],p['candidate'],p['faster'],p['pooled']['delay_saved_fraction'],p['ci95']['delay_saved_fraction'])


if __name__=='__main__':
    import sys
    if '--supply' in sys.argv:screen()
    else:results()
