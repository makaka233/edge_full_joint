"""Pathwise static complete-chain capacity certificate. No action sampling.

A whole-chain dispatcher may split stages arbitrarily across the eligible
hosts. Give each chain exclusive access to every such host and every other
resource at infinite speed. For a unique eligible host use actual core
seconds; otherwise lower-bound each stage by its best eligible core cost.
"""
import ctypes as ct
import json
import numpy as np
from simulation.corpus200 import make
from simulation.audit200 import ROOT
from training.physical199 import Engine, ROOT as ENGINE
from hashlib import sha256


def check(seed):
    w=make(seed,1)
    sec=14400
    n=sec//300
    src=ENGINE/'tape199.dll'
    h=Engine(w,seed*29+17,src)
    jobs=np.zeros((sec,22))
    digest=np.zeros(2)
    f=h.dll.arrivals199
    f.argtypes=(ct.c_void_p,ct.c_int,ct.c_void_p,ct.c_void_p)
    f.restype=None
    try:
        f(h.handle,sec,jobs.ctypes.data,digest.ctypes.data)
    finally:
        h.close()
    # The CPU and catalogue change, but marks, stage counts and wireless
    # clocks are paired. Cross-check the realized reference product.
    with np.load(ROOT/'development'/f'{seed}_chain.npz') as z:
        np.testing.assert_array_equal(digest,z['meta'][-1,6:8])
        stat=z['stats'][-1]
    from simulation.world200 import make as original
    base=original(seed,1)
    for k in ['demand','inputs','offset']:
        np.testing.assert_array_equal(w[k],base[k])
    need=jobs.sum(0)*base['work'].min(1)/base['p']
    np.testing.assert_allclose(np.add.reduceat(need,w['offset'][:-1]),
                               stat[:,23]-stat[:,3],rtol=1.e-9)
    count=int(stat[:,0].sum())
    cases={}
    for b,(l,r) in enumerate(zip(w['offset'][:-1],w['offset'][1:])):
        fit=(w['r'][l:r].sum()<=w['ram']+1.e-9)&(w['s'][l:r].sum()<=w['ssd']+1.e-9)
        hosts=np.flatnonzero(fit)
        if not len(hosts):
            cases['ABCDEFGH'[b]]=dict(eligible=[],possible=False)
            continue
        fastest=w['work'][l:r][:,hosts].min(1)
        demand=jobs[:,l:r]@fastest
        supply=np.repeat(w['cpu'][:n,fit].sum(1),300)
        # W(at integer t) >= largest cumulative work deficit up to t.
        # Throughout [t,t+1) grant the entire next second of capacity early.
        # Account for each unfinished request by at most its own maximum
        # minimum-core work, including every stage of this business.
        cum=np.cumsum(np.r_[0.,demand-supply])
        debt=np.maximum(cum-np.minimum.accumulate(cum)-1.e-5,0.)
        upper=1.5*1.15*fastest.sum()
        pending=np.maximum(debt[:-1]-supply,0.)/upper
        windows=[900,1800,sec]
        cases['ABCDEFGH'[b]]=dict(eligible=hosts.tolist(),possible=True,
            first_mean_rps=w["demand"][0,:,b].sum(),exclusive_rps_upper=supply[0]/fastest.sum(),
            windows=windows,minimum_core_s=[demand[:t].sum() for t in windows],
            available_core_s=[supply[:t].sum() for t in windows],
            unfinished_lower=[int(debt[t]/upper) for t in windows],
            max_boundary_lower=int(debt[900::900].max()/upper),
            system_ms_lower=1000*pending.sum()/count)
    return dict(seed=seed,requests=count,stream=digest.tolist(),cases=cases,
                delay_ms_lower=sum(i.get('system_ms_lower',0) for i in cases.values()),
                tape_sha256=sha256(src.read_bytes()).hexdigest())


if __name__=='__main__':
    rows=[check(k) for k in range(1994101,1994109)]
    (ROOT/'whole_bounds.json').write_text(json.dumps(rows,indent=2,allow_nan=False),encoding='utf8')
    for row in rows:
        print(row['seed'],row['delay_ms_lower'],max(x.get('max_boundary_lower',0) for x in row['cases'].values()))
    print(rows[3]['cases']['H'])
