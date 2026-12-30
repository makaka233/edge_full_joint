"""REBUILD199 2x2 attribution. Only pre-existing D operations are switched.

Both starts see the same per-host supply, demand and topology. The same
cross-service exchange pass can either leave or edit the target. No action
repair, training, or oracle choice between runs.
"""
from argparse import ArgumentParser
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
from pathlib import Path
import json
import time

import numpy as np

from simulation.control199 import _Planner, verify, choose
from training.physical199 import Engine, make, observation, summary, ROOT, save, revision

ARM = ('chain_hold','chain_exchange','subset_hold','subset_exchange')
SEEDS = tuple(range(1994101,1994109))
BASE = ROOT / 'factor'
DLL = ROOT / 'physical199.dll'


def targets(w):
    obs=observation(w)
    result={}
    for start,mode in [('chain','topo'), ('subset','joint')]:
        a=_Planner(mode,obs)
        a.cover()
        a.fill()
        x=a.x.copy()
        a=_Planner('joint',obs)
        a.x[:]=x
        a.exchange(False)
        for suffix,arr in [('hold',x), ('exchange',a.x)]:
            verify(w,arr)
            result[start+'_'+suffix]=np.ascontiguousarray(arr,np.int32)
    np.testing.assert_array_equal(result['chain_hold'],choose('topo',obs))
    np.testing.assert_array_equal(result['subset_exchange'],choose('joint',obs))
    return result


def run(seed):
    w=make(seed,14)
    xs=targets(w)
    rows={}
    external=None
    for key in ARM:
        x=xs[key]
        begin=time.perf_counter()
        stem=BASE/f'{seed}_{key}'
        if stem.with_suffix('.json').exists():raise FileExistsError(stem)
        h=Engine(w,seed*29+17,DLL)
        hashes=[]
        try:
            for i in range(6):
                r=h.run(x if i==0 else None,14400*(i+1),warm=i==0,drain=i==5)
                hashes.append(r['meta'][6:8].copy())
            s=summary(r,86400,w)
            assert s['meta']['numeric_pass']
            if external is None:
                external=(hashes,r['seen'],r['stats'][:,[0,3,22,23]])
            else:
                for v,a in zip(external,(hashes,r['seen'],r['stats'][:,[0,3,22,23]])):
                    np.testing.assert_array_equal(v,a)
            np.savez_compressed(stem.with_suffix('.npz'),x=x,hashes=hashes,**r)
            s.update(sha=revision(),source=sha256(Path(__file__).read_bytes()).hexdigest(),
                     dll=sha256(DLL.read_bytes()).hexdigest(),seed=seed,mode=key,
                     seconds=86400,wall=time.perf_counter()-begin)
            save(stem.with_suffix('.json'),s)
            rows[key]=s['delay_ms']
        finally:h.close()
    print(seed,rows,flush=True)


def analyse():
    groups={}
    versions=set()
    for seed in SEEDS:
        rows=[]
        for key in ARM:
            stem=BASE/f'{seed}_{key}'
            s=json.loads(stem.with_suffix('.json').read_text())
            assert s['seed']==seed and s['seconds']==86400 and s['mode']==key
            versions.add((s['dll'],s['source']))
            if key in ('chain_hold','subset_exchange'):
                name='topo' if key=='chain_hold' else 'joint'
                path = ROOT/'port'/f'{seed}_{name}.npz'
                if path.exists():
                    with np.load(stem.with_suffix('.npz')) as r,np.load(path) as a:
                        np.testing.assert_array_equal(r['hashes'],a['meta'][:6,6:8])
                        np.testing.assert_array_equal(r['x'],a['x'][0])
                        np.testing.assert_array_equal(r['seen'],a['seen'][5])
            rows.append(s)
        n=rows[0]['all_requests']
        assert all(r['all_requests']==n for r in rows)
        a,b,c,d=[r['delay_ms'] for r in rows]
        groups[seed]=dict(n=n,ms=dict(zip(ARM,[a,b,c,d])),stable=[r['stable'] for r in rows],
               gain_on_chain=a-b,gain_on_subset=c-d,interaction=(c-d)-(a-b))
    assert len(versions)==1
    total=sum(g['n'] for g in groups.values())
    means={k:sum(g['n']*g['ms'][k] for g in groups.values())/total for k in ARM}
    a,b,c,d=means.values()
    out=dict(versions=list(versions),n=total,means=means,by_seed=groups,
        gain_on_chain=a-b,gain_on_subset=c-d,interaction=(c-d)-(a-b))
    save(BASE/'report.json',out)
    print(out)


def main():
    ap=ArgumentParser()
    ap.add_argument('--report',action='store_true')
    ap.add_argument('--jobs',type=int,default=2)
    options=ap.parse_args()
    if not options.report:
        BASE.mkdir(parents=True,exist_ok=False)
        with ProcessPoolExecutor(max_workers=options.jobs) as pool:
            list(pool.map(run,SEEDS))
    analyse()


if __name__=='__main__':
    main()
