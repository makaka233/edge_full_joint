"""Offline lower bounds using only realised input. Not passed to decisions."""
import ctypes as ct
import hashlib
import numpy as np

from training.physical199 import Engine, ROOT, observation, save
from simulation.compare199 import MAIN, SIMPLE
from simulation.products199 import make
from simulation.capacity199 import balanced
from simulation.control199 import choose

DAY=86400


def arrivals(seed,w):
    h=Engine(w,seed*29+17,ROOT/'tape199.dll')
    jobs=np.zeros((DAY,22))
    digest=np.zeros((6,2))
    f=h.dll.arrivals199
    f.argtypes=(ct.c_void_p,ct.c_int,ct.c_void_p,ct.c_void_p)
    f.restype=None
    try:f(h.handle,DAY,jobs.ctypes.data,digest.ctypes.data)
    finally:h.close()
    with np.load(ROOT/'port'/f'{seed}_speed.npz') as z:
        np.testing.assert_array_equal(z['meta'][:6,6:8],digest)
        stats=z['stats'][5]
    check=jobs.sum(0)*w['work'].min(1)/w['p']
    np.testing.assert_allclose(np.add.reduceat(check,w['offset'][:-1]),
                               stats[:,23]-stats[:,3],rtol=1e-9)
    return jobs,stats


def single(w,b,x,jobs):
    lo,hi=w['offset'][b:b+2]
    floor=np.zeros(DAY)
    first=0.
    for mask in range(1,1<<(hi-lo)):
        sub=np.array([r for r in range(lo,hi) if (mask>>(r-lo))&1])
        y=np.where(x[sub].any(0),1/w['work'][sub].sum(0),0)
        capacity=w['cpu']@y
        min_job=np.where(x[sub],w['work'][sub]*y,np.inf).min(1)
        per_request=1.5*1.15*min_job.sum()
        due=min_job@jobs.T[sub]
        cap=np.repeat(capacity,300)
        first=max(first,due[:900].sum()/cap[:900].sum())
        # D(t) is the maximal excess for a block ending at integer t.
        # During the next second allow its entire supply up front.
        d=np.cumsum(np.r_[0.,due-cap])
        debt=d-np.minimum.accumulate(d)
        queued=np.maximum(0.,debt[:-1]-cap-1e-5)/per_request
        floor=np.maximum(floor,queued)
    return float(floor.sum()),float(first)


def main(factory=make,folder_out='cuts'):
    out={}
    policies=SIMPLE+('joint','balance','plus')
    total=0
    for s in MAIN:
        w=factory(s,1)
        obs=observation(w)
        jobs,st=arrivals(s,w)
        count=int(st[:,0].sum())
        total+=count
        out[s]=dict(n=count,policies={})
        for a in policies:
            x=balanced(obs,a=='plus') if a in ('balance','plus') else choose(a,obs)
            folder='challenge' if a in ('balance','plus') else 'exit'
            if factory is not make:folder='interfaces'
            src=ROOT/folder/f'{s}_{a}.npz'
            if src.exists():
                with np.load(src) as z:assert (z['x']==x).all()
            pairs=np.array([single(w,b,x,jobs) for b in range(8)])
            area=np.maximum(st[:,23],pairs[:,0]).sum()
            out[s]['policies'][a]=dict(floor_ms=float(area*1000/count),per_b_area=pairs[:,0].tolist(),
                first_frame=pairs[:,1].tolist(),x_sha256=hashlib.sha256(x.tobytes()).hexdigest())
        print(s, [round(u['floor_ms'],2) for u in out[s]['policies'].values()],flush=True)
    panel={a:sum(g['n']*g['policies'][a]['floor_ms'] for g in out.values())/total for a in policies}
    save(ROOT/(folder_out+'.json'),dict(systems=out,panel=panel,n=total))
    print(panel)


if __name__=='__main__':main()
