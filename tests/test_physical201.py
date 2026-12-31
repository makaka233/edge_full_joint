"""Catalogue identity, arrival process, physical ABI, causal equivalence."""
from pathlib import Path
import numpy as np
from simulation.catalog201 import make
from simulation.mixed200 import make as legacy
from training.physical199 import Engine,summary,observation
from training.physical200 import decision

DLL=Path('runs/results/REBUILD201/physical201.dll')
PREV=Path('runs/results/REBUILD200/physical200.dll')


def test_nested():
    sizes=set()
    for seed in range(2010101,2010113):
        a=make(seed,1,'eight')
        b=make(seed,1)
        sizes.add(len(b['names']))
        assert len(np.unique(b['names']))==len(b['names'])>8
        for k in ('ram','ssd','xy','routes','cpu','bw','nominal_bw'):
            np.testing.assert_array_equal(a[k],b[k])
        for k in ('p','offset','r','s','work','names','scale','data','inputs'):
            np.testing.assert_array_equal(a[k],b[k][:len(a[k])])
        u=a['demand'];v=b['demand']
        np.testing.assert_allclose(u.sum(2),v.sum(2),atol=1.e-13,rtol=0.)
        np.testing.assert_allclose(u/u[:,:,:1],v[:,:,:8]/v[:,:,:1])
    assert len(sizes)>1


def episode(w,x,times,lib=DLL):
    h=Engine(w,20109,lib)
    try:
        for i,t in enumerate(times):
            r=h.run(x if not i else None,t,warm=not i,drain=i+1==len(times))
        assert summary(r,times[-1],w)['meta']['numeric_pass']
        return r
    finally:h.close()


def test_abi():
    w=legacy(2010101,1)
    x=decision('packed',observation(w))
    a=episode(w,x,[320],PREV)
    b=episode(w,x,[320])
    for k in a:np.testing.assert_array_equal(a[k],b[k])


def test_varied_comparisons():
    for seed in (2010102,2010104):
        w=make(seed,1)
        v=make(seed,2)
        for k in w:
            np.testing.assert_array_equal(w[k],v[k][:len(w[k])])
        x,y=[decision(a,observation(w)) for a in ('packed','shared')]
        assert np.array_equal(x,x[w['offset'][w['biz']]])
        a=episode(w,x,[930])
        b=episode(v,x,[300,900,930])
        d=episode(w,y,[930])
        for k in a:np.testing.assert_allclose(a[k],b[k],atol=1.e-8,rtol=1.e-10)
        assert np.array_equal(a['stats'][:,[0,3,22,23]],d['stats'][:,[0,3,22,23]])
        assert np.array_equal(a['meta'][6:8],d['meta'][6:8])
        assert not a['visits'][x==0].any() and not d['visits'][y==0].any()
