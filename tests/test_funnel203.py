import numpy as np
from simulation.funnel203 import Trace,stage_selection,forecasts
from simulation.envelope203 import SEEDS
from training.physical203 import make


def test_dedup_and_deepest_gate():
    t=Trace()
    old=np.array([0],dtype=np.int32)
    for epoch in range(192):
        trials=[(i+1.,np.array([17*epoch+i+1],dtype=np.int32)) for i in range(16)]
        # Make the former 4th proposal win a later round.
        if epoch==1:trials[0]=(1.,np.array([4],dtype=np.int32))
        t(old,10.,trials,['row']*16,[9.,1.,2.,3.],1)
        old=trials[0][1]
    d=t.arrays()
    assert len(d['layout'])==3072
    assert d['level'][4]==2 and d['level'][2]==1 and d['level'][5]==0
    assert len(d['checkpoint'])==25 and np.all(d['level'][d['checkpoint']]==3)
    d['rescore']=np.repeat(np.arange(3072)[:,None],2,axis=1)
    ix=stage_selection(d,0)
    assert len(set(ix))==len(ix) and 0 in ix
    assert set(d['level'][ix])=={0,1,2,3}


def test_no_future_in_recheck():
    w=make(SEEDS[0],1,'association')
    fs=forecasts(w)
    for k in ('cpu','bw','demand'):w[k][1:]=np.nan
    for a,b in zip(fs,forecasts(w)):
        for k in ('cpu','bw','demand'):
            assert np.isfinite(b[k]).all()
            np.testing.assert_array_equal(a[k],b[k])
