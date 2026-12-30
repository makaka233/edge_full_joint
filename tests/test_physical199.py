"""REBUILD199 physics regressions, no training or production examples."""
import numpy as np
from training.physical199 import make, Engine, observation, choose, verify, summary

def test_system():
    seed=1993001
    w=make(seed,1)
    longer=make(seed,14)
    for k in ('demand','cpu','bw'):
        assert np.array_equal(w[k],longer[k][:len(w[k])])
    x=choose("joint",observation(w))
    illegal=x.copy()
    illegal[0]=0
    for bad in (illegal,np.ones_like(x),x.astype(float)+.2):
        try:verify(w,bad)
        except ValueError:pass
        else:raise AssertionError("accepted illegal X")
    def run(w,x,seq):
        h=Engine(w,seed*29+17)
        try:
            for i,t in enumerate(seq):
                rec=h.run(x,t,warm=i==0,drain=i==len(seq)-1)
            info=summary(rec,seq[-1],w)
            assert info['gap']<1e-7 if 'gap' in info else info['meta']['max_gap']<1e-7
            assert np.array_equal(rec['target'],x)
            assert not np.count_nonzero(rec['visits'][x==0])
            return rec
        finally:h.close()

    a=run(w,x,[1350])
    b=run(w,x,[270,300,732,900,1350])
    for k in a: np.testing.assert_allclose(a[k],b[k],rtol=1e-11,atol=1e-10)
    c=run(w,choose("topo",observation(w)),[1350])
    d=run(dict(w,bw=w['bw']*0.65),x,[1350])
    for rec in (c,d):
        assert np.array_equal(a['meta'][6:8],rec['meta'][6:8])
        np.testing.assert_array_equal(a['seen'],rec['seen'])
        np.testing.assert_array_equal(a['stats'][:,3],rec['stats'][:,3])
        assert not np.array_equal(a['stats'][:,5],rec['stats'][:,5])
    # Reload after another independent system, including in-flight clocks.
    new=make(seed+2,1)
    e=run(new,choose("speed",observation(new)),[180])
    assert not np.array_equal(a['meta'][6:8],e['meta'][6:8])
    f=run(w,x,[1350])
    for k in a: np.testing.assert_array_equal(a[k],f[k])
    print("PASS prefix, legality, accounting, clock segmentation, upload invariance, isolation",a['seen'].sum())

def test_live_redeployment():
    """An extreme legal cutover with no common target elements, not a score."""
    seed=1993002
    w=make(seed,1)
    old=np.eye(22,len(w['ram']),dtype=np.int32)
    new=np.roll(old,1,axis=1)
    assert not (old & new).any()
    def once(switch):
        h=Engine(w,seed*29+17)
        try:
            t=h.run(old,.50,warm=True)
            assert t['meta'][1]>0 and t['visits'].sum()>0
            before=t['visits'].copy()
            if switch:
                t=h.run(new,.50)
                assert t['meta'][5]==22 and t['meta'][16]>0
                assert np.array_equal(t['visits'],before)
            t=h.run(None,1.,drain=True)
            info=summary(t,1.,w)
            assert info['meta']['numeric_pass'] and info['meta']['open']==0
            assert t['meta'][11]==22*(1+switch)
            assert np.array_equal(t['target'],new if switch else old)
            if switch:
                assert np.array_equal(t['visits'][old>0],before[old>0])
                assert info['ms']['wait']>0 and t['visits'][new>0].sum()>0
            return t
        finally:
            h.close()
    a,b=once(False),once(True)
    np.testing.assert_array_equal(a['meta'][6:8],b['meta'][6:8])
    np.testing.assert_array_equal(a['seen'],b['seen'])
    np.testing.assert_array_equal(a['stats'][:,3],b['stats'][:,3])

if __name__=="__main__":
    test_system()
    test_live_redeployment()
