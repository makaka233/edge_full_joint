import numpy as np
from simulation.forecast203 import Score,pool
from training.physical203 import make
from simulation.control203 import verify


def test_contention_and_conservation():
    routes=np.zeros((2,2,2),np.int32)
    routes[0,1,0]=routes[1,0,1]=1
    w=dict(routes=routes,cpu=np.full(2,4.),bw=np.full(2,10.),demand=np.array([[2.,2.],[0.,0.]]),
        offset=np.array([0,2,4]),work=np.full((4,2),.1),p=np.ones(4),data=np.array([1.,0.,1.,0.]),
        inputs=np.array([.5,.5]),prop=np.zeros((2,2)))
    z=Score(w)
    x=np.vstack([np.eye(2,dtype=int)]*2)
    for flag in (0,1):
        s,a=z.compute(x,flag)
        np.testing.assert_allclose(a['visits'],x*2)
        np.testing.assert_allclose(a['offered'],[.4,.4])
        np.testing.assert_allclose(a['traffic'],[4.,0.])
        u=.1 if flag else .05
        expected=.2*(1+u**4/(1-u))+.1/(1-(.4 if flag else .2))
        np.testing.assert_allclose(s,1000*expected)


def test_pool_never_calls_engine_or_reads_future(monkeypatch):
    import training.physical203 as physical
    def forbidden(*args,**kwargs):raise AssertionError('trial used')
    monkeypatch.setattr(physical,'Engine',forbidden)
    w=make(2034403,1,'association')
    xs,scores,count=pool(w,2034403,rounds=4)
    for x in xs:verify(w,x)
    assert count<len(xs) and np.isfinite(scores).all()
    for k in ('demand','cpu','bw'):w[k][1:]=np.nan
    ys,other,_=pool(w,2034403,rounds=4)
    np.testing.assert_array_equal(xs,ys)
    np.testing.assert_allclose(scores,other,rtol=1.e-12)
