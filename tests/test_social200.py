"""Check the marginal price against the frozen static load functional."""
from simulation.social200 import Shared, expected_min
from simulation.mixed200 import make
from training.physical199 import observation
from simulation.capacity199 import balanced
from simulation.joint200 import choose
import numpy as np


def test_cost_gradient():
    w=observation(make(2003004))
    m=Shared(w,False)
    assert np.isclose(expected_min([1]),1.)
    assert np.isclose(expected_min([1,1,1]),.9)
    assert np.isclose(expected_min([26,16,13]),expected_min([16,13]))
    x=balanced(w)
    cpu,net,v,f,prop=m.flows(x,m.background,0.*m.speed)
    f=f.sum(0)
    # Evaluate a differentiable, untied array by using different capacities.
    comp,route=m.marginal(cpu,net,f)
    def cost(z,g):
        t,h=m.rates(m.background+(z*m.share).sum(0),np.einsum('ijk,ij->k',m.paths,g)/m.speed)
        return np.sum(t*z)+np.sum(h*g)
    rng=np.random.default_rng(2003004)
    dv=rng.uniform(0.,.1,v.shape)
    df=rng.uniform(0.,.1,f.shape)
    eps=1.e-5
    measured=(cost(v+eps*dv,f+eps*df)-cost(v-eps*dv,f-eps*df))/(2*eps)
    wanted=(comp*dv).sum()+(route*df).sum()
    np.testing.assert_allclose(measured,wanted,rtol=1.e-6,atol=1.e-6)


def test_shared_start():
    w=observation(make(2003003))
    x=choose(w,whole=True,common=True)
    y=choose(w,common=True)
    assert np.array_equal(x,x[w['offset'][np.repeat(np.arange(8),np.diff(w['offset']))]])
    assert Shared(w,True).cost(x)[0]==Shared(w,False).cost(x)[0]
    assert Shared(w,False).cut_floor(y)>=0
