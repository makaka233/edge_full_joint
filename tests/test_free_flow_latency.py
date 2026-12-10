import numpy as np
from tests.test_realistic_shape import make_world
from edge_joint.multiscale.native_sparse import NativeSparseFluid


def test_uncontended_work_has_nonzero_free_flow_delay():
    f=NativeSparseFluid(make_world())
    f.set_dispatch(np.ones((28,32),bool),np.full((28,32,32),1/32))
    x=f.advance(900.,np.full((32,10),.001),dt=900.)
    assert x['completed']>200 and x['pending']<1e-6
    assert x['request_seconds_area']==0
    assert x['free_flow_latency_mass']>0
    assert x['conservative_latency_proxy_mean']>0
    assert x['exact_e2e'] is False and x['exact_p99'] is False


def test_change_layout_does_not_erase_accumulated_latency():
    f=NativeSparseFluid(make_world())
    layout=np.ones((28,32),bool)
    probs=np.full((28,32,32),1/32)
    f.set_dispatch(layout,probs)
    f.advance(10.,np.full((32,10),.002),dt=1.)
    old=f.free_flow_latency_mass
    assert old>0
    probs2=np.zeros((28,32,32));probs2[:,:,0]=1
    f.set_dispatch(layout,probs2)
    assert f.free_flow_latency_mass==old
    f.advance(10.,np.full((32,10),.002),dt=1.)
    assert f.free_flow_latency_mass>old


def test_empty_duration_does_not_invent_latency():
    f=NativeSparseFluid(make_world())
    f.set_dispatch(np.ones((28,32),bool),np.full((28,32,32),1/32))
    assert f.latency_proxy_mean() is None
    f.advance(0.,np.zeros((32,10)))
    assert f.free_flow_latency_mass==0
