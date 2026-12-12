import numpy as np
import pytest

from edge_joint.native7200.validation.environment_b_build import inputs,routes
from edge_joint.native7200.validation.environment_b_transfer import paths,HARDWARE
from edge_joint.native7200.validation.environment_b_pair import ROW
from edge_joint.native7200.validation.environment_b_transfer_audit import decompose,contrast


@pytest.mark.parametrize("key",HARDWARE)
def test_controls(key):
    _,hw,_=inputs(key)
    m=paths(hw,routes(hw)[2])
    a,b=m["base"][0],m["chain"][0]
    heads=[s[0] for s in hw["services"]]
    assert np.array_equal(a[heads],b[heads])
    assert np.array_equal(a.sum(1),b.sum(1))
    def overlap(x):
        return sum((x[i]&x[j]).sum() for s in hw["services"] for i,j in zip(s,s[1:]))
    assert overlap(b)>overlap(a)
    for t,x in enumerate(m["clock"]):
        np.testing.assert_array_equal(x,m["office" if 5<=t<9 else "base"][t])
    for chain in hw["services"]:
        for i,j in zip(chain,chain[1:]):
            assert hw["output_Mbit"][i]==hw["input_Mbit"][j]


def test_unknown_hardware_fails():
    with pytest.raises(ValueError,match="Unregistered"):
        inputs(0)


def split(ticks,hosts,end):
    hw = dict(services=[[0,1]],input_Mbit=[1.,1.],work_CU=[1.,1.],cpu_CU_s=[10.,10.])
    batch=np.zeros(1,dtype=ROW)
    hop=np.array([[0,1],[1,0]])
    return decompose(batch,np.array([ticks]),np.array([hosts]),np.array([end]),hw,
                     (hop,None,hop*.05,None))


def test_split_on_host_and_cross_region_clock():
    v=split([[.1,.1],[.3,.4],[0,0]],[1,2,0],.6)
    for name,value in dict(wireless=100,access=0,inter=100,inter_idle=50,cpu=400,e2e=600).items():
        assert v[name][0]==pytest.approx(value)
    assert split([[.1,.1],[.3,.3],[0,0]],[1,1,0],.6)["local"][0]==1
    with pytest.raises(ValueError,match="same host"):
        split([[.1,.1],[.3,.4],[0,0]],[1,1,0],.6)
    with pytest.raises(ValueError,match="clock"):
        split([[.1,.1],[.3,.2],[0,0]],[1,2,0],.6)


@pytest.mark.parametrize("ticks,nodes,expected",[
    ([[0,0],[0,0],[0,0]],[0,0,0],[1500,0,0,0]),
    ([[.1,0],[0,0],[0,0]],[2,0,0],[100,1400,0,0]),
    ([[.1,.1],[.3,0],[0,0]],[1,2,0],[100,0,1200,200]),
    ([[.1,.1],[.3,.5],[0,0]],[1,2,0],[100,0,200,1200])])
def test_deadline_partial_stage(ticks,nodes,expected):
    z=split(ticks,nodes,-1.5)
    np.testing.assert_allclose([z[k][0] for k in ("wireless","access","inter","cpu")],expected)
    assert z["e2e"][0]==11500 and z["penalty"][0]==10000


def test_pair_sign_including_reversal():
    base=dict(e2e=100,inter=10)
    for final,wire,shrink in [(97,12,2),(94,9,-1),(109,24,-4)]:
        item=dict(e2e=final,inter=wire,absolute=0,rest_absolute=0)
        assert contrast(item,base)["net_shrink_ms"]==shrink
