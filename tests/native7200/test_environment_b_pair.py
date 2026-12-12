"""Does not load a DLL, read any trained model or advance simulation time."""
import numpy as np
import pytest

from edge_joint.native7200.configuration import _cpp_array
from edge_joint.native7200.validation.environment_b_build import (
    inputs, routes, tables, header, ROUND,
)
from edge_joint.native7200.validation.environment_b_design import designs, legal, fees
from edge_joint.native7200.validation.environment_b_pair import stats, ROW, compare_prefix
from scripts.native_7200s import command_for


def test_standalone_launcher():
    args,_,out = command_for("pair-env-b",["--output",f"runs/results/{ROUND}/trial"])
    assert args[-3].endswith("environment_b_pair") and out.name=="trial"
    assert ROW.itemsize==32 and ROW.fields["uid"][1]==16
    with pytest.raises(ValueError):
        command_for("pair-env-b",["--output","configs/b"])


def test_header_matches_and_base_routes_stay_unit_cost():
    _,hw,eff = inputs()
    expected = tables(hw,eff)
    text = header(expected)
    for field,values in expected.items():
        assert _cpp_array(text,field)==values
    hops,ids,time,bw = routes(hw)
    assert np.array_equal(hops,hops.T) and hops.max()==6
    for i,j in np.ndindex(32,32):
        n=hops[i,j]
        assert np.all(ids[i,j,n:]==-1)
        assert abs(time[i,j]-sum(1/bw[ids[i,j,:n]]))<1e-12


def test_layout_pair_and_fees():
    _,hw,_=inputs()
    m=designs(hw,routes(hw)[2])
    for key,states in m.items():
        assert all(legal(x,hw) for x in states)
        assert (states.sum(2)==(4 if key=="thin" else 5)).all()
    assert np.array_equal(m["base"][:5],m["switch"][:5])
    assert np.array_equal(m["office"][5:],m["switch"][5:])
    assert (m["thin"]<=m["base"]).all()
    a,b=m["switch"][[4,5]]
    assert (a!=b).sum()==16
    assert fees(a,a,hw)[1]==0 and fees(b,a,hw)[1]>0
    assert not legal(np.ones((28,32),bool),hw)
    assert not legal(np.zeros((28,32),bool),hw)


def test_penalty():
    z=stats(np.array([-.1,.2,.4]))
    assert z["penalized_ms"]==pytest.approx(12100/3)
    assert z["completed_ms"]==pytest.approx(300)
    assert stats(np.array([-1.]))["completed_ms"] is None


def test_pre_switch_equality_is_by_terminal_not_arrival():
    t=np.array([1.,2.,3.9,4.5])
    a=np.array([1.3,-3.5,4.1,4.8])
    b=np.array([1.3,-3.5,4.3,5.0])
    report=compare_prefix(t,a,b,4.)
    assert report["terminal_before"]==2 and report["in_flight"]==report["differing_after"]==1
    for index in (0,1,2):
        other=b.copy()
        other[index]=3.99
        with pytest.raises(ValueError,match="terminals"):
            compare_prefix(t,a,other,4.)
