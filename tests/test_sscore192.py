"""Independent verification of the opt-in REBUILD192 native dispatch observer."""
import numpy as np
import pytest

from research.REBUILD192 import s_benchmark as probe
from simulation.catalog192 import AP, B, M, draw, key, provision


@pytest.fixture(scope="module")
def engine():
    return probe.independent()


def test_isolated_kernel_and_finite_differences(engine):
    original,info=probe.original()
    binary=probe.Path(engine.load()._name)
    assert binary.parent.parent==probe.BUILDS
    assert probe.sha(binary.parent/"engine.cpp")==probe.hashlib.sha256(probe.instrument()).hexdigest()
    assert original!=binary and info["source"]==probe.physical()
    m=probe.micro(engine)
    assert m["checks"]["finite_difference_relative"]<1.e-6
    assert m["checks"]["integral_relative"]<1.e-9
    assert m["checks"]["max_logp_error"]<1.e-10
    assert m["physical"]["pulls"] and m["physical"]["startup"]>0
    assert m["score"]["max_probability_error"]<1.e-12


def fixture():
    # Numerical stress fixture only. Two business chains share a contended
    # CPU, with subsequent free choices largely after the last arrival.
    s=provision(draw("audit",19298013))
    assert s.n>=M+1
    x=np.zeros((M,s.n),np.uint8)
    x[np.arange(M),np.arange(M)]=1
    x[2,2]=0
    x[2,0]=1
    x[1,0]=1
    x[3,M]=1
    rate=np.zeros((2,AP*B))
    rate[:,:2]=.03
    caps=np.repeat(s.rates[None,:],2,axis=0)
    caps[:,0]=[.25,.4]
    weights=np.random.default_rng(key("audit",s.index,"native-S")).normal(0.,.25,64)
    return s,(np.cumsum(rate,axis=1),caps),x,weights


def test_busy_capacity_carry_forced_and_drain(engine):
    data=fixture()
    first,row,_,_,_=probe.measure(engine,data,"forward",block=1)
    full,out,score,trace,_=probe.measure(engine,data,"score",block=1,capture=True)
    probe.equal(full,first,"congested physical")
    assert row==out and row["drain"]>0 and row["elapsed_physical"]>1800
    assert row["contested"][0] and row["cross"][0] and row["cpu_wire_radio"][1]>0
    assert full["residual"][0,0,1]>0 and not full["residual"][-1].any()
    assert score["drain_free"]>0 and score["events"]>score["free"]>0
    assert score["scored_candidates"]==2*score["free"]
    assert row["free"]==row["requests"]
    assert np.all(full["delivered"]<=full["available"]*(1.+1.e-8))
    assert np.isclose(full["available"][0,0],900*.25)
    assert np.isclose(full["available"][1,0],(row["elapsed_physical"]-900)*.4)
    assert np.isclose(score["final_area"],row["total"])
    checked=probe.trace_check(data,score,trace)
    assert checked["forced"]==row["decisions"]-row["free"]
    no_trace,row2,score2,_,_=probe.measure(engine,data,"score",block=1)
    probe.equal(full,no_trace)
    assert row==row2 and score2["trace_rows"]==0
    np.testing.assert_array_equal(score2["gradient"],score["gradient"])


def test_counter_resolution_warning(engine):
    s,tape,x,_=fixture()
    weights=np.zeros(64)
    weights[4]=1.      # Synthetic stress test only, not used in the measured panel.
    weights[7]=64.
    data=(s,tape,x,weights)
    _,_,stats,rows,_=probe.measure(engine,data,"score",block=1,capture=True)
    assert np.isclose(stats["noise_span"],probe.noise_check()["span"])
    assert stats["max_gap"]>stats["noise_span"] and stats["outside_noise_span"]>0
    assert np.isfinite(rows[:,9]).all()
    rare=rows[:,9]< -stats["noise_span"]
    assert rare.any() and np.all(rows[rare,6]!=rows[rare,5])
    assert np.all(np.exp(rows[rare,9])>0)
