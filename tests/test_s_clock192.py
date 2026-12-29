"""Numerical three-clock tests. Each arm opens an independent cold world."""
import numpy as np
import pytest

from research.REBUILD192 import s_clock as p


@pytest.fixture(scope="module")
def engine():
    with p.single_core():
        yield p.independent(p.OUT/"s_clock_a")


@pytest.mark.parametrize("index",[p.AUDIT,p.STRESS])
def test_asynchronous_calls_and_exact_score_accounting(engine,index):
    result=p.paired(engine,index)
    assert result["same_requests"] and result["S_destinations_different"]>0
    assert result["paired_td_identity_relative"]<1e-10
    assert len(result["arms"][0]["calls"])!=len(result["arms"][1]["calls"])
    for arm in result["arms"]:
        marks=arm["triggers"]
        assert marks[0]==-1 and 0 in marks and 1 in marks
        assert arm["calls"]==np.flatnonzero(marks!=0).tolist()
        assert arm["physical_replay_bitwise"]
        d=arm["clock"]
        assert d["trigger_opportunities"]==p.PERIODS-1
        assert d["calls"]+d["retained"]==p.PERIODS
        assert d["max_td_logp_error"]<1e-10 and d["max_s_logp_error"]<1e-10
        assert d["max_native_S_integral_relative"]<1e-8
        assert all(v["finite_difference_relative"]<1.e-6 and v["norm"]>0 for v in d["gradients"].values())
        assert d["wrong_S_at_period_start_relative"]>1.e-5
        assert arm["physical"]["active_after"]==0
        if index==p.STRESS:
            assert d["S_free_drain"]>0 and d["wrong_S_without_drain_relative"]>1.e-5
            assert arm["physical"]["active_at_cutoff"]>0
            assert any(r[2] and r[3] for r in arm["holders_on_invoke"])


def test_clock_cost_and_action_corruption_rejected(engine):
    data=p.case(p.STRESS)
    a,row,visits,score,_=p.execute(engine,data,0)
    with pytest.raises(ArithmeticError,match="alignment"):
        p.replay_td(engine,data,0,a,visits[::-1])
    corrupted={**a,"exposure":a["exposure"].copy()}
    corrupted["exposure"][-1,0]+=row["total"]
    with pytest.raises(AssertionError):
        p.physical(data,corrupted,row)
    corrupted={**a,"holders":a["holders"].copy()}
    corrupted["holders"][0,0,0]+=1
    with pytest.raises(AssertionError):
        p.replay_s(data,0,corrupted,row,score)
    corrupted={**a,"done":a["done"].copy()}
    corrupted["done"][0,2]=-2
    with pytest.raises(ArithmeticError,match="destination"):
        p.replay_s(data,0,corrupted,row,score)
