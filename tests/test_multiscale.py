import numpy as np
import pytest
from edge_joint.multiscale import (FluidNetwork, OperationGraph, MacroRollout,
                                   ProbeMeasurement, ValidationError, check_conservation)


def line(cap=10.):
    return OperationGraph(np.array([0,1]),np.ones(2),np.array([cap,cap]),
                          np.array([[0.,1.],[0.,0.]]))


def probe():
    return ProbeMeasurement(24.,300,300,0.5,0.9,False,0)


def test_capacity_mass_and_drain():
    model=FluidNetwork(line(10.))
    r=model.advance(10.,np.array([3.,0.]),step_seconds=0.5)
    assert abs(r['admitted']-30.)<1e-10
    assert abs(r['completed']+r['active']-30.)<1e-7
    assert abs(check_conservation(model.state))<1e-7
    r2=model.advance(20.,np.zeros(2),step_seconds=0.5)
    assert r2['active']<1e-7
    assert abs(model.state.completed-30.)<1e-7


def test_overload_queue_persists_across_periods():
    model=FluidNetwork(line(2.))
    first=model.advance(7200.,np.array([5.,0.]),step_seconds=30.)
    later=model.advance(7200.,np.array([5.,0.]),step_seconds=30.)
    assert later['active']>first['active']>0
    assert model.state.admitted==72000.
    assert abs(check_conservation(model.state))<1e-6


def test_snapshot_is_bounded_and_isolated():
    model=FluidNetwork(line())
    model.advance(7200.,np.array([2.,0.]))
    snapshot=model.state.snapshot()
    snapshot.queue[0]+=5.
    assert model.state.queue[0]!=snapshot.queue[0]
    assert model.state.queue.size==2
    assert model.state.steps==480


def test_invalid_route_and_negative_arrivals():
    with pytest.raises(ValueError):
        OperationGraph(np.array([0]),np.array([1.]),np.array([1.]),np.array([[1.1]]))
    with pytest.raises(ValueError):
        FluidNetwork(line()).advance(1.,np.array([-1.,0.]))


def test_e2e_not_fabricated():
    roll=MacroRollout(FluidNetwork(line()),max_uncalibrated_periods=0)
    with pytest.raises(ValidationError):
        roll.period(np.array([1.,0.]))
    r=roll.period(np.array([1.,0.]),probes=[probe()])
    assert r['state_time']==7200.
    assert not r['exact_e2e_available'] and r['reward_source']=='unvalidated_surrogate'
    assert r['probe_count']==1
    with pytest.raises(ValidationError):
        roll.period(np.array([1.,0.]),probes=[probe()])


def test_168_periods_no_hidden_reset():
    roll=MacroRollout(FluidNetwork(line()),max_uncalibrated_periods=0)
    for _ in range(168):
        row=roll.period(np.array([0.5,0.]),probes=[ProbeMeasurement(24.,100,100,0.4,0.8,True,0,True)],step_seconds=900.)
    assert row['period']==168 and row['state_time']==168*7200.
    assert row['task_conservation_residual']<1e-6
    assert len(roll.history)==168
