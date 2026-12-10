"""A passing *workload* projection must never authorize long-term RL Reward."""
import numpy as np
import pytest
from edge_joint.multiscale.validation_gate import (compare_native_projection,WorkloadErrorGate)
from edge_joint.multiscale.native_checkpoint import (NativeCheckpoint,layout_digest,
                                                     capture_native_checkpoint)
from edge_joint.multiscale.native_sparse import NativeSparseFluid
from edge_joint.multiscale.protocol import ValidationError
from .test_age_ledger import mini_world, probabilities


def paired_fixture():
    f=NativeSparseFluid(mini_world(cpu=2.))
    placement=np.array([[1,0],[1,0]],bool)
    f.set_dispatch(placement,probabilities(placement))
    f.advance(10.,np.array([[.2],[0.]]),dt=1.)
    snap=f.snapshot()
    exact=NativeCheckpoint(f.time,layout_digest(f.layout),7,
                           round(float(f.queue.sum())), round(float(f.completed)),
                           snap.work_by_resource.copy(),np.zeros(round(float(f.queue.sum()))),
                           round(float(f.admitted)),0.,0.,f.capacities.copy())
    return f,exact


def test_projection_accepts_only_same_clock_deployment_policy_and_trace():
    f,exact=paired_fixture()
    e=compare_native_projection(f,exact,study_id='case',trajectory_id='rep1',
        same_initial_state=True,same_exogenous_arrivals=True,policy_version=7)
    assert e.total_resource_work_error==0
    assert e.max_capacity_normalized_work_seconds==0
    assert e.active_request_error >= 0
    with pytest.raises(ValidationError):
        compare_native_projection(f,exact,study_id='case',trajectory_id='rep1',
            same_initial_state=False,same_exogenous_arrivals=True,policy_version=7)
    with pytest.raises(ValidationError):
        compare_native_projection(f,exact,study_id='case',trajectory_id='rep1',
            same_initial_state=True,same_exogenous_arrivals=False,policy_version=7)
    with pytest.raises(ValidationError):
        compare_native_projection(f,exact,study_id='case',trajectory_id='rep1',
            same_initial_state=True,same_exogenous_arrivals=True,policy_version=9)
    f.advance(1.,np.zeros((2,1)),dt=1.)
    with pytest.raises(ValidationError):
        compare_native_projection(f,exact,study_id='case',trajectory_id='rep1',
            same_initial_state=True,same_exogenous_arrivals=True,policy_version=7)


def test_gate_uses_unique_trajectory_ids_not_contiguous_periods():
    f,exact=paired_fixture()
    gate=WorkloadErrorGate(min_trajectories=3,max_active_abs=5.,max_resource_seconds=1e-9,
                           max_completion_abs=5.)
    for i in range(2):
        e=compare_native_projection(f,exact,study_id='case',trajectory_id=f'seed{i}',
            same_initial_state=True,same_exogenous_arrivals=True,policy_version=7)
        gate.add(e)
    assert not gate.decision().accepted_for_workload_diagnostics
    e=compare_native_projection(f,exact,study_id='case',trajectory_id='seed2',
        same_initial_state=True,same_exogenous_arrivals=True,policy_version=7)
    gate.add(e)
    assert gate.decision().accepted_for_workload_diagnostics
    assert not gate.decision().reward_certified
    with pytest.raises(ValidationError,match='independent'):
        gate.add(e)
    with pytest.raises(ValidationError,match='Reward'):
        gate.authorize_reward('D')


def test_breach_rejects_workload_and_even_more_rejects_reward():
    f,exact=paired_fixture()
    bad=NativeCheckpoint(exact.time,exact.deployment_digest,exact.policy_version,
        exact.active_requests,exact.completed_requests,
        exact.resource_work + 50.,exact.active_age_seconds,
        exact.total_requests,0.,0.,exact.resource_capacities.copy())
    gate=WorkloadErrorGate(min_trajectories=2,max_resource_seconds=1.)
    for i in range(2):
        gate.add(compare_native_projection(f,bad,study_id='a',trajectory_id=str(i),
            same_initial_state=True,same_exogenous_arrivals=True,policy_version=7))
    assert not gate.decision().accepted_for_workload_diagnostics


def test_native_checkpoint_uses_live_jobs_and_request_ages():
    class Res:
        def __init__(self,x):self.x=x;self.capacity=10.
        def outstanding(self):return self.x
    from types import SimpleNamespace
    req1=SimpleNamespace(finish=None,arrival=SimpleNamespace(time=1.))
    req2=SimpleNamespace(finish=5.,arrival=SimpleNamespace(time=2.))
    q=SimpleNamespace(now=10.,version=3,active_requests=1,
        deployment=np.array([[1,0],[0,1]],bool),
        requests=[req1,req2],resources=[Res(2.5),Res(.2)],
        verify=lambda:(0.,0.))
    snap=capture_native_checkpoint(q)
    assert snap.pending_over_age(9.)==1
    assert snap.pending_over_age(9.01)==0
    assert snap.completed_requests==1
    assert snap.resource_work.tolist()==[2.5,.2]
    assert snap.source=='exact_native_live_simulator_projection'
    q.active_requests=0
    with pytest.raises(ArithmeticError):capture_native_checkpoint(q)


def test_checkpoint_guard_against_memory_expansion():
    q=type('Q',(),{'requests':[0,1,2]})()
    with pytest.raises(MemoryError):capture_native_checkpoint(q,max_requests=2)
