"""Age mass follows the *same* completion vector as the native sparse fluid."""
from types import SimpleNamespace
import numpy as np
import pytest
from edge_joint.multiscale.native_sparse import NativeSparseFluid
from edge_joint.multiscale.age_ledger import AgeLedger
from .test_realistic_shape import make_world


def mini_world(cpu=1.):
    return SimpleNamespace(
        c=SimpleNamespace(n=2,k=2,services=[[0,1]]),
        nodes=np.array([[cpu,10.,10.,100.,0],[cpu,10.,10.,100.,0]]),
        stages=np.array([[1.,.2,1.,1.,1.],[1.,.2,1.,1.,1.]]),
        directed=[(0,1,100.),(1,0,100.)],
        routes=[[(),(0,)],[(1,),()]])


def probabilities(layout):
    k,n=layout.shape
    p=np.zeros((k,n,n))
    for stage in range(k):
        p[stage,:,np.flatnonzero(layout[stage])[0]]=1.
    return p


def test_overloaded_queue_remembers_lower_age_across_deployment_and_periods():
    s=NativeSparseFluid(mini_world(cpu=1.))
    old=np.array([[1,0],[1,0]],bool)
    ledger=s.enable_age_tracking(floors=(0.,1.,5.,20.,40.,80.))
    s.set_dispatch(old,probabilities(old))
    s.advance(100.,np.array([[4.],[0.]]),dt=5.)
    assert s.queue.sum() > 0
    assert ledger.snapshot().pending_total == pytest.approx(s.queue.sum())
    old_work = float(s.queue[s.cpu[0,0]])
    assert old_work > 0
    # Removing a replica makes it ineligible for NEW S decisions only.
    new=np.array([[0,1],[1,0]],bool)
    s.set_dispatch(new, probabilities(new))
    s.advance(10.,np.zeros((2,1)),dt=5.)
    assert s.queue[s.cpu[0,0]]>0  # old job is still in flight at old CPU
    assert s.age_ledger.pending_age_floor_at_least(20.) > 0
    assert ledger.snapshot().pending_total == pytest.approx(s.queue.sum(),abs=1e-7)
    assert abs(ledger.tagged_completed-s.completed)<1e-7
    assert ledger.nbytes==s.operation_count*len(ledger.floors)*8


def test_lagged_mode_age_mass_matches_same_kernel():
    s=NativeSparseFluid(mini_world())
    layout=np.array([[1,0],[1,0]],bool)
    s.set_dispatch(layout, probabilities(layout))
    s.enable_age_tracking()
    s.advance(12.,np.array([[1.],[0.]]),dt=2.,integration='lagged')
    assert s.age_ledger.snapshot().pending_total==pytest.approx(s.queue.sum(),abs=1e-8)
    assert s.age_ledger.tagged_completed==pytest.approx(s.completed,abs=1e-8)


def test_cannot_invent_ages_after_start_or_claim_e2e():
    s=NativeSparseFluid(mini_world())
    layout=np.array([[1,0],[1,0]],bool)
    s.set_dispatch(layout,probabilities(layout))
    s.advance(50.,np.array([[4.],[0.]]),dt=5.)
    assert s.queue.sum()>0
    with pytest.raises(ValueError,match='empty state'):
        s.enable_age_tracking()
    with pytest.raises(ValueError):
        AgeLedger(2,floors=[0,0,2])


def test_age_memory_cap_is_explicit_and_bounded():
    with pytest.raises(MemoryError):
        AgeLedger(100_000,max_bytes=1000)
    w=make_world()
    s=NativeSparseFluid(w)
    budget=64*1024*1024
    a=s.enable_age_tracking(max_bytes=budget)
    assert a.nbytes < budget
    assert a.nbytes<16*1024*1024
    # A snapshot is fixed in the number of buckets, not the number of users.
    snap=a.snapshot()
    assert len(snap.pending_by_age)==len(a.floors)
    assert snap.approximation=='modeled_age_band_fluid_diagnostic_not_e2e'


def test_age_zero_backlog_and_input_checks():
    a=AgeLedger(2)
    a.begin(1.,np.array([0.,0.]),np.zeros(2))
    a.transfer(np.array([0,1]),np.zeros(2),np.zeros((2,2)))
    a.end(np.zeros(2),0.)
    assert a.snapshot().pending_total==0
    with pytest.raises(ValueError):a.pending_age_floor_at_least(-1)
    with pytest.raises(ValueError):a.begin(-1,np.zeros(2),np.zeros(2))
