"""Request can be in exactly one active resource operation at a time."""
import numpy as np
import pytest
from edge_joint.multiscale.native_sparse import NativeSparseFluid
from edge_joint.multiscale.state_projection import project_partial_progress
from .test_age_ledger import mini_world,probabilities


def test_stage_phase_accounts_for_cpu_links_and_wireless_without_double_counting():
    m=NativeSparseFluid(mini_world(cpu=.5))
    layout=np.array([[0,1],[1,0]],bool)   # nonlocal stage0, then stage1
    m.set_dispatch(layout,probabilities(layout))
    m.enable_age_tracking()
    m.advance(20.,np.array([[2.],[0.]]),dt=2.)
    snap=project_partial_progress(m)
    assert snap.pending_total==pytest.approx(m.queue.sum(),abs=1e-7)
    assert snap.pending_cpu_by_stage.sum()+snap.pending_wired_by_stage.sum()+snap.pending_wireless_by_service.sum()==pytest.approx(snap.pending_total)
    assert snap.age_band_counts.shape==(2,len(m.age_ledger.floors))
    # Stage mass cannot include wireless uploads, which belong to the request's
    # still-unstarted first stage and are tracked separately.
    assert snap.age_band_counts.sum()<=snap.pending_total+1e-7
    assert snap.semantics=='approximate_inflight_and_stage_work_no_e2e'


def test_redeploy_does_not_erase_per_stage_old_work():
    m=NativeSparseFluid(mini_world(cpu=.5))
    a=np.array([[1,0],[1,0]],bool)
    m.set_dispatch(a,probabilities(a))
    m.advance(20.,np.array([[2.],[0.]]),dt=2.)
    before=project_partial_progress(m)
    b=np.array([[0,1],[1,0]],bool)
    m.set_dispatch(b,probabilities(b))
    after=project_partial_progress(m)
    np.testing.assert_allclose(before.pending_cpu_by_stage,after.pending_cpu_by_stage)
    np.testing.assert_allclose(before.pending_wired_by_stage,after.pending_wired_by_stage)
    assert after.pending_total==pytest.approx(before.pending_total)
