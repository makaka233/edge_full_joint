"""Age-moment tracking is an O(operations) optional diagnostic."""
import numpy as np
import pytest
from edge_joint.multiscale.native_sparse import NativeSparseFluid
from .test_age_ledger import mini_world, probabilities
from .test_realistic_shape import make_world
from edge_joint.multiscale.state_projection import project_partial_progress


def test_moments_keep_continuous_age_but_do_not_claim_exact_tail():
    m=NativeSparseFluid(mini_world(cpu=.4))
    layout=np.array([[1,0],[1,0]],bool)
    m.set_dispatch(layout,probabilities(layout))
    moments=m.enable_age_moments()
    m.advance(120.,np.array([[3.],[0.]]),dt=5.)
    snap=moments.snapshot()
    assert snap.pending==pytest.approx(m.queue.sum(),abs=1e-7)
    assert snap.mean_modeled_age_seconds>0
    assert snap.std_modeled_age_seconds>=0
    assert snap.approximation=='fluid_age_moments_not_e2e_or_tail'
    assert moments.tagged_completed==pytest.approx(m.completed,abs=1e-7)
    m.set_dispatch(np.array([[0,1],[1,0]],bool),probabilities(np.array([[0,1],[1,0]],bool)))
    m.advance(120.,np.zeros((2,1)),dt=5.)
    assert moments.snapshot().pending==pytest.approx(m.queue.sum(),abs=1e-7)
    assert project_partial_progress(m).age_band_counts is None


def test_moments_smaller_than_age_bands_for_32_nodes_28_stages():
    w=make_world()
    model=NativeSparseFluid(w)
    moments=model.enable_age_moments()
    assert moments.nbytes==model.operation_count*3*8
    assert moments.nbytes < 3*1024*1024
    with pytest.raises(ValueError):model.enable_age_tracking()
    with pytest.raises(ValueError):model.enable_age_moments()
