import numpy as np
import pytest

from research.DEPLOYMENT_AUTHORITY.return_credit import DIRECTIONS, MAX_SCORE_RMS, REWARD_SCALE, STEP
from research.DEPLOYMENT_AUTHORITY.return_credit import coefficient_step, random_basis
from research.DST_ZERO_FRONTIER.train import Experiment


def test_isotropic_directions_and_actual_affine_score_update():
    seed=20
    basis=random_basis(seed,1,40,12)
    np.testing.assert_allclose(basis.T@basis,np.eye(DIRECTIONS),atol=1e-12)
    np.testing.assert_array_equal(random_basis(seed,1,40,12),basis)
    assert not np.allclose(random_basis(seed,1,56,12),basis)
    rng=np.random.default_rng(30)
    raw=rng.normal(size=(25,11))
    center=raw.mean(0)
    scale=raw.std(0)
    differences=rng.normal(size=(2,DIRECTIONS))
    slope,finish,rms=coefficient_step(raw,center,scale,basis,differences)
    standardized=np.column_stack(((raw-center)/scale,np.ones(len(raw))))
    proposed=standardized@basis@(STEP*np.tanh(differences.mean(0)/REWARD_SCALE))
    expected=proposed*min(1.,MAX_SCORE_RMS/np.sqrt(np.mean(proposed**2)))
    np.testing.assert_allclose(raw@slope-finish,expected,atol=1e-12)
    np.testing.assert_allclose(rms,np.sqrt(np.mean(expected**2)))
    slope2,finish2,_=coefficient_step(raw,center,scale,basis,-differences)
    np.testing.assert_allclose(slope2,-slope)
    np.testing.assert_allclose(finish2,-finish)
    slope0,finish0,rms0=coefficient_step(raw,center,scale,basis,np.zeros_like(differences))
    np.testing.assert_array_equal(slope0,np.zeros(11))
    assert finish0==rms0==0


def test_return_credit_training_protocol_restore_backward_compatible(tmp_path):
    standard=Experiment('prior-free-matrix',tmp_path,tmp_path,set())
    paired=Experiment('prior-free-matrix',tmp_path,tmp_path,set(),return_only_credit=True)
    assert 'return_only_credit' not in standard.training_state()
    standard.restore(standard.training_state())
    paired.restore(paired.training_state())
    with pytest.raises(ValueError):
        paired.restore(standard.training_state())
    with pytest.raises(ValueError):
        standard.restore(paired.training_state())
    with pytest.raises(ValueError):
        Experiment('direct-matrix',tmp_path,tmp_path,set(),return_only_credit=True)


def test_legacy_probe_amplitude_and_registered_smaller_training_treatment(tmp_path):
    args = ('prior-free-matrix', tmp_path, tmp_path, set())
    legacy = Experiment(*args, return_only_credit=True)
    small = Experiment(*args, return_only_credit=True, return_probe_amplitude=.2)
    assert legacy.credit_metadata()['return_probe_amplitude'] == .6
    assert small.credit_metadata()['return_probe_amplitude'] == .2
    old_record = dict(legacy.training_state())
    del old_record['return_probe_amplitude']
    legacy.restore(old_record)
    small.restore(small.training_state())
    for wrong in (legacy.training_state(), old_record):
        with pytest.raises(ValueError):
            small.restore(wrong)
    with pytest.raises(ValueError):
        legacy.restore(small.training_state())
    with pytest.raises(ValueError):
        Experiment(*args, return_probe_amplitude=.2)
    for invalid in (0., -1., float('nan'), float('inf')):
        with pytest.raises(ValueError):
            Experiment(*args, return_only_credit=True, return_probe_amplitude=invalid)
