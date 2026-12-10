"""All 28 stages on one legal node: severe CPU backlog is never discarded.

This is a synthetic stress case and MUST NOT be interpreted as the intended
placement policy or as a realistic outcome of the original 3500-user model.
"""
import numpy as np
import pytest
from edge_joint.multiscale.native_sparse import NativeSparseFluid
from .test_realistic_shape import make_world


def test_synthetic_overload_persists_without_artificial_terminal_reset():
    m=NativeSparseFluid(make_world())
    d=np.zeros((28,32),bool);d[:,0]=True
    p=np.zeros((28,32,32));p[:,:,0]=1.
    m.set_dispatch(d,p)
    m.enable_age_moments()
    observed=[]
    for gs in range(8):
        row=m.advance(7200.,np.full((32,10),.4),dt=900.)
        observed.append(row['pending'])
        assert abs(row['mass_residual'])<1e-7*max(1,m.admitted)
        assert m.age_ledger.tagged_completed==pytest.approx(m.completed,rel=1e-7)
    assert observed[0]>0
    assert observed[-1]>observed[0]  # keep old overload, do not reset
    assert m.age_ledger.snapshot().mean_modeled_age_seconds > 0
    assert m.time==8*7200.
