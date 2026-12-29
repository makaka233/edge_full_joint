import numpy as np
import pytest
from training.origin192 import decompose, ARMS


def test_interaction_is_shared_and_linear_effects_exact():
    x=np.array(ARMS)
    cols=np.asarray([2.,3.,5.,7.])
    y=x@cols+8*x.prod(axis=1)
    v,c=decompose(np.stack((y,-y)))
    np.testing.assert_allclose(v[0],cols+2)
    np.testing.assert_allclose(v[1],-v[0])
    np.testing.assert_array_equal(c[0,:,0],cols)
    np.testing.assert_array_equal(c[0,:,-1],cols+8)


def test_factor_checks():
    for bad in (np.zeros(8),np.full(16,np.nan)):
        with pytest.raises(ValueError):
            decompose(bad)
