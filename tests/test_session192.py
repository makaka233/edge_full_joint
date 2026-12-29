import numpy as np
import pytest
from simulation.catalog192 import provision, draw, DUTY, INTERVAL
from training.session192 import sensor, calibrate, rates, ratio_bank


def test_observation_is_pre_arrival_and_length_independent():
    for i in range(40):
        s=provision(draw('physics',19288100+i))
        obs=sensor(s)
        np.testing.assert_array_equal(obs.sum(-1),s.sources)
        assert obs.min()>=0 and obs.dtype.kind=='i'
        for length in (1,8,96):
            f=s.exogenous(length)[0][0]
            expected=np.cumsum((obs[:,:,1]/(DUTY*INTERVAL)).reshape(-1))
            np.testing.assert_array_equal(f,expected)


def test_session_not_imposed():
    with pytest.raises(ValueError):
        sensor(draw('physics',1))


def test_signed_fit_and_counts():
    rng=np.random.default_rng(9)
    x=rng.integers(0,16,(80,8,2))
    beta=rng.random((8,2))
    y=(x*beta).sum(-1)
    a,b=calibrate(x,y)
    np.testing.assert_allclose(b,beta)
    np.testing.assert_array_equal(a[:,0],a[:,1])
    np.testing.assert_allclose(rates(x,b),y/7200)
    np.testing.assert_allclose(ratio_bank(x,y,b),1.)
    with pytest.raises(ValueError):
        calibrate(x,-y)
