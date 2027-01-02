import numpy as np
import pytest
from simulation.review207 import occupancy


def test_price_bound_and_coverage_checks():
    w = dict(speed=np.array([1., 2.]), cpu=np.array([[1., 1.], [1., 1.]]),
             ram=np.array([2., 2.]), ssd=np.array([1., 1.]), r=np.array([1.5]),
             s=np.ones(1), reference_seconds=np.ones(1),work=np.array([[1.,.5]]))
    # 750 reference node seconds. At most 600 available on the fast
    # host during the release frame. Short jobs must also use slow work.
    raw = np.zeros((750, 16))
    raw[:, 8] = .5
    bound = occupancy(w, raw, 300, .5)
    assert 375 < bound <= 450
    w['ram'][1] = 1.
    with pytest.raises(ValueError):
        occupancy(w, raw, 300, .5)


def test_slow_release_can_cross_onto_faster_supply():
    w = dict(speed=np.ones(1), cpu=np.array([[.01],[1.]]),
             ram=np.ones(1), ssd=np.ones(1), r=np.ones(1), s=np.ones(1),
             reference_seconds=np.ones(1),work=np.ones((1,1)))
    raw = np.zeros((1,16))
    raw[0, 2] = 299.99
    raw[0, 8] = 1.
    # A long-lived request can use the next frame's much faster host.
    assert occupancy(w,raw,600,.5) <= 1.01
