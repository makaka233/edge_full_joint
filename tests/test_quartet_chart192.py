from research.REBUILD192.quartet_chart import metrics, rolling

import numpy as np
import pytest


def test_complete_windows():
    x = np.arange(201)
    a = rolling(x)
    assert len(a)==74 and a[0]==sum(range(128)) and a[-1]==sum(x[-128:])


def test_extremes_and_weighting():
    good = dict(total=1.,requests=2,delay=.5,area_return=-1.,backlog=10000,p99=1.,elapsed_physical=87300.)
    bad = dict(total=1000.,requests=1,delay=1000.,area_return=-1000.,backlog=10001,p99=1000.,elapsed_physical=87301.)
    rows=[bad]+[good]*128
    r=metrics(rows)
    np.testing.assert_allclose(r["weighted_delay"],[1127/255,.5])
    np.testing.assert_allclose(r["mean_reward"],[-1127/128,-1.])
    np.testing.assert_allclose(r["share"],[1000/1127,0.])
    np.testing.assert_array_equal(r["count"],[1,0])
    with pytest.raises((ValueError,AssertionError,ArithmeticError,RuntimeError)):
        metrics([dict(bad,area_return=-1.)]+[good]*128)
