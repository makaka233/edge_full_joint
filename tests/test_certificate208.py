"""Analytic and failure-case tests without historical results or native binaries."""
import numpy as np
import pytest

from simulation.certificate208 import clocks, limits
from simulation.review207 import occupancy


def trace():
    rows = np.zeros((2, 16))
    # A short request overtakes the first. Both finish after the window.
    rows[:, :9] = [
        [1, 0, 299.99, .01, .01, .08, .00, 300.09, .09],
        [0, 0, 299.80, .02, .01, .24, .05, 300.12, .26],
    ]
    return rows


def test_delay_uses_all_completions_including_drain():
    ordered, delay, error = clocks(trace(), 300)
    np.testing.assert_array_equal(ordered[:, 0], [0, 1])
    np.testing.assert_allclose(delay, [.32, .10])
    assert error < 1e-12


@pytest.mark.parametrize('column,value', [(0, 0), (2, 300), (6, .01), (7, np.nan), (8, .2)])
def test_clock_rejects_corruption(column, value):
    rows = trace()
    rows[0, column] = value
    with pytest.raises(ValueError):
        clocks(rows, 300)


def test_occupancy_exact_on_uniform_uncontended_fleet():
    w = dict(speed=np.ones(2), cpu=np.ones((1, 2)), work=np.ones((1, 2)),
             ram=np.ones(2), ssd=np.ones(2), s=np.ones(1), r=np.ones(1),
             reference_seconds=np.ones(1))
    raw = trace()
    # On this fleet the CPU term has no speed-surplus debit and the cutoff
    # is inactive. Extra wire and any extra contention only increase T.
    for alpha in (0., .95):
        bound = occupancy(w, raw, 300, alpha)
        assert bound == pytest.approx(raw[:, 8].sum())
        assert bound <= (raw[:, 7]-raw[:, 2]-alpha*(raw[:, 4]+raw[:, 6])).sum()
    w['work'][0, 1] = 2.
    with pytest.raises(ValueError, match='intrinsic work'):
        occupancy(w, raw, 300, 0.)


def test_pooled_bound_and_simultaneous_relative_absolute_tests():
    # One common alpha is used after summing the systems. Neither the
    # 15-percent nor the 30-ms requirement may override the stricter one.
    result = limits({0.: .57, .9: .55}, 2, 330., 340.)
    assert result['best_bound_ms'] == pytest.approx(275/(1-.9*.15))
    assert result['caps_ms']['whole_social'] == pytest.approx(264.)
    assert result['caps_ms']['colocate_social'] == pytest.approx(289.)
    assert result['incompatible']
    assert limits({0.: .1}, 1, 500., 180.)['caps_ms']['colocate_social'] == 150.
    assert not limits({0.: .1}, 1, 500., 500.)['incompatible']
