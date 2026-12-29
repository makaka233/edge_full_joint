"""CPU ratio diagnostics on synthetic arrays. No native engine."""
import numpy as np

from research.REBUILD192.cold_load_check import ideal_cpu, summary


def test_units_and_independent_changes():
    x = np.ones((1, 22, 2), dtype=np.uint8)
    x[0, 1, 1] = 0
    work = np.ones((22, 2))
    work[:2] = [[4., 8.], [2., 3.]]
    rates = np.zeros((1, 32, 8))
    rates[0, :2, 0] = [.25, .75]
    h = np.zeros((1, 8, 32, 8), dtype=np.int32)
    h[0, 0, 4, 0] = 14400
    c = np.full((1, 8, 2), 4.)
    c[0, :2] = [[2., 8.], [6., 2.]]
    _, pred, by_frame, ratios = ideal_cpu(x, work, rates, h, c)
    np.testing.assert_array_equal(pred, [[4., 4.]])
    np.testing.assert_array_equal(by_frame[0, 0], [64., 64.])
    np.testing.assert_array_equal(by_frame[0, 1:], 0.)
    for key, expected in (("point", [2., .5]), ("actual_counts", [4., 1.]),
                          ("avg_supply", [1., 4/4.25]), ("both", [2., 8/4.25]),
                          ("worst_supply", [2., 2.]), ("max_frame", [32., 8.])):
        np.testing.assert_allclose(ratios[key][0], expected)


def test_zero_denominator_and_non_cpu_first():
    assert summary([])["relative_l1"] == {}
    row = dict(arrivals=90, total=10., cpu=1., wire=9., startup=0., radio=0.,
               point_max_error=0., l1_denominator=0., first=True, dominant="wire")
    events = summary([row])["first_over_10000"]
    assert events["events"] == events["wire"] == 1
    assert events["cpu"] == 0 and not events["cpu_median"]
