"""No archived weights, engine, or simulation required."""
import numpy as np
import pytest

from research.REBUILD192 import prefix_components as pc


def test_signed_cpu_wire_and_fixed_terms():
    b = np.array([1., 4.])
    c = np.ones((2, 11))
    d = np.zeros((2, 2, 11))
    d[:, 0, :3] = [1., 3., 2.]
    d[:, 1, :3] = [1., 4., 2.]
    d[0, 0, 3:7] = [2., 1., 4., 1.]
    d[1, 1, 3:7] = [2., -1., 4., -1.]
    d[:, :, 7:] = d[:, :, 3:7]
    # Original CPU and wire differences are -12 and -4. The swapped
    # prefix changes only CPU, to +12. The two log normalizers differ.
    lp = np.array([[-7., -19.], [-50., -38.]])
    terms, err = pc.scores(b, c, d, lp)
    assert err == 0
    for term, expected in (("fixed", [4., 4.]), ("cpu", [-12., 12.]), ("wire", [-4., -4.])):
        np.testing.assert_array_equal(terms[term], expected)
    with pytest.raises(ValueError):
        pc.scores(b, c, d, lp+[0., 1.e-4])
    d[1, 1, 1] += .5
    with pytest.raises(AssertionError):
        pc.scores(b, c, d, lp)


def test_regret_sign_pooling_and_component_sum():
    score = dict(full=np.array([2000., -2000.]), cpu=np.array([2000., -2000.]),
                 fixed=np.zeros(2), base=np.zeros(2), counts=np.zeros(2), wire=np.zeros(2))
    g = dict(total=np.array([2., -4.]), cpu=np.array([3., -2.]), wire=np.array([-1., -2.]),
             radio=np.zeros(2), startup=np.zeros(2))
    result = pc.counterfactual(score, g)
    np.testing.assert_array_equal(result["full"]["regret_s"], 0.)
    np.testing.assert_array_equal(result["without_cpu"]["regret_increase_s"], [1., 2.])
    assert result["pooled"]["regret_increase_s"].mean() == pytest.approx(1.5)
    score["cpu"] *= -1
    score["full"] *= -1
    harm = pc.counterfactual(score, g)
    assert harm["without_cpu"]["regret_increase_s"].mean() == pytest.approx(-1.5)
    g["startup"][0] = 1
    with pytest.raises(AssertionError):
        pc.counterfactual(score, g)


def test_cluster_resampling_keeps_paired_contexts_and_site_weights():
    cluster = pc.Cluster([36, 36, 37])
    values = np.array([[1., 2.], [3., 4.], [-8., -8.]])
    n = np.array([[2], [2], [1]])
    a = cluster.average(values, n, sensitivity=True)
    assert a["mean"] == pytest.approx(.4)
    assert a["leave_one_site_out"] == {36: -8., 37: 2.5}
    np.testing.assert_array_equal(a["paired_95"], [-8., 2.5])
    assert cluster.average(values, 0)["mean"] is None
    assert pc.Cluster([36]).average(values[:1], 1)["paired_95"] is None
    agree = pc.alignment(cluster, np.ones_like(values), values, n)
    assert agree["same"] == 4 and agree["opposite"] == 2


def test_lookup_endpoints_and_nonfinite_odds():
    table = np.arange(513, dtype=float)
    np.testing.assert_allclose(pc.lookup(table, np.array([0., 1., 3., 1.e22])), [0., 256., 384., 512.])
    with pytest.raises(ValueError):
        pc.scores(np.zeros(2), np.zeros((2, 11)), np.zeros((2, 2, 11)), np.full((2, 2), -np.inf))
