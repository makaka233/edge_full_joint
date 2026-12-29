"""Small audit cases only, using no training data or held-out H3 systems."""
import numpy as np
import pytest
import torch

from simulation.catalog192 import draw, provision
from simulation.world192 import STEP
from training.agent192 import ContextActor, Forecast, Response
from training.crossed192 import aggregate, diagnostics, experiment, traffic


def synthetic(delay, requests):
    a = np.broadcast_to(requests, delay.shape).copy()
    z = np.zeros_like(delay)
    return diagnostics(delay*a, a, z, z)


def test_decomposition_and_signed_moments():
    y = np.array([[1., 3.], [5., 7.]])
    r = synthetic(y, [1, 3])
    assert r["request_weighted"]["mean_s"] == pytest.approx(4.5)
    assert r["request_weighted"]["effects_s2"] == pytest.approx(
        dict(deployment=4., traffic_and_dispatch=.75, interaction=0.))
    assert r["equal_grid"]["total_s2"] == pytest.approx(5.)
    z = synthetic(np.array([[3., 1.], [1., 3.]]), [1, 1])
    assert z["equal_grid"]["effects_s2"]["interaction"] == pytest.approx(1.)
    assert z["equal_grid_moments_s2"] == pytest.approx(
        dict(deployment=-2., traffic_and_dispatch=-2., interaction=4.))
    flat = synthetic(np.ones((2, 2)), [1, 1])
    assert flat["equal_grid"]["fractions"] is None
    assert flat["indices"]["nominated"] == 0


def test_request_weighted_nomination_and_hindsight_gap():
    # Row 1 wins the unweighted selection mean. Row 0 wins all-request selection.
    y = np.array([[1., 9., 9., 9.], [3., 3., 1., 6.], [5., 4., 8., 1.], [8., 7., 6., 5.]])
    r = synthetic(y, [10, 1, 2, 1])
    assert r["indices"]["nominated"] == 0 and r["indices"]["hindsight_fixed"] == 1
    np.testing.assert_array_equal(r["indices"]["hindsight_per_stream"], [1, 2])
    assert r["held"]["all_draws"]["requests"] == 12
    assert r["held"]["nominated"]["delay_s"] == 9.
    assert r["held_gap_to_fixed_s"] == pytest.approx(9 - 8/3)
    assert r["held_gap_to_per_stream_s"] == pytest.approx(8.)
    assert r["held_gain"] < 0
    alternate = y.copy()
    alternate[:, 2:] = y[::-1, 2:]
    assert synthetic(alternate, [10, 1, 2, 1])["indices"]["nominated"] == 0
    result = aggregate([r, r])
    assert result["all"]["cases"] == 32 and result["systems"] == 2
    assert result["held_weighted_gain"]["value"] == pytest.approx(r["held_gain"])


def test_unpaired_grid_and_instability():
    y = np.ones((2, 2))
    with pytest.raises(ValueError, match="unpaired"):
        diagnostics(y, np.array([[2, 3], [2, 4]]), y, y)
    stats = diagnostics(y, y, np.array([[10000, 10001], [0, 1]]),
                        np.array([[900, 0], [901, 12]]))
    assert stats["all"]["cases"] == 4
    assert stats["all"]["severe"] == 1 and stats["all"]["unstable"] == 2
    assert stats["held"]["nominated"]["severe"] == 1


def test_small_physical_crossing():
    i = 192095
    s = provision(draw("audit", i))
    old_threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(192095)
            resp = Response()
            resp.extend = True
            model = (ContextActor().eval(), Forecast().eval(), resp, False, None)
        record, t = experiment(i, model, n=2)
    finally:
        torch.set_num_threads(old_threads)
    assert len(record["rows"]) == len(record["streams"]) == 2
    np.testing.assert_array_equal(t["caps"], s.exogenous(STEP)[1])
    for j in range(2):
        new, cdf = traffic(s, j)
        assert new.sources is s.sources and new.work is s.work and new.route is s.route
        assert new.index == record["streams"][j]["index"]
        np.testing.assert_array_equal(cdf, t["cdf"][j])
        np.testing.assert_array_equal(t["frames"][:,j,:,0].sum(1), t["history"][j].sum())
    assert not np.array_equal(t["history"][0], t["history"][1])
    np.testing.assert_array_equal(t["hist"].sum(-1), t["frames"][...,1].sum(-1))
    np.testing.assert_allclose(t["exposure"].sum(-1), t["frames"][:,:,-1,20], rtol=1e-8)
    np.testing.assert_array_equal(t["frames"][:,:,-1,23], 0)
    assert record["stats"]["all"]["cases"] == 4
    assert max(d["replay_error"] for d in record["actions"]) <= 1e-7
