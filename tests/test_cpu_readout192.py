"""Small algebra/ledger fixtures. Never enter a world, read a checkpoint or train."""
from types import SimpleNamespace

import numpy as np
import pytest

from research.REBUILD192 import cpu_readout as cr
from training.agent192 import contextual, work_readout


def test_transform_before_interpolation_and_positive_hinges():
    coef = np.zeros((2, 32))
    coef[0, :2] = [-2., 8.]
    coef[1, 0] = 7.
    f = np.maximum(0., -2*cr.GRID+8*np.maximum(0., cr.GRID-1/32))
    old = work_readout(np.array([f, 7*cr.GRID]))
    a = old.copy()
    grids = cr.tables(SimpleNamespace(coef=coef, table=old))
    np.testing.assert_array_equal(a, old)
    np.testing.assert_array_equal(grids["H7"], a[0])
    np.testing.assert_array_equal(grids["F"], f)
    np.testing.assert_array_equal(grids["Y"], np.expm1(f))
    u = np.array([[0., .5], [0., 256.5/512.]])
    totals, diff = cr.values(u/(1.-u), grids["Y"])
    np.testing.assert_allclose(totals[1], grids["Y"][256:258].mean(), atol=1.e-12)
    assert diff[1] > np.expm1(f[256:258].mean())-np.expm1(f[256])


def test_signed_mean_then_asinh_then_center_and_wire_unchanged():
    n = 3
    ok = np.zeros(cr.M*n+1, bool)
    ok[[0, 1, 3, 4, 5, -1]] = True
    before = np.zeros((len(ok), 5))
    before[3:6, 0] = .25
    before[0, 4] = 2.
    original = contextual(before, ok, n)
    raw = np.zeros((32, cr.M, n))
    raw[:16, 0, :] = [0., -4., 9.]
    raw[16:, 0, :] = [0., 2., 9.]
    raw[:, 1] = [2., 0., 4.]
    v = cr.feature("Y", raw.mean(0))
    assert abs(v[0, 1]-np.arcsinh(raw[:, 0, 1]).mean()) > .1
    d = cr.replace_cpu(original, ok, v)
    np.testing.assert_allclose(d[0:2, 5], -np.arcsinh(1.)/2)
    np.testing.assert_allclose(d[0:2, 3], np.arcsinh([1., -1.])/2)
    np.testing.assert_array_equal(d[:3, 7:10:2], 0.)
    np.testing.assert_array_equal(d[3:6, 7:10:2], d[3:6, 3:6:2])
    np.testing.assert_array_equal(d[:, cr.ae.WIRE], original[:, cr.ae.WIRE])
    np.testing.assert_array_equal(d[:, :3], original[:, :3])
    np.testing.assert_array_equal(d[6:], 0.)
    before[:-1, 3] = np.arcsinh(40*np.where(ok[:-1], v.ravel(), 0.))
    np.testing.assert_allclose(d, contextual(before, ok, n), atol=1.e-14)


def test_redistribution_in_scenario_space_before_transform():
    w = np.ones((cr.M, 2))
    cap = np.array([1., 3.])
    a = np.array([.5, 4.] * 16)
    table = np.expm1(4*cr.GRID)
    mix = cr.Mixture(w, cap, table, np.broadcast_to(a[:, None], (32, 8)))
    mix.add(0, 0)
    x = np.stack((a, np.zeros_like(a)), axis=1)
    after = np.stack((a/2., a/6.), axis=1)
    y = lambda z: np.interp(z/(1+z), cr.GRID, table)
    expected = (y(after)-y(x)).sum(1)
    v = cr.feature("Y", mix.delta())[0, 1]
    np.testing.assert_allclose(v, np.arcsinh(expected.mean()))
    assert abs(v-np.arcsinh(expected).mean()) > .01
    assert abs(v-np.arcsinh(40*expected.mean())) > 1.


def test_competition_changes_mass_with_static_target_and_stop_or_blocked():
    n = 2
    b = np.zeros(cr.M*n+1)
    ok = np.zeros_like(b, bool)
    ok[[1, 2, -1]] = True
    trace = SimpleNamespace(ids=[len(b)-1], mask=[ok])
    d = np.zeros((len(ok), 11))
    c = np.ones_like(d)

    def snap(raw):
        return cr.snapshot(0, 0, trace, b, c, raw, raw, cr.replace_cpu(d, ok, raw))

    delta = np.zeros((cr.M, n))
    old = snap(delta)
    delta[1, 0] = np.log(2.)
    q = snap(delta)
    ratio = cr.compare_points(old, q)
    assert ratio["target_log_sum_change"] == 0
    np.testing.assert_allclose(ratio["log_p_change"], np.log(3./4))
    np.testing.assert_allclose(q["p_stop"], .25)
    np.testing.assert_allclose(q["if_continue"]["p"], 1./3)
    ok[:-1] = False
    a = snap(delta)
    assert a["mass"] == {"p":0., "logp":None} and a["p_stop"] == 1 and a["if_continue"] is None
    assert cr.compare_points(a, a) is None
    cr.ae.encode(a)


def test_top_pair_can_hide_two_bad_first_steps_and_global_reversals():
    adds = [(), (1,), (2,), (1, 2)]
    pred = np.array([0., 3., 2., -3.])
    cpu = np.array([10., 8., 12., 1.])
    stable = np.array([False, False, False, True])
    out = cr.compare_actions(adds, pred, cpu, cpu+.1, stable)
    assert out["changed"]["vs_base"]["n"] == 3
    assert out["changed"]["vs_base"]["missed"] == 1
    assert out["changed"]["vs_base"]["stable_given_lower"] == 1
    assert out["selected"][0]["cpu_rank"] == 1
    assert out["all"]["discordant"] == 2 and out["all"]["spearman"] < 1
    assert [a["remaining"] for a in out["cpu_best"][0]["paths"]] == [-6., -5.]
    assert out["second_edges"]["n"] == 2
    tie = cr.compare_actions(adds, np.zeros(4), cpu, cpu+.1, stable)
    assert tie["selected_stable_rate"] == .25 and tie["all"]["spearman"] is None
    assert tie["changed"]["vs_base"]["stable_given_lower"] is None
    cr.ae.encode(tie)


def test_branch_completion_area_subtracts_prior_exposure_once():
    prefix = np.zeros((1, 24))
    prefix[0, [3, 8, 23]] = [3., 1., 1.]
    f = np.zeros((1, 1, 24))
    f[0, 0, [0, 1, 3, 4, 8, 19]] = [2., 3., 6., 10000., 5., 2700.]
    history = np.array([[[2]]])
    row = dict(requests=3, cpu_wire_radio=[2., 0., 0.], total=9., hash=1)
    records = [dict(requests=2, cpu=2., cost=3., peak=10000, extra=900, stable=True, row=row)]
    _, _, ok, err = cr.verify_ledger(records, f, history, prefix, 2.)
    assert ok.all() and err == 0
    with pytest.raises(ArithmeticError, match="CPU area"):
        cr.verify_ledger(records, f, history, prefix, 1.)
