"""Synthetic array checks, no physical engine or exercise of the H7 panel."""
from types import SimpleNamespace
import json

import numpy as np
import pytest

from research.REBUILD192 import after_entry as a


def test_first_risk_denominator_retains_failure_and_enforces_strict_cutoff():
    f = np.zeros((4*a.STEP, 24))
    f[0, 4] = 10000
    np.testing.assert_array_equal(a.risk_steps(f), [0, 1, 2, 3])
    f[a.STEP+1, 4] = 10001
    f[3*a.STEP, 4] = 90000
    np.testing.assert_array_equal(a.risk_steps(f), [0, 1])
    f[1, 4] = 12000
    np.testing.assert_array_equal(a.risk_steps(f), [0])


def test_legal_site_bounds_never_count_installed_sites_or_future_pins():
    x = np.zeros((3, a.M, 4), np.uint8)
    x[:, :, 0] = 1
    x[0, 1, 1] = 1
    x[1, 2, 2] = 1
    x[2, 2, 3] = 1
    s = SimpleNamespace(ram=np.r_[np.ones(a.M, int), a.M, 1, 1, 1],
                        disk=np.r_[np.ones(a.M, int), a.M, 1, 1, 1])
    lower, upper = a.support(s, x, 1, 0, 2)
    np.testing.assert_array_equal(lower, [False, False, False, True])
    np.testing.assert_array_equal(upper, [False, True, False, True])
    np.testing.assert_array_equal(a.support(s, x, 1, 0, 0)[0], upper)


def test_cpu_row_statistic_tracks_all_legal_cells_even_if_total_logit_falls():
    n = 2
    size = a.M*n+1
    b = np.zeros(size)
    c = np.zeros((size, 11))
    d = np.zeros_like(c)
    mask = np.zeros(size, bool)
    mask[[1, 2, -1]] = True
    d[1, 3], d[1, 5] = -3., 1.
    c[1, 3] = 100.
    d[1, 4], c[1, 4] = 1., -1.
    d[0, 3] = -90000.  # unavailable
    logits = np.where(mask, b+(d*c).sum(1), -np.inf)
    lp = logits-np.logaddexp.reduce(logits)
    tr = SimpleNamespace(mask=mask[None], ids=np.array([size-1]), dynamic=d[None])
    p = a.cold_point(0, 0, n, tr, b, c, lp[None], np.array([1., -2.]))
    assert p["sign"]["legal"] == p["sign"]["negative"] == 1
    assert p["sign"]["minimum"] == -2.
    assert p["mass"]["logp"] == pytest.approx(-301.-np.log(2.))
    assert p["if_continue"]["logp"] == pytest.approx(-301.)
    assert p["without_target_cpu"]["p"] == pytest.approx(1./(1.+2.*np.e))
    assert p["components"]["cpu"][0] == -300.
    assert p["components"]["wire"][0] == -1.
    result = a.after_summary([p])
    assert result["decreasing_prefixes"] == 1 and result["legal_candidate_visits"] == 1
    assert json.loads(a.encode(p))["slots"] == [1]


def test_no_legal_row_does_not_imply_a_positive_cpu_increment():
    sign = a.sign_stats([])
    assert sign["minimum"] is None and sign["legal"] == 0
    eps = a.TOL
    sign = a.sign_stats([0., -.4*eps, 10.*eps, -3.*eps])
    assert sign["negative"] == 2 and sign["zero"] == 1 and sign["positive"] == 1
    assert sign["clear_negative"] == 1 and sign["near_zero"] == 2
    d = a.row_mass(np.array([10., 0.]), np.array([False, True]), np.array([True, False]))
    assert d == dict(p=0., logp=None)
    d = a.row_mass(np.array([-1800., 0.]), np.array([True, True]), np.array([True, False]))
    assert d == dict(p=0., logp=-1800.)


def test_nominal_extra_replica_redistributes_full_row_and_preserves_other_work():
    load = np.array([1.5, .7, .8, .3])
    work = np.array([2., .6, .9, 1.5])
    x = np.array([1, 1, 0, 0], dtype=np.uint8)
    result = a.nominal_addition(load, work, x, [2, 3])
    reference = []
    for j in [2, 3]:
        y = x.copy()
        y[j] = 1
        reference.append(np.max(load-work*x/x.sum()+work*y/y.sum()))
    np.testing.assert_allclose(result, reference)
    assert not len(a.nominal_addition(load, work, x, []))
    with pytest.raises(ArithmeticError):
        a.nominal_addition(load, work, x, [1])


def test_missed_and_false_flags_preserved():
    z = dict(t=0, rho=1.2, severe=True, own=1.11, earliest_stop=True, certified=2, log_proves_free=True)
    q = a.confusion([z, {**z, "t":3, "severe":False}, {**z, "rho":1.1}], 1.1)
    assert (q["steps"], q["alerts"]["n"], q["alerts"]["false"], q["missed"]) == (3, 2, 1, 1)
    assert q["earliest_own"] == dict(n=2, hit=1, false=1)


def test_warm_step_reconstructs_delta_but_never_invents_probability():
    n = 2
    x = np.zeros((2, a.M, n), np.uint8)
    x[:, :, 0] = 1
    budget = np.r_[np.ones(a.M, int), a.M, a.M]
    s = SimpleNamespace(n=n, ram=budget, disk=budget, work=np.ones((a.M, n)))
    ids = np.r_[np.arange(0, n*a.M, n), n*a.M]
    rate = np.ones((2, 32, 8))/32.
    load = np.array([[a.M, 0.], [a.M, 0.]])
    tape = dict(offsets=np.array([0, len(ids), 2*len(ids)]), paths=np.tile(ids, 2),
                logp=np.full(len(ids)*2, np.log(.9)), x=x, load=load, rates=rate)
    row = dict(t=1, stage=0, copies=1, first=0, entry=1)
    model = SimpleNamespace(table=np.zeros((2, 513)))
    info, points = a.warm(s, tape, row, np.ones((16, n)), (None, None, model))
    assert info["last_upper"] == pytest.approx(.1)
    assert info["certified"]["legal"] == 1 and info["relaxed"]["zero"] == 1
    assert len(points) == a.M and all("mass" not in p for p in points)
