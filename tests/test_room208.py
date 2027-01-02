"""Analytic tests of conditional opportunity bounds, using only in-memory fixtures."""
import json

import numpy as np
import pytest

from simulation.room208 import ALPHAS, aggregate, analyze


def world(work):
    count = len(work)
    routes = np.zeros((2, 2, 6), np.int32)
    routes[0, 1, [0, 3, 4]] = routes[1, 0, [1, 2, 5]] = 1
    return dict(work=np.array(work), offset=np.array([0, count]),
                r=np.ones(count), s=np.ones(count), ram=np.full(2, 2.), ssd=np.full(2, 2.),
                routes=routes, prop=np.array([[0., .1], [.1, 0.]]),
                inputs=np.array([1.]), data=np.array([.5]*(count-1)+[0.]),
                cpu=np.ones((3, 2)), bw=np.full((3, 6), 10.))


def trace(size, cpu, middle, floor):
    t = np.zeros((len(size), 16))
    t[:, 0] = np.arange(len(t))
    t[:, 3] = .01
    t[:, 5] = cpu
    t[:, 6] = middle
    t[:, 7] = t[:, 3:7].sum(1)
    t[:, 8] = .01+np.asarray(floor)
    t[:, 15] = size
    return t


def test_heterogeneous_compute_excess_and_wire_have_different_minimizers():
    w = world([[.1, 1.], [.9, .1]])
    t = trace([1.], .2, .14, .2)
    r = analyze(w, t, end=300)
    # Separate fastest stages cost .2. Co-location adds .8 nominally.
    assert r['stage_cpu_floor_ms'] == pytest.approx(200.)
    assert r['nominal_solo_saving_ms'] == pytest.approx(800.)
    assert r['solo_saving_interval_ms'] == pytest.approx([680., 920.])
    # Wire alone can be zero. The coupled minimum uses a remote second
    # stage and pays .1 propagation plus .8*.5/10 transmission.
    assert r['stage_wire_floor_ms'] == 0.
    assert r['stage_path_floor_ms'] == pytest.approx(350.)
    assert r['whole_path_floor_ms'] == pytest.approx(890.)
    assert r['lower_ms'] == pytest.approx(350.)
    json.dumps(r, allow_nan=False)


def test_whole_requires_joint_fit_and_pays_actual_ingress_volume():
    w = world([[.1, 1.], [.9, .1]])
    w['ram'][0] = 1.
    t = trace([1.], .2, .14, .2)
    r = analyze(w, t)
    assert r['whole_wire_floor_ms'] == pytest.approx(200.)
    assert r['whole_path_floor_ms'] == pytest.approx(1000*(.01+.2+.85*.9+.2))
    w['ssd'][1] = 1.
    r = analyze(w, t)
    assert r['missing_whole_services'] == [0]
    assert r['whole_path_floor_ms'] is None and r['stage_path_floor_ms'] == pytest.approx(350.)


def test_chords_respect_switch_of_optimal_route_within_one_bin():
    w = world([[.1, 1.], [.9, .1]])
    w['prop'] *= 5
    x = np.array([.5, 1., 1.5])
    t = trace(x, x*.2, .5+.04*x, .2*x)
    coarse = analyze(w, t, bins=1)
    exact = analyze(w, t, bins=2)
    optimum = .01 + .2*x + np.minimum(.68*x, .5+.04*x)
    assert coarse['stage_path_floor_ms'] < exact['stage_path_floor_ms']
    assert exact['stage_path_floor_ms'] == pytest.approx(optimum.mean()*1000)


def test_shared_cpu_lower_bound_enforces_supply_without_assuming_candidate_drain():
    w = world([[.1, .3]])
    t = trace(np.ones(10), 1., 0., .1)
    result = analyze(w, t, end=.5)
    # Price 2 on the faster host adds one second, debit is .5+.22.
    assert result['stage_path_floor_ms'] == pytest.approx(110.)
    assert result['shared_cpu']['floor_ms'] == pytest.approx(138.)
    assert result['lower_ms'] == pytest.approx(138.)
    t[:, 5] += 10.
    t[:, 7] += 10.
    assert analyze(w, t, end=.5)['lower_ms'] == pytest.approx(result['lower_ms'])
    t[0, 8] = .15
    with pytest.raises(ValueError, match='offline floor'):
        analyze(w, t, end=.5)


def test_900_second_peaks_and_conditional_bound_use_only_executed_supply():
    w = world([[.1, 1.], [.9, .1]])
    w['cpu'] = np.array([[.5, 1.]]*3+[[1., 1.]])
    w['bw'] = np.array([[5.]*6]*3+[[10.]*6])
    t = trace([1.], .285, .18, .2)
    original = t.copy()
    result = analyze(w, t, end=900)
    # Day minima .1,.1 and saved .2 force eps0+eps1=2. In the window
    # minima are .2,.1. The minimum is at eps=(.85,1.15), giving .285.
    assert result['all_frame_cpu_floor_ms'] == pytest.approx(200.)
    assert result['stage_cpu_floor_ms'] == pytest.approx(285.)
    for a in ALPHAS:
        assert result['stage_j_minus_alpha_w_ms'][str(a)] == pytest.approx(295+180*(1-a))
    np.testing.assert_array_equal(t, original)


def test_alpha_can_change_cheapest_path():
    w = world([[.1, 1.], [.9, .1]])
    w['prop'] *= 10.
    t = trace([1.], .2, 1.04, .2)
    result = analyze(w, t)
    for a in ALPHAS:
        expected = 210.+min(680., 1040.*(1.-a))
        assert result['stage_j_minus_alpha_w_ms'][str(a)] == pytest.approx(expected)


def test_aggregate_uses_one_common_alpha_and_never_rescales_shared_guard():
    def report(q, wire):
        return dict(q=q, shared_cpu={'floor_ms':260.},
                    stage_j_minus_alpha_w_ms={str(a):200.+wire*(1.-a) for a in ALPHAS})
    result = aggregate([report(1,200.), report(3,0.)])
    # Peak of the pooled inequality is lower than a mean of individual peaks.
    assert result['q'] == 4 and result['best_alpha'] == 0.
    assert result['best_bound_ms'] == pytest.approx(250.)
    assert result['conditional_bounds_ms']['1.0'] == pytest.approx(200./.85)
    assert result['lower_ms'] == pytest.approx(260.)
    with pytest.raises(ValueError):
        aggregate([])
