"""Closed-form rate checks, independent of the event engine."""
import json

import numpy as np
import pytest

from simulation.feasible208 import check


def line():
    routes = np.zeros((3, 3, 10), np.int32)
    for a in range(3):
        for b in range(3):
            if a != b:
                routes[a, b, [a, b+3]] = 1
                start = 6 if b > a else 8
                routes[a, b, start+min(a,b):start+max(a,b)] = 1
    rate = np.array([[1., 1.], [0., 0.], [0., 0.]])
    return dict(work=np.full((4, 3), .01), offset=np.array([0, 2, 4]),
                ram=np.full(3, 4.), ssd=np.full(3, 4.), r=np.ones(4), s=np.ones(4),
                inputs=np.array([2., .1]), data=np.array([.1, 0., 3., 0.]),
                base=rate, demand=rate[None, :, :].copy(), scale=np.ones((1, 3, 2)),
                cpu=np.ones((3, 3)), bw=np.full((3, 10), 1000.),
                nominal_bw=np.full(10, 1000.), routes=routes)


def test_joint_ingress_and_stage_path_contention():
    w = line()
    w['bw'][:, 7] = [.5, 1., 1.5]
    x = np.eye(3)[[2, 2, 1, 2]]
    # Service 0 uses 0->1->2 for input. Service 1 executes its first stage
    # at 1 and then shares link 1->2 with service 0. The window mean is one.
    result = check(w, x, False, True)
    assert result['pressure'] == pytest.approx(5.)
    assert result['link_index'] == result['network_index'] == 7
    assert result['nic_index'] == 5
    assert result['nic_peak'] == pytest.approx(.005)
    assert result['cpu_node'] == 2
    assert result['cpu_peak'] == pytest.approx(.03)
    assert result['dual'] == pytest.approx(5.)
    assert result['overload_certified'] and not result['fits']
    assert result['residual'] < 1.e-8
    json.dumps(result, allow_nan=False)
    with pytest.raises(ValueError, match='whole-service'):
        check(w, x, True)


def test_window_content_jointly_charges_ports_and_cpu():
    w = line()
    w['scale'][0, 0, 0] = 2.
    w['bw'][:, 0] = .5
    x = np.eye(3)[[2, 2, 0, 0]]
    result = check(w, x, True, True)
    assert result['pressure'] == pytest.approx(8.)
    assert result['cpu_peak'] == pytest.approx(.04)
    assert result['nic_index'] == 0 and result['expected_hz'] == 2.
    assert result['mass_hz'] == 3.
    assert result['arcs'] == 2


def test_heterogeneous_whole_and_layered_pressure():
    w = line()
    w['base'][0, 1] = 0.
    w['work'][:2] = [[.1, .9, .1], [.5, .1, .1]]
    w['bw'][:] = 1.e-4  # Unused by the stationary audit.
    x = np.array([[1, 1, 0]]*4)
    whole = check(w, x, True)
    staged = check(w, x, False)
    assert whole['mass_hz'] == pytest.approx(1.014209, abs=1.e-6)
    assert whole['pressure'] == pytest.approx(whole['mass_hz']/(.775/.6 + .775/1.))
    assert staged['pressure'] == pytest.approx(whole['mass_hz']*.1/.775)
    assert whole['arcs'] == 2 and staged['arcs'] == 6
    assert whole['fits'] and staged['fits']


def test_zero_traffic_and_bad_inputs():
    w = line()
    w['base'][:] = 0.
    x = np.ones((4, 3))
    result = check(w, x, False)
    assert result['pressure'] == 0. and result['cpu_node'] is None
    assert result['fits'] and not result['overload_certified']
    w['ram'][1] = .1
    with pytest.raises(ValueError, match='physical budget'):
        check(w, x, True)
    w['ram'][1] = 4.
    w['routes'][0, 1, 0] = 0
    with pytest.raises(ValueError, match='physical route'):
        check(w, x, True)
