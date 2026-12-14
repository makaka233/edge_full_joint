"""Pure algebra on archived counts, no native engine or model updates."""
import numpy as np
import pytest

from comparison.environment_math import (CPU, EPS, H, RESULTS, WORK, Envelope,
                                         changes, rates_and_memory, tables, transition)
from comparison.physical import flow_bound, initial
from simulation.reward import legal


@pytest.fixture(scope='module')
def fixed():
    # Six nodes lost 8 GiB each under ENV_SPEC01. Remove one redundant
    # copy at each only in this algebra fixture, preserving all 28 stages.
    x = np.load(RESULTS/'ENV_REVIEW_20261214/run01/controls.npz')['d03'].copy()
    assert not legal(x)
    x[[0,10,2,7,8,3], [2,4,8,18,25,28]] = False
    assert legal(x)
    return x


def test_homogeneous_fluid_and_reference(fixed):
    t = tables()
    e = Envelope(fixed, t)
    rates = np.load(RESULTS/'D04/run01/closed_counts.npz')['7401'][0]/H
    normal, half = e.evaluate(rates), e.evaluate(rates/2)
    for key in ('cpu','joint','radio'):
        assert abs(normal[key]-2*half[key]) < EPS
    assert normal['joint'] == pytest.approx(flow_bound(fixed.astype('uint8'), rates, t))
    assert 0 < half['solo_balanced_ms'] <= normal['solo_balanced_ms']+EPS
    assert 0 < half['wire_factor'] <= normal['wire_factor']+EPS
    assert 0 <= normal['max_residual'] < EPS


def test_one_oversubscribed_stage():
    cold = RESULTS/'LEGACY_DST01/run01'
    a = np.load(cold/'arrivals-1.npy')
    # Preserve the overloaded stage's exact host while fitting today's RAM.
    x = initial(41).astype(bool)
    assert legal(x)
    np.testing.assert_array_equal(x[12], np.load(cold/'proposal-1.npz')['layout'][12])
    q = np.bincount(10*a['src']+a['svc'], minlength=320).reshape(32,10)
    row = Envelope(x,tables()).evaluate(q/30)
    floor = q[:,4].sum()*WORK[12]/(30*CPU[x[12]].sum())
    assert row['joint']+EPS >= row['cpu'] >= floor-EPS > 1
    assert row['wire_factor'] is None and row['solo_balanced_ms'] is None


def test_no_motion_no_fee(fixed):
    data = transition(fixed,fixed)
    assert data['switch_fee'] == data['blocked_nodes'] == data['disjoint'] == 0
    assert all(v == 0 for v in data['delay_threshold_ms'].values())


def test_first_refresh_and_variance():
    m = rates_and_memory()
    assert m['joint_wait_hours'] == pytest.approx(1/(1/72+1/96+1/60))
    assert m['lags'][0]['correlation'] == pytest.approx(1)
    assert m['lags'][1]['correlation'] > m['lags'][1]['unchanged']


def test_switch_lower_bound_ignores_fully_infeasible_periods():
    low, high = dict(joint=.9), dict(joint=1.1)
    r = changes(dict(a=[low, low, high, high], b=[high, low, high, low]))
    assert r == dict(no_member=1, all_members=1, best_one_misses=2, changes_lower=1)
