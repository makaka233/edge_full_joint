"""Synthetic admission-prefix tests, with no simulator or physical ledger reads."""
from itertools import combinations
from types import SimpleNamespace

import numpy as np
import pytest

from research.REBUILD192 import availability_audit as audit


def test_uniform_service_equals_exhaustive_subsets():
    def best(values):
        return max((k*min(group) for k in range(1, len(values)+1)
                    for group in combinations(values, k)), default=0.)
    for values in ([7.], [9., 1., 1.], [6., 6., 5., 4., 0.], [0., 0., 0.], [1., 3., 2., 4.]):
        v = np.array(values)
        b, full, reduced = audit.nominal(v)
        assert b == max(v) and full == best(values)
        assert reduced == best(np.delete(v, np.argmax(v)))
        assert b <= full <= v.sum()


def test_signal_boundaries_and_nominal_supply_differs_from_sum():
    # Demand 10, then removal of the best host from [6,5,4,3] leaves [5,4,3].
    # Its sum is 12 but uniform S can sustain at most 9.
    table = np.array([[11., 6., 5., 4.], [6., 5., 4., 3.], [0., 5., 4., 3.], [0., 0., 0., 3.]])
    v = audit.timeline(table, 10.)
    assert v["warning"].tolist() == [False, True, False, False]
    assert v["short"].tolist() == [False, False, True, True]
    assert v["sum_short"].tolist() == [False, False, False, True]
    assert not audit.timeline(np.array([[10., 1.]]), 10.)["warning"][0]
    assert not audit.timeline(np.zeros((1, 2)), 0.)["short"][0]
    assert not audit.timeline(np.array([[5., 5.]]), 10.+1.e-10)["short"][0]


def test_cpu_matches_observed_frames_only():
    s = audit.provision(audit.draw("audit", 892))
    _, caps = s.exogenous(96)
    actual = audit.opening_cpu(s, 12)
    np.testing.assert_allclose(actual, caps[::8, :s.n], rtol=1.e-13)
    np.testing.assert_allclose(actual[:4], audit.opening_cpu(s, 4), rtol=1.e-13)


def test_all_prefix_stages_against_incremental_enumeration():
    rng = np.random.default_rng(932)
    M = audit.M
    n = 9
    # Produce valid synthetic paths in which each location has capacity for four rows.
    s = SimpleNamespace(n=n, ram=np.r_[np.ones(M, int), np.full(n, 4)],
                        disk=np.r_[np.ones(M, int), np.full(n, 5)], work=rng.uniform(.5, 3., (M, n)))
    for _ in range(9):
        stages = np.r_[np.arange(M), np.arange(14)]
        places = np.tile(np.arange(n), 4)
        seq = stages*n+places
        assert len(seq) == len(set(seq))
        seq = rng.permutation(seq)
        cap = rng.uniform(1., 4., n)
        demand = rng.uniform(1., 9., 8)
        record, alarms = audit.scan(s, seq, demand, cap)
        occupied = np.zeros((M, n), bool)
        expected = {key: np.full(M, -1) for key in audit.SIGNALS}
        warning_counts = np.zeros(M)
        for k, action in enumerate(seq):
            open_rows = np.flatnonzero(~occupied.any(1))
            avail = occupied.sum(0) < 4
            chosen = action//n
            for i in open_rows:
                hosts = sorted((cap/s.work[i])[avail], reverse=True)
                best = hosts[0]
                total = sum(hosts)
                full = max((j+1)*v for j, v in enumerate(hosts))
                without = max((j*v for j, v in enumerate(hosts)), default=0.)
                q = demand[audit.BUS[i]]*(1.-audit.RTOL)-audit.ATOL
                active = dict(single=best < q <= total, sum_warning=best < q <= total and total-best < q,
                              sum_short=total < q, warning=best < q <= full and without < q, short=full < q)
                for key, flag in active.items():
                    if flag and expected[key][i] < 0:
                        expected[key][i] = k
                warning_counts[i] += int(active["warning"])
                if i == chosen:
                    assert record["first"][i] == k
                    assert record["pre_F"][i] == full and record["pre_G"][i] == without
            occupied.flat[action] = True
        for key, trace in expected.items():
            np.testing.assert_array_equal(record[key], trace)
        np.testing.assert_array_equal(record["warning_prefix_count"], warning_counts)
        assert len(alarms) == (expected["warning"] >= 0).sum()


def test_suffix_cannot_change_earlier_warning():
    m, n = audit.M, 4
    s = SimpleNamespace(n=n, ram=np.r_[np.ones(m, int), np.array([1, 1, 1, 20])],
                        disk=np.r_[np.ones(m, int), np.full(n, 22)], work=np.ones((m, n)))
    cap = np.array([11., 6., 5., 4.])
    d = np.full(8, 10.)
    seq = np.r_[n, 2*n+1, 2, np.arange(3, m)*n+3]
    altered = seq.copy()
    altered[[1, 2]] = altered[[2, 1]]
    a, alerts = audit.scan(s, seq, d, cap)
    b, other = audit.scan(s, altered, d, cap)
    x, y = [next(z for z in rows if z["stage"] == 0) for rows in (alerts, other)]
    for k in ("prefix", "stage", "sites_upper", "F", "G", "previous"):
        assert x[k] == y[k]
    assert x["prefix"] == 1 and x["lead_to_short"] == 1 and y["lead_to_short"] is None
    assert a["short"][0] == 2 and b["short"][0] == -1


def test_outcomes_distinguish_alarm_wrong_row_and_missed_cpu():
    n = 2
    s = SimpleNamespace(n=n, edges=1, work=np.ones((22, n)))
    x = np.zeros((1, 22, n), int)
    x[:, :, 1] = 1
    x[0, 0] = [1, 0]
    data = dict(x=x, history=np.ones((8, 32, 8)), exposure=np.ones((1, 36)), measured=np.ones((1, 3)),
                load=np.ones((1, 3)), offered=np.ones((1, 3, 35)), count=np.array([23]))
    data["exposure"][0, 0] = 5.
    scan = dict(first=np.arange(22), d=np.ones(22), pre_b=np.full(22, 2.), pre_F=np.full(22, 2.))
    missed = audit.outcome(s, data, 0, scan, [])
    assert missed["stage"] == 0 and not missed["warned"] and not missed["matched"]
    wrong = audit.outcome(s, data, 0, scan, [dict(stage=1)])
    assert wrong["warned"] and not wrong["matched"]
    data["exposure"][0, 2] = 10.
    assert audit.outcome(s, data, 0, scan, [])["reason"] == "not_cpu"


def test_frame_reentry_and_preserved_negative_denominator():
    f = np.zeros((16, 24))
    f[[0, 2, 7, 8, 9, 15], 4] = 10001
    assert audit.starts(f) == [(0, 0), (2, 2), (7, 9), (15, 15)]
    rows = [dict(episode="a", t=i, entry=entry, peak=10001 if high else 1,
                 before_first=i == 0, matched=False, warned=flag, severe=high, area=1., requests=2,
                 uncovered_prefix_count=11, signals={k: int(flag) for k in audit.SIGNALS}, alarms=[],
                 outcome=dict(reason="not_cpu")) for i, (entry, high, flag) in enumerate([
                     (0, True, False), (10001, True, True), (10000, False, True), (400, True, False)])]
    result = audit.summarize(rows, [])
    assert result["steps"] == 4 and result["hot"]["steps"] == 3
    hot = result["hot_entered_at_most_10000"]
    assert hot["steps"] == 2 and hot["severe"] == 1
    assert hot["signals"]["warning"]["missed"] == hot["signals"]["warning"]["false_positive"] == 1


def test_undefined_first_index_is_not_stage_zero_and_cannot_hide_other_drift():
    label = dict(resource="cpu", stage=0, detail={"stage_share": None}, resource_id=20, area=3.)
    observed = dict(resource="cpu", stage=None, reason="no_current_cpu_contributor", node=20)
    assert audit.check_label(label, observed, 3.)
    with pytest.raises(ValueError):
        audit.check_label(label, dict(observed, stage=0), 3.)
    with pytest.raises(ValueError):
        audit.check_label(label, observed, 4.)
    with pytest.raises(ValueError):
        audit.check_label(label, dict(observed, node=22), 3.)
    with pytest.raises(ValueError):
        audit.check_label(dict(label, detail={"stage_share": .9}), observed, 3.)
