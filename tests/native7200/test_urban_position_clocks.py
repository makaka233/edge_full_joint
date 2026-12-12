"""Analytic clocks, including requests lost before and after dispatch."""
import numpy as np
import pytest

from edge_joint.native7200.validation import urban_position_clocks as clocks


def _fixture():
    jobs = np.zeros(3, dtype=[("t", float), ("ap", int), ("service", int)])
    ticks = np.zeros((3, 3, 2))
    ticks[0, :2] = [[.02, .05], [.20, .25]]
    ticks[2, 0] = [.02, .05]
    hosts = np.array([[2, 1, 0], [0, 0, 0], [2, 0, 0]], dtype=np.uint8)
    end = np.array([.55, -1.5, -1.5])
    hw = dict(services=[[0, 1]], input_Mbit=[1., 2.], ap_Mbps=100., cpu_CU_s=[1., 2.],
              work_by_host_CU=[[.12, .2], [.25, .5]])
    net = np.array([[0, 1], [1, 0]])
    return jobs, ticks, hosts, end, hw, (net, None, net*.02, None)


def test_completed_clocks_count_only_actual_hosts_and_paths():
    parts = clocks._split(*_fixture())
    row = clocks._summarize(parts, np.array([True, False, False]))
    assert row["completed_ms"] == pytest.approx(550.)
    for key, idle, extra in (("wireless", 10., 10.), ("access", 20., 10.),
                             ("inter", 40., 10.), ("cpu", 350., 100.)):
        assert row[key+"_idle"] == pytest.approx(idle)
        assert row[key+"_extra"] == pytest.approx(extra)
        assert row[key+"_timeout"] == 0
    assert row["penalty"] == 0


def test_timeouts_contribute_clock_and_penalty_not_congestion():
    parts = clocks._split(*_fixture())
    row = clocks._summarize(parts, np.ones(3, bool))
    assert row["completed"] == 1 and row["timeouts"] == 2
    assert row["penalized_ms"] == pytest.approx((550.+2*11500.)/3)
    assert row["cpu_timeout"] == pytest.approx(1450./3)
    assert row["wireless_timeout"] == pytest.approx(1520./3)
    assert row["cpu_extra"] == pytest.approx(100.)
    assert row["penalty"] == pytest.approx(20000./3)
    for k in clocks.CLOCKS:
        assert row[k] == pytest.approx((row[k+"_idle"]+row[k+"_extra"])/3+row[k+"_timeout"])
    lost = clocks._summarize(parts, np.array([False, True, True]))
    assert lost["cpu_idle"] is None and lost["completed_ms"] is None
    assert lost["penalized_ms"] == 11500.
    empty = clocks._summarize(parts, np.zeros(3, bool))
    assert empty["penalized_ms"] is None and empty["requests"] == 0


def test_reject_charge_moved_from_deadline_to_cpu_competition():
    parts = clocks._split(*_fixture())
    parts["cpu_timeout"][2] -= 100.
    with pytest.raises(ValueError, match="cpu clock imbalance"):
        clocks._summarize(parts, np.ones(3, bool))


def test_reject_wireless_faster_than_isolated_uplink():
    args = _fixture()
    args[4]["ap_Mbps"] = 10.
    with pytest.raises(ValueError, match="wireless below isolated time"):
        clocks._split(*args)
