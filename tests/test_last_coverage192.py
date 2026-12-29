"""Offline last-coverage audit checks on in-memory ledgers."""
from types import SimpleNamespace

import numpy as np
import pytest

from research.REBUILD192 import last_coverage as audit
from simulation.catalog192 import M


def test_first_event_denominator_includes_current_but_no_reentry():
    q = np.array([1, 10000, 10001, 0, 13000])
    risk = audit.at_risk(q)
    np.testing.assert_array_equal(risk, [True, True, True, False, False])
    np.testing.assert_array_equal(risk & (q > 10000), [False, False, True, False, False])
    np.testing.assert_array_equal(audit.at_risk(np.array([10001, 4])), [True, False])


def test_last_placement_covers_missing_row_or_is_extra_copy():
    x = np.array([[[1, 1], [0, 1]], [[1, 0], [1, 1]]])
    actions = np.array([1, 0, 3, 4, 2, 0, 3, 4])
    counts = np.array([4, 4])
    i, j, solo = audit.last_cells(x, actions, counts)
    np.testing.assert_array_equal(i, [1, 1])
    np.testing.assert_array_equal(j, [1, 1])
    np.testing.assert_array_equal(solo, [True, False])
    # A repeated cell and an omitted cell can have the same count.
    actions[0] = 0
    with pytest.raises(AssertionError):
        audit.last_cells(x, actions, counts)
    actions[3] = 3
    with pytest.raises(AssertionError):
        audit.last_cells(x, actions, counts)


def test_no_room_even_without_pins():
    x = np.array([[1, 1], [0, 0]], np.uint8)
    ram = np.array([1, 2, 2, 3], dtype=np.int32)
    disk = np.array([2, 1, 3, 3], dtype=np.int32)
    np.testing.assert_array_equal(audit.free_cells(x, ram, disk), [[False, False], [False, True]])
    x[1, 1] = 1
    assert not audit.free_cells(x, ram, disk).any()
    with pytest.raises(ArithmeticError, match="infeasible"):
        audit.free_cells(np.ones_like(x), ram, disk)


def test_metered_residual_and_mapped_earlier_target():
    s = SimpleNamespace(n=2, ram=np.r_[np.ones(M), 50., 50.],
                        disk=np.r_[np.ones(M), 50., 50.])
    x = np.zeros((2, M, 2), dtype=np.uint8)
    x[:, :, 0] = 1
    x[:, 0] = [0, 1]
    s.work = np.ones((M, 2))
    h = np.zeros((2, 8, 32, 8))
    h[0, :, 0, 0] = 450.
    h[1, :, 0, 0] = 900.
    caps = np.ones((2, 8, 2))
    obs = h.sum((1, 2))/7200.
    weight, _, _, ratios = audit.ideal_cpu(x, s.work, obs[:, None], h, caps)
    offered = np.zeros((2, 3, 2))
    offered[:, 2] = 7200.
    offered[1, :, 1] = [14400., 7200., 7200.]
    area = np.zeros((2, 35))
    area[:, 1] = 12000.
    a = dict(x=x, exposure=area, host=weight * obs[:, audit.BUS, None],
             weight=weight, caps=caps, measured=(offered[:, 0]+offered[:, 1])/7200.,
             obs=obs, forecast=obs, ratios=ratios, frames=np.zeros((16, 24)), offered=offered)
    step = dict(t=1, last_stage=0, last_node=1)
    d = audit.detail(s, a, step)
    assert d["stage"] == 0 and d["node"] == 1 and d["same_as_last"]
    assert d["previous_proxy"] == .5 and d["point"] == 1.
    assert d["metered"] == 3. and d["entry_work_ratio"] == 2.
    old = audit.detail(s, a, step, (1, 0))
    assert old["node"] == 0 and old["stage"] == 1 and not old["same_as_last"]


def test_area_difference_and_all_request_denominator():
    def ver(u, n, first, later):
        rows = [dict(t=i, total=a, copies=2, cpu=a, wire=0., radio=0., startup=0.)
                for i, a in enumerate((first, later))]
        return dict(checkpoint=u, requests=n, total=first+later, backlog=0, steps=rows)
    data = [dict(index=3, versions=[ver(1, 10, 5, 5), ver(2, 10, 11, 4)]),
            dict(index=5, versions=[ver(1, 90, 20, 10), ver(2, 90, 19, 9)])]
    report = audit.summarize_dev(data)
    assert report["1"]["delay"] == .4 and report["2"]["delay"] == .43
    changes = report["later_minus_earlier"]
    assert changes["lower"] == 3 and changes["net_area"] == 3
    assert changes["cold_net_share"] == pytest.approx(5/3)
