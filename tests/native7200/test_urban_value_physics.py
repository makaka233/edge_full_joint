"""V2 physical contracts. Synthetic ledgers only, no simulator calls."""
from hashlib import sha256
import json

import numpy as np
import pytest

from edge_joint.native7200.validation import urban_value_physics as physics
from edge_joint.native7200.validation.city_demand import ROW
from edge_joint.native7200.validation.city_verify import _check_input
from edge_joint.native7200.validation.urban_profile import city_profile


@pytest.mark.parametrize("day,slot,n", [(14, 0, 1), (17, 3, 1), (20, 6, 1), (22, 9, 1),
                                        (34, 3, 4), (39, 6, 4)])
def test_slot_preserves_clock_and_excludes_drain(tmp_path, monkeypatch, day, slot, n):
    steps = []

    def arrivals(self, step):
        assert type(step) is int
        steps.append(step)
        return np.array([(step*7200+.25, 1, 0, 0), (step*7200+2., -1, 3, 2)], dtype=ROW)

    monkeypatch.setattr(physics.UrbanDemand, "requests", arrivals)
    monkeypatch.setattr(physics.UrbanDemand, "__init__", lambda self, *args: None)
    offset = physics._offset(day, slot, n, 56)
    batch, offsets, _, stamp = physics.tape(city_profile(), offset, 17, n, tmp_path,
                                             demand=physics.SlotDemand)
    info = json.loads((tmp_path/"input.json").read_bytes())
    spans = _check_input(batch, info)
    assert steps == list(range(day*12+slot, day*12+slot+n+1))
    assert stamp == sha256(batch).hexdigest() == info["abi_sha256"]
    assert spans[-1].start == offsets[n] == n*2
    assert batch[spans[-1]]["t"].tolist() == [n*7200+.25]


def test_reject_bad_offsets():
    for args in ((55, 9, 4, 56), (0, 1, 1, 56), (0, 0, 2, 56)):
        with pytest.raises(ValueError, match="clock"):
            physics._offset(*args)
    with pytest.raises(ValueError, match="integral"):
        physics.SlotDemand.__new__(physics.SlotDemand).requests(10.25)


def test_reward_checked_per_period_before_sum():
    rows = [dict(gs=i, arm="a", reward_raw=-4.1, penalized_ms=400., holding=.1, switch=0.)
            for i in range(1, 5)]
    s = dict(gs=4, arm="a", arrived=6, completed=6, timeouts=0, max_work_error=1e-6,
             max_capacity_error=1e-8, changes=0, pending_target=0, switch=0., reward=-16.4,
             request_sha256="h")
    physics._check(s, rows, 4, 6, "h")
    for k, bad in (("max_work_error", 1.01e-6), ("max_capacity_error", 1.01e-8),
                   ("request_sha256", "bad"), ("changes", 1), ("reward", -4.1)):
        with pytest.raises(ValueError):
            physics._check({**s, k: bad}, rows, 4, 6, "h")
    rows[0]["reward_raw"] += .001
    rows[1]["reward_raw"] -= .001
    with pytest.raises(ValueError, match="Cohort"):
        physics._check(s, rows, 4, 6, "h")


def test_service_split_deadlines_no_demand_and_drain():
    city = city_profile()
    x = np.eye(28, 32, dtype=bool)
    holding, _ = physics.fees(x, x, city["hardware"])
    jobs = np.zeros(3, dtype=[("t", float), ("service", int)])
    jobs["service"] = [0, 1, 2]
    jobs["t"] = [0., 1., 28800.1]
    summary = dict(arm="a", demand=17, gs=4, arrived=2, completed=1, timeouts=1,
                   penalized_ms=5875., holding=4*holding)
    ends = np.array([.25, -2.5, 0.])
    rows = physics._services(city, x, jobs, ends, summary)
    assert rows[0]["completed_ms"] == 250.
    assert rows[1]["completed_ms"] is None and rows[1]["penalized_ms"] == 11500.
    assert rows[2]["penalized_ms"] is None and rows[2]["holding"] > 0
    ends[1] = 0.
    with pytest.raises(ValueError, match="terminal"):
        physics._services(city, x, jobs, ends, summary)
