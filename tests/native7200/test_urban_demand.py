"""Historical activity replay only. No hardware, model or simulator needed."""
from hashlib import sha256

import numpy as np
import pytest

from edge_joint.native7200.validation.prototype_demand import PrototypeDemand
from edge_joint.native7200.validation.urban_demand import UrbanDemand, reference_counts


def spec(weights):
    return {"days": 56, "urban": {"context_weights": weights}}


@pytest.mark.parametrize("day,key", [(9, 20261221), (12, 20261222)])
def test_only_activity_conditioned_mobile_marks_change(day, key):
    old = PrototypeDemand({"days": 56}, key)
    new = UrbanDemand(spec(np.eye(5)), key)
    control = UrbanDemand(dict(spec(old.weights.tolist()), hardware=object()), key)
    assert old.events == new.events
    for field in ("home", "work", "preferred", "activity", "phase", "drift", "device_service"):
        np.testing.assert_array_equal(getattr(new, field), getattr(old, field))
    for period in (0, 5, 9):
        step = day*12 + period
        before, after = old.requests(step), new.requests(step)
        assert before.tobytes() == control.requests(step).tobytes()
        for field in ("seconds", "uid", "ap"):
            np.testing.assert_array_equal(after[field], before[field])
        mobile = before["uid"] >= 0
        assert before[~mobile].tobytes() == after[~mobile].tobytes()
        assert np.any(before["service"][mobile] != after["service"][mobile])
        state, _ = old._activity(day, after["seconds"][mobile] / 3600 % 24, after["uid"][mobile])
        np.testing.assert_array_equal(after["service"][mobile], old.mobile_services[state])


def test_reference_histogram_and_raw_sha_ignore_hardware():
    cfg = spec(np.arange(1, 26).reshape(5, 5).tolist())
    counts, hashes = reference_counts(cfg, 9, 20261221)
    assert counts.shape == (12, 32, 10) and counts.dtype.kind == "i" and len(hashes) == 12
    replay = UrbanDemand(dict(cfg, hardware={"cpu_CU_s": None}), 20261221)
    for period in range(12):
        rows = replay.requests(9*12 + period)
        assert sha256(rows).hexdigest() == hashes[period]
        actual = np.zeros((32, 10), int)
        np.add.at(actual, (rows["ap"], rows["service"]), 1)
        np.testing.assert_array_equal(actual, counts[period])


@pytest.mark.parametrize("weights", [np.ones((4, 5)), np.zeros((5, 5)), -np.eye(5),
                                    np.full((5, 5), np.inf), np.full((5, 5), np.nan)])
def test_invalid_activity_weights(weights):
    with pytest.raises(ValueError, match="weights"):
        UrbanDemand(spec(weights), 20261221)
