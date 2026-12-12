"""Prototype D input verification. No simulator or historical model required."""
import numpy as np
import pytest

from edge_joint.native7200.validation.city_demand import CityDemand, HOUR, ROW
from edge_joint.native7200.validation.prototype_demand import PrototypeDemand


@pytest.mark.parametrize("key,day", [(20261221, 9), (20261222, 12)])
def test_controlled_activity_and_replay(key, day):
    spec = {"days": 56}
    d, c = PrototypeDemand(spec, key), CityDemand(spec, key)
    assert d.n == 3520 and len(d.device_ap) == 256 and d.events == c.events
    assert np.unique(d.phase).size == 256
    for p in [day*12+5, 671]:
        current, original = d.requests(p), c.requests(p)
        assert current.dtype == ROW
        assert np.all(np.diff(current["seconds"]) > 0)
        assert 2*p*HOUR <= current["seconds"][0] < current["seconds"][-1] < 2*(p+1)*HOUR
        assert current[current["uid"] >= 0].tobytes() == original[original["uid"] >= 0].tobytes()
        devices = current[current["uid"] < 0]
        i = -1-devices["uid"]
        np.testing.assert_array_equal(devices["ap"], c.device_ap[i])
        np.testing.assert_array_equal(devices["service"], c.device_service[i])
        assert devices.tobytes() != original[original["uid"] < 0].tobytes()
    short = PrototypeDemand({"days": 14, "hardware": None}, key)
    assert d.requests(day*12).tobytes() == short.requests(day*12).tobytes()
    assert d.requests(day*12).tobytes() != PrototypeDemand(spec, key+1).requests(day*12).tobytes()
    with pytest.raises(ValueError):
        d.requests(672)


def test_interval_ordinals_across_gs_and_midnight():
    # A constant rate admits a direct absolute-clock answer independent of
    # the integration grid. Include ticks jittered across each boundary.
    d = PrototypeDemand({"days": 56}, 20261221)
    d.device_amp[:] = 0
    d.weekend[:] = 1
    d.events = []
    d.phase[:] = .0001
    start, end = 22*HOUR, 26*HOUR
    rows = np.concatenate([d._devices(h, []) for h in range(22, 26)])
    for i, hz in enumerate(d.device_hz):
        draws = d._clock_rng(1+i).random(int(end*hz)+3)
        target = np.arange(-1, len(draws)-1) + d.phase[i] + (2*draws-1)*d.jitter
        seconds = target/hz
        expected = seconds[(seconds >= start) & (seconds < end)]
        actual = rows["seconds"][rows["uid"] == -1-i]
        np.testing.assert_allclose(actual, expected, atol=5e-8, rtol=0)
        assert np.all(np.abs(np.diff(actual)*hz-1) <= 2*d.jitter+1e-8)


def test_no_reset_with_weekend_and_local_event():
    d = PrototypeDemand({"days": 56}, 20261221)
    first_hour = 12*24
    records, curves = [], []
    for h in range(first_hour, first_hour+6):
        events = [e for e in d.events if e[0] < (h+1)*HOUR and e[0]+e[1] > h*HOUR]
        curves.append(d._clock(h, events))
        records.append(d._devices(h, events))
    for a, b in zip(curves, curves[1:]):
        np.testing.assert_array_equal(a[-1], b[0])
    rows = np.concatenate(records)
    hours = first_hour*HOUR+np.arange(0, 6*HOUR+1, d.dt)
    cycles = np.vstack([curves[0]] + [c[1:] for c in curves[1:]])
    for i, group in enumerate(d.group):
        t = rows["seconds"][rows["uid"] == -1-i]
        ordinals = np.interp(t, hours, cycles[:, group])-d.phase[i]
        nearest = np.rint(ordinals)
        assert np.max(np.abs(nearest-ordinals)) <= .04+1e-8
        assert np.all(np.diff(nearest) == 1)


def test_fixed_event_is_local_causal_and_increases_rate():
    a = PrototypeDemand({"days": 56}, 20261222)
    b = PrototypeDemand({"days": 56}, a.key)
    start = 216*HOUR+1450.375
    event = (start, 4*HOUR, 1, 0)
    a.events = []
    b.events = [event]
    ref = a._devices(216, [])
    changed = b._devices(216, [event])
    for extract in (lambda x: x["seconds"] < start, lambda x: x["ap"]//8 != 1):
        assert ref[extract(ref)].tobytes() == changed[extract(changed)].tobytes()
    assert len(changed) > len(ref)
