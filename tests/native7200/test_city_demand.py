"""Zero-physics checks of the new city activity calendar."""
import numpy as np
import pytest

from edge_joint.native7200.validation.city_demand import CityDemand, HOUR, DAY, ROW


@pytest.fixture(scope="module")
def city():
    return CityDemand({"days": 56}, 20261113)


def test_sources_identity_and_hour_clock(city):
    assert city.steps == 672
    assert city.n == 3520 and len(city.device_ap) == 256
    np.testing.assert_array_equal(np.bincount(city.device_service, minlength=10),
                                  [64, 0, 48, 40, 36, 0, 36, 32, 0, 0])
    assert set(city.device_ap) == set(range(32))
    assert np.isclose(city.device_hz.sum(), 6.988888888888889)
    for p in (0, 6, 671):
        rows = city.requests(p)
        assert rows.dtype == ROW
        assert np.all(np.diff(rows["seconds"]) >= 0)
        assert 2*p*HOUR <= rows["seconds"][0] < rows["seconds"][-1] < 2*(p+1)*HOUR
        fixed = rows[rows["uid"] < 0]
        i = -fixed["uid"]-1
        np.testing.assert_array_equal(fixed["ap"], city.device_ap[i])
        np.testing.assert_array_equal(fixed["service"], city.device_service[i])
        mobile = rows[rows["uid"] >= 0]
        assert set(mobile["service"]) == {1, 2, 5, 8, 9}
        _, ap = city._activity(p//12, mobile["seconds"]%DAY/HOUR, mobile["uid"])
        np.testing.assert_array_equal(ap, mobile["ap"])
    for bad in (-1, 672):
        with pytest.raises(ValueError):
            city.requests(bad)


def test_replay_out_of_order_and_independent_of_resources(city):
    short = CityDemand({"days": 8, "hardware": None}, city.key)
    changed = CityDemand({"days": 56, "hardware": {"cpu_CU_s": [0]}}, city.key)
    first = city.requests(68)
    city.requests(412)
    for obj in (city, short, changed):
        assert first.tobytes() == obj.requests(68).tobytes()
    assert first.tobytes() != CityDemand({"days": 56}, 20261117).requests(68).tobytes()


def test_daily_itinerary(city):
    ids = np.arange(city.n)
    work = []
    for day in (0, 5):
        duty, outing, store, wake, sleep, depart, arrive, leave, home, shop, end = city._day(day)
        assert np.all((wake < depart) & (depart < arrive) & (arrive < leave) & (leave < home))
        assert np.all((shop < end) & (end <= sleep)) and np.all(home[duty] <= shop[duty])
        state, ap = city._activity(day, np.zeros(city.n), ids)
        np.testing.assert_array_equal(ap, city.home)
        assert np.all(state == 0)
        state, ap = city._activity(day, (arrive+leave)/2, ids)
        np.testing.assert_array_equal(ap[duty], city.work[duty])
        assert np.all(state[duty] == 3)
        state, ap = city._activity(day, (shop+end)/2, ids)
        np.testing.assert_array_equal(ap[outing], store[outing])
        assert np.all(state[outing] == 4)
        work.append(duty[city.job == 0].mean())
    assert work[0] > work[1]


def test_event_support_and_no_future_effect(city):
    t = np.array([0, 3600, 3600, 7200], dtype=float)
    ap = np.array([8, 8, 16, 8])
    event = [(0, 7200, 1, 0)]
    people, marks = city._effects(t, ap, event)
    fixed, _ = city._effects(t, ap, event, np.zeros(4, int))
    np.testing.assert_allclose(people, [1, 1.32, 1, 1])
    np.testing.assert_allclose(fixed, [1, 1.45, 1, 1])
    assert marks[1, 0] > 0 and not marks[[0, 2, 3]].any()
    future = CityDemand({"days": 56}, city.key)
    future.events.append((11*HOUR, 2*HOUR, 1, 1))
    a, b = city.requests(5), future.requests(5)
    np.testing.assert_array_equal(a[a["seconds"] < 11*HOUR], b[b["seconds"] < 11*HOUR])
    assert a.tobytes() != b.tobytes()


def test_two_sources_are_independent_given_calendar(city):
    original = city.requests(8)
    no_sensors = CityDemand({"days": 56}, city.key)
    no_sensors.device_hz *= .5
    alternative = no_sensors.requests(8)
    np.testing.assert_array_equal(original[original["uid"] >= 0], alternative[alternative["uid"] >= 0])
    assert np.sum(alternative["uid"] < 0) < np.sum(original["uid"] < 0)
