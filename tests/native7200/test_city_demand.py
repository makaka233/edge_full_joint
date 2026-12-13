"""Source mobility, causal policy inputs and paired native request streams."""

import pickle

import numpy as np
import pytest

from simulation.demand import CityDemand, FIXED_USER, H, DAY


@pytest.fixture
def multiday_profile(monkeypatch):
    from simulation import demand
    from simulation.native.inputs import _load, apply_city_profile
    cfg = _load('city_demand.yaml')
    apply_city_profile(_load('city.yaml'), cfg, 'regional_multiday')
    monkeypatch.setattr(demand, 'CITY_DEMAND', cfg)


def test_project_persists_across_night_and_is_query_order_independent(multiday_profile):
    d = CityDemand(831)
    d.rates(28 * DAY)
    for reg, stream in enumerate(d._projects):
        runs = [row for row in stream['runs'] if row[0] >= 0]
        assert runs
        for a, b in zip(runs, runs[1:]):
            assert 24 <= b[0] - a[1] <= 72
        for start, end, services, peak in runs:
            assert any(abs(end - start - days*24) < 1e-10 for days in (2, 3, 4, 5))
            assert 3 <= peak <= 5
            assert d._project_weights(start)[reg, services[0]] == 1
            assert d._project_weights(start + 3)[reg, services[0]] == pytest.approx((peak + 1)/2)
            for h in (start + 6, start + 30, end - 6):
                np.testing.assert_allclose(d._project_weights(h)[reg, services], peak)
            assert d._project_weights(end)[reg, services[0]] == 1
    fresh = CityDemand(831, training_steps=336)
    for t in (0, DAY * 3, DAY - 1, DAY * 18 + 123, DAY * 2 + 120):
        np.testing.assert_array_equal(d.rates(t), fresh.rates(t))


def test_marks_change_with_identical_load_and_poisson_times(multiday_profile):
    changed = CityDemand(833)
    original = CityDemand(833, regional_control=True)
    repeated = CityDemand(833, rate_scale=.25)
    delta = []
    for t in np.arange(0, 8*DAY, H):
        a, b = original.rates(t), changed.rates(t)
        assert a.sum() == pytest.approx(b.sum(), abs=1e-10)
        np.testing.assert_allclose(repeated.rates(t), b*.25, rtol=1e-12)
        delta.append(abs(a-b).sum())
    assert max(delta) > 0
    t = int(np.argmax(delta))*H
    a, b = original.table(t, t + 900), changed.table(t, t + 900)
    for key in ('t', 'id'):
        np.testing.assert_array_equal(a[key], b[key])
    assert np.any(a['service'] != b['service'])
    x = changed.table(t, t + 197.2)
    resumed = pickle.loads(pickle.dumps(changed))
    y = resumed.table(t + 197.2, t + 900, len(x))
    assert x.tobytes() + y.tobytes() == b.tobytes()
    fixed = b[b['user'] >= FIXED_USER]
    ids = fixed['user'] - FIXED_USER - changed.plan.user_prefix
    np.testing.assert_array_equal(fixed['access'], changed.plan.fixed_access[ids])
    np.testing.assert_array_equal(fixed['service'], changed.fixed_services[ids])


def test_paired_stream_survives_partition_resume_and_tail():
    demand = CityDemand(71, training_steps=336)
    assert demand.plan.horizon == 350 and demand.plan.mode == 'city'
    rows = demand.table(0, H + 1.50001, 13)
    assert rows.dtype.itemsize == 32
    assert [rows.dtype.fields[k][1] for k in rows.dtype.names] == [0, 8, 16, 24, 28]
    assert rows.flags.aligned and rows.flags.c_contiguous
    assert not rows.view('u1').reshape(-1, 32)[:, 12:16].any()
    assert np.all(np.diff(rows['t']) > 0)
    assert 0 <= rows['t'][0] < H <= rows['t'][-1] < H + 1.50001
    np.testing.assert_array_equal(rows['id'], 13 + np.arange(len(rows)))
    before = demand.table(0, 1388.125, 13)
    restored = pickle.loads(pickle.dumps(demand))
    after = restored.table(1388.125, H, 13 + len(before))
    tail = CityDemand(71).table(H, H + 1.50001, 13 + len(before) + len(after))
    assert before.tobytes() + after.tobytes() + tail.tobytes() == rows.tobytes()
    assert CityDemand(72).table(0, 1388.125).tobytes() != before.tobytes()
    assert demand.arrivals(H, H + 1.50001)[0].time == tail['t'][0]


def test_mobile_identity_changes_access_while_fixed_devices_stay_put():
    demand = CityDemand(42)
    # Keep the observation effort comparable as the reference arrival rate changes.
    duration = min(H, 1800 * 20 / demand.plan.config['nominal_rps'])
    morning = demand.table(0, duration)
    office = demand.table(5 * H, 5 * H + duration)

    def users_by_ap(rows, fixed):
        selected = rows[(rows['user'] >= FIXED_USER) == fixed]
        legal = demand.plan.config['fixed' if fixed else 'mobile']['services']
        assert set(selected['service']) == set(legal)
        result = dict(zip(selected['user'], selected['access']))
        assert all(result[uid] == ap for uid, ap in zip(selected['user'], selected['access']))
        return result

    # A Poisson source can be silent in either interval. Compare every observed
    # device with its permanent registration, including non-overlapping IDs.
    fixed = [users_by_ap(batch, True) for batch in (morning, office)]
    first = FIXED_USER + demand.plan.user_prefix
    for devices in fixed:
        for uid, ap in devices.items():
            assert 0 <= uid-first < len(demand.plan.fixed_access)
            assert ap == demand.plan.fixed_access[uid-first]
    assert len(fixed[0].keys() & fixed[1].keys()) > 900
    home = users_by_ap(morning, False)
    work = users_by_ap(office, False)
    assert sum(home[uid] // 8 == 0 and work[uid] // 8 == 1
               for uid in home.keys() & work.keys()) > 1000


def test_current_observation_and_history_do_not_query_the_future(monkeypatch):
    demand = CityDemand(19)
    for _ in range(6):
        demand.advance()
    plan = demand.plan
    actual = plan.counts_at
    seen = []

    def record(p):
        seen.append(p)
        return actual(p)

    monkeypatch.setattr(plan, 'counts_at', record)
    assert plan.summary(7).shape == (20,)
    assert seen == [7, 6, 4, 1]
    expected = demand.rates(6 * H)
    knot = demand._knot

    def current_only(i):
        assert i * demand.dt <= demand.macro_time
        return knot(i)

    monkeypatch.setattr(demand, '_knot', current_only)
    np.testing.assert_array_equal(demand.node_demand(6 * H, 7 * H), expected)
    with pytest.raises(ValueError):
        demand.node_demand(7 * H, 8 * H)
    assert CityDemand(19).plan.horizon == 182


def test_clock_and_service_mix_change_smoothly_without_gs_resets():
    demand = CityDemand(111)
    for p in range(1, 13):
        before = demand.rates(p * H - 1e-6)
        after = demand.rates(p * H + 1e-6)
        np.testing.assert_allclose(before, after, rtol=0, atol=1e-7)
    office = demand.rates(5 * H)
    evening = demand.rates(10 * H)
    assert office[8:16].sum() > 2 * office[:8].sum()
    assert evening[:8].sum() > 2 * evening[8:16].sum()
    assert office[:, [1, 4, 6, 9]].sum() > evening[:, [1, 4, 6, 9]].sum()
    assert evening[:, [2, 5, 8]].sum() > office[:, [2, 5, 8]].sum()
    saturday = demand.rates(5 * DAY + 5 * H)
    assert saturday[8:16].sum() < office[8:16].sum()
    assert any(demand.event(day) is not None for day in range(7))


def test_observed_arrival_mix_matches_integrated_nonstationary_rate():
    demand = CityDemand(29)
    start = 4 * H
    grid = np.arange(start, start + H + demand.dt, demand.dt)
    rates = np.array([demand.rates(t).sum(0) for t in grid])
    expected = (rates[:-1] + rates[1:]).sum(0) * demand.dt / 2
    rows = demand.table(start, start + H)
    observed = np.bincount(rows['service'], minlength=10)
    assert np.all(np.abs(observed - expected) < 6 * np.sqrt(expected))
    assert not np.array_equal(rates[0], rates[-1])
    reduced = CityDemand(29, rate_scale=0.025)
    np.testing.assert_allclose(reduced.rates(start), demand.rates(start) * 0.025)
