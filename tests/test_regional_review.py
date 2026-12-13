"""Offline pairing, recorded inputs and resource checks. No native clock."""
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from comparison import city_review as review
from simulation.native.paths import RESULTS, PROJECT


@pytest.mark.parametrize('offers', [None, [1, 2, 0, 2]])
def test_price_path_against_enumeration(offers):
    import itertools
    import numpy as np
    costs = np.array([[0., 2, 4], [3., 3, 1], [0., 4, 2], [9., 2, 0]])
    move = np.array([[0., 1, 7], [3., 0, 4], [1., 4, 0]])
    def allowed(seq):
        return offers is None or (seq[0] == offers[0] and all(
            x in (seq[i-1], offers[i]) for i, x in enumerate(seq) if i))
    def total(seq):
        return sum(costs[i,x] for i,x in enumerate(seq)) + sum(
            move[x,y] for x,y in zip(seq,seq[1:]))
    got = review.paid_path(costs, move, offers)
    assert allowed(got)
    assert total(got) == min(total(x) for x in itertools.product(range(3),repeat=4) if allowed(x))


def test_regional_requires_entire_declared_grid(tmp_path, monkeypatch):
    received = tmp_path / 'd16041_r16043'
    received.mkdir()
    (received/'identity.json').write_text('{"city_profile":"regional"}', encoding='utf-8')
    out = tmp_path/'review'
    monkeypatch.setattr(sys, 'argv', ['city-review', '--input', str(tmp_path), '--output', str(out)])
    with pytest.raises(ValueError, match='incomplete or extra regional groups'):
        review.main()
    assert not out.exists()


def test_multiday_rejects_unpaired_offer_or_wrong_interval():
    n = 12*review.PHYSICS_DAYS
    plans = {k:[1]*n for k in review.PHYSICS_ARMS}
    plans['follow'][12:] = [2]*(n-12)
    review._check_plan(plans,n)
    plans['timing'][12:24] = [3]*12
    with pytest.raises(ValueError,match='different proposal'):
        review._check_plan(plans,n)
    plans['timing'] = plans['follow'].copy()
    plans['block48'][12:24] = [2]*12
    with pytest.raises(ValueError,match='block boundary'):
        review._check_plan(plans,n)


def test_continuous_rejects_missing_groups(tmp_path):
    with pytest.raises(ValueError,match='continuous groups'):
        review.review_multiday_physics(tmp_path,tmp_path/'review')
    assert not (tmp_path/'review').exists()


def test_regional_checks_both_axes_of_pairing(monkeypatch):
    groups, inputs = [], {}
    for seed, day in review.REGIONAL_DAYS.items():
        for key in review.REGIONAL_KEYS:
            name = f'd{seed}_r{key}'
            groups.append(dict(folder=name, demand=seed, resource=key))
            inputs[name] = {
                'identity.json': dict(city_profile='regional', paired=True,
                                      whole_continuation='local one-stage lookahead',
                                      start_day=day, plan=seed, profile=dict(cpu=[key]),
                                      dispatch='P3', fixtures={}, services={}, runtime={}, demand_config={}),
                'input.json': [seed], 'minute_rates.json': [seed], 'summary.json': {},
            }
    monkeypatch.setattr(review, 'read', lambda path: inputs[path.parent.name][path.name])
    monkeypatch.setattr(review, 'fair_metrics', lambda *args: None)
    monkeypatch.setattr(review, 'network_evidence', lambda *args: {})
    checks = review.regional_pairs(Path('.'), groups)
    assert checks['paired_inputs'] and checks['paired_hardware']
    last = inputs[groups[-1]['folder']]
    last['input.json'].append(-1)
    with pytest.raises(ValueError, match='regional demand pairing'):
        review.regional_pairs(Path('.'), groups)
    last['input.json'].pop()
    last['identity.json']['profile']['cpu'][0] += 1
    with pytest.raises(ValueError, match='regional hardware pairing'):
        review.regional_pairs(Path('.'), groups)


def test_measured_directional_peak_uses_runtime_capacity():
    from simulation.native.paths import NATIVE
    folder = RESULTS/'ENV_FAIR_20261213/d15031_r15033_dense'
    identity = review.read(folder/'identity.json')
    header = (NATIVE/'scenario.hpp').read_text(encoding='utf-8')
    profile = identity['profile']
    profile['directed_bandwidth_mbps'] = [v/2 for v in profile['directed_bandwidth_mbps']]
    evidence = review.network_evidence(folder, identity, header)
    assert evidence['egress_mbps'] == [200]*4
    peak = evidence['arms']['calendar']['cross']
    assert peak['link'] == (0,8)
    assert peak['pct'] == pytest.approx(2.27894357)
    assert peak['mbps'] == pytest.approx(100*peak['pct']/100)


def test_recorded_regional_grid_and_sharing(tmp_path):
    src = RESULTS/'ENV_REGIONAL_20261213'
    output = tmp_path/'review'
    subprocess.run([sys.executable, '-B', '-m', 'comparison.city_review', '--input', str(src),
                    '--output', str(output)], cwd=PROJECT, check=True)
    for name in ('paired.json', 'diagnostics.json'):
        assert review.read(output/name) == review.read(src/'review'/name)
    data = review.read(output/'paired.json')
    assert data['decisions']['formal_gs'] == 224
    assert data['decisions']['distinct_arrivals'] == 1045180
    for row in data['groups']:
        assert len(row['arms']) == 5 and row['physical_gs'] == 56
        assert row['network']['egress_mbps'] == [40]*4
        for arm in row['network']['arms'].values():
            assert 0 < arm['cross_shared_link_s'] <= arm['shared_link_s'] <= arm['busy_link_s']


def test_regional_configuration_reconstructs_both_days(tmp_path):
    src = RESULTS/'ENV_REGIONAL_20261213'
    output = tmp_path/'structure'
    subprocess.run([sys.executable, '-B', '-m', 'comparison.city_review', '--input', str(src),
                    '--output', str(output), '--structure'], cwd=PROJECT, check=True,
                   env=dict(os.environ, EDGE_CITY_RESOURCE='16043', EDGE_CITY_PROFILE='regional'))
    actual = json.loads((output/'structure.json').read_bytes())
    dispatch = review.read(output/'calendar_dispatch.json')
    assert dispatch['additional_gs'] == 0 and dispatch['groups'].keys() == actual['groups'].keys()
    for v in dispatch['groups'].values():
        assert v['arrivals'] in (543280, 501900)
        assert 0 <= v['other_best_unavailable'] <= v['first_candidates_differ'] <= v['arrivals']
        assert 0 <= v['other_best_legal_but_slower'] <= v['arrivals'] - v['other_best_unavailable']
    expected = review.read(src/'structure'/'structure.json')
    assert actual['legal_per_hardware'] == 1296 and actual['additional_gs'] == 0
    for name,row in actual['groups'].items():
        assert max(row['region_ssd_gib']) < row['all_services_ssd_gib']
        assert row['video_requests_by_region'] == expected['groups'][name]['video_requests_by_region']
        for kind in ('observed', 'fixed_location', 'fixed_mix'):
            assert row[kind]['all_changes_ms'] == pytest.approx(expected['groups'][name][kind]['all_changes_ms'])


def test_normal_calendar_downstream_and_tie_cases():
    import numpy as np
    ident = dict(profile=dict(cpu=[1, 1]),
                 services=dict(services=[[0, 1]], input=[.1, 1.], work=[1, 1]),
                 fixtures=dict(split_home=[[1, 1], [1, 0]], split_office=[[1, 1], [0, 1]]))
    counts = np.zeros((12, 2, 1), int)
    counts[:,0] = 1
    paths = np.array([[0., 1.], [1., 0.]])
    row = review.calendar_dispatch(ident, counts, paths)
    assert row['first_candidates_differ'] == row['other_best_unavailable'] == 0
    assert row['other_best_legal_but_slower'] == 12
    assert row['immediate_only_slower'] == 5 and row['immediate_only_loss_ms'] == pytest.approx(375)
    ident['services']['input'][1] = .1
    row = review.calendar_dispatch(ident, counts, paths)
    assert row['other_best_legal_but_slower'] == row['immediate_only_slower'] == 0


def test_multiday_transfer_uses_yesterday_and_equal_window_weight():
    import numpy as np
    rates = np.zeros((2688, 32, 10))
    rates[:1344, 0, 0] = 1
    rates[1344:, 1, 0] = 20  # More volume in weeks 3-4 must not reweight the windows.
    costs = np.full((2, 32, 10), 10.)
    costs[0, 1, 0] = 12
    costs[1, 0, 0] = 13
    row = review.multiday_layout_metrics(rates, costs)
    assert json.loads(json.dumps(row, allow_nan=False)) == row
    assert row['static_id'] == 0 and row['static_ms'] == row['weekly_ms'] == 11
    assert row['window_ms'] == 10
    assert row['block48_best_ids'] == [0]*7 + [1]*7
    assert row['block48_saving_ms'] == [0.]*7 + [2.]*7
    assert row['static_within_1ms_blocks'] == 7
    assert row['next_day_saving_ms'] == pytest.approx(2*13/27)


def test_multiday_recurring_week_and_one_ms_tolerance():
    import numpy as np
    rates = np.zeros((2688, 32, 10))
    slots = np.arange(2688)
    rates[slots, (slots//96 % 7 >= 5).astype(int), 0] = 1
    costs = np.full((2, 32, 10), 10.)
    costs[0, 1, 0] = costs[1, 0, 0] = 11
    row = review.multiday_layout_metrics(rates, costs)
    assert row['static_ms'] == pytest.approx(10 + 2/7)
    assert row['weekly_ms'] == row['window_ms'] == 10
    assert row['static_within_1ms_blocks'] == 14
    rates[:8] = 0
    with pytest.raises(ValueError, match='empty two-hour window'):
        review.multiday_layout_metrics(rates, costs)
