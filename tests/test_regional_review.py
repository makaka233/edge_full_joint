"""Offline pairing and aggregation checks. No native library or new trace."""
import sys
from pathlib import Path

import pytest

from comparison import city_review as review
from simulation.native.paths import RESULTS


def test_regional_requires_entire_declared_grid(tmp_path, monkeypatch):
    received = tmp_path / 'd16041_r16043'
    received.mkdir()
    (received/'identity.json').write_text('{"city_profile":"regional"}', encoding='utf-8')
    out = tmp_path/'review'
    monkeypatch.setattr(sys, 'argv', ['city-review', '--input', str(tmp_path), '--output', str(out)])
    with pytest.raises(ValueError, match='incomplete or extra regional groups'):
        review.main()
    assert not out.exists()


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
