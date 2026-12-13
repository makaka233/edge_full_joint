"""Audit the published comparison without loading the simulator or running GS."""
from pathlib import Path

import pytest

from comparison.city_review import group, read

ROOT = Path(__file__).resolve().parents[1] / 'runs/results/ENV_BALANCE_20261213'


@pytest.mark.parametrize('seed', [8211, 8212])
@pytest.mark.parametrize('key', [0, 8317])
def test_paired_dynamic_controls_and_denominators(seed, key):
    folder = ROOT / f'd{seed}_r{key}'
    rows = []
    result = group(folder, rows, balance=True)
    assert len(rows) == 6 * 12 and result['physical_gs'] == 68
    assert read(folder/'input.json') == read(ROOT/f'd{seed}_r0/input.json')
    summary = read(folder/'summary.json')
    dynamic = summary['calendar']['completed_ms']
    fastest = min(summary[k]['completed_ms'] for k in ('split_home', 'split_office', 'split_mixed'))
    whole = summary['whole_calendar']['completed_ms']
    assert result['static_split']['gain_pct'] == pytest.approx(100 * (1 - dynamic / fastest))
    assert result['dynamic_whole']['gain_pct'] == pytest.approx(100 * (1 - dynamic / whole))
    assert result['dynamic_whole']['base'] == 'whole_calendar'
    for name in ('whole_calendar', 'calendar'):
        changes = [r['gs'] for r in rows if r['arm'] == name and r['changed']]
        assert changes == [5, 10]
    assert result['timeouts'] == 0
