"""Check the fixed-window physical evidence offline, without loading the simulator."""
import hashlib
import json
from pathlib import Path

import numpy as np
import pytest

from simulation.demand import CityDemand

RESULTS = Path(__file__).resolve().parents[1] / 'runs/results'
OLD = RESULTS / 'ENV_BALANCE_20261213/d8211_r0'
NEW = RESULTS / 'ENV_MIX_20261213/paired_8211_r0'


def ledger(folder, name):
    return json.loads((folder / f'{name}.json').read_bytes())


def test_outer_traffic_and_idle_guards():
    before, after = CityDemand(8211), CityDemand(8211)
    before.mix[1] = [.48, .015, .02, .015, .47]
    report = ledger(NEW, 'day_comparison')
    prior = ledger(OLD, 'identity')
    current = ledger(NEW, 'identity')
    assert all(prior[k] == current[k] for k in ('profile', 'services', 'fixtures', 'dispatch'))
    assert prior['runtime']['native']['artifacts'] == current['runtime']['native']['artifacts']
    old_inputs, new_inputs = ledger(OLD, 'input'), ledger(NEW, 'input')
    assert len(old_inputs) == len(new_inputs) == 13
    offsets = [0, 0]
    for i, entries in enumerate(zip(old_inputs, new_inputs)):
        streams = []
        for j, (source, entry) in enumerate(zip((before, after), entries)):
            rows = source.table(entry['start_s'], entry['end_s'], offsets[j])
            assert hashlib.sha256(rows.tobytes()).hexdigest() == entry['sha256']
            streams.append(rows)
            offsets[j] += len(rows)
        if i < 3 or i >= 9:
            start = 18.25*3600 if i == 9 else 0
            a, b = (s[s['t'] >= start] for s in streams)
            for field in ('t', 'user', 'service', 'access'):
                np.testing.assert_array_equal(a[field], b[field])
        if i in (2, 9):
            lo, hi = report['idle_gaps_s'][str(i+1)]
            assert hi-lo > current['profile']['scoring_tail_seconds']
            assert lo in b['t'] and hi in b['t'] and not np.any((b['t'] > lo) & (b['t'] < hi))


def test_full_day_combination_and_denominator():
    report = ledger(NEW, 'day_comparison')
    arrivals = [r['count'] for r in ledger(NEW, 'input')[:-1]]
    assert len(arrivals) == 12
    means = {}
    for name in ('split_home', 'whole_calendar'):
        original = ledger(OLD, name)['windows']
        part = ledger(NEW, name)
        assert part['summary']['physical_gs'] == 8 and not part['summary']['pending_scored']
        windows = original[:3] + part['windows'][1:] + original[10:]
        assert [w['n'] for w in windows] == arrivals
        assert [w['layout'] for w in windows] == [w['layout'] for w in original]
        assert all(w['code'] == 0 and w['completed']+w['timeout'] == w['n'] for w in windows)
        for k in ('completed', 'timeout', 'done_s', 'inter_s'):
            assert sum(w[k] for w in windows) == pytest.approx(report['arms'][name][k])
        done = sum(w['completed'] for w in windows)
        means[name] = sum(w['completed_ms']*w['completed'] for w in windows)/done
        assert means[name] == pytest.approx(report['arms'][name]['completed_ms'])
    assert report['arms']['whole_calendar']['inter_s'] == 0
    assert report['home_vs_dynamic_whole_pct'] == pytest.approx(
        100*(1-means['split_home']/means['whole_calendar']))
