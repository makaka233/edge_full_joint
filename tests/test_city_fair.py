"""Offline controls on the four preregistered city ledgers."""
import hashlib
import json
import subprocess
import sys

import pytest

from comparison.city_review import sharing_estimates
from simulation.native.paths import PROJECT, RESULTS

ROOT = RESULTS/'ENV_FAIR_20261213'


def test_review_reproduces_and_checks_all_four_arms(tmp_path):
    out = tmp_path/'review'
    subprocess.run([sys.executable, '-B', '-m', 'comparison.city_review',
                    '--input', str(ROOT), '--output', str(out)], cwd=PROJECT, check=True)
    result = json.loads((out/'paired.json').read_bytes())
    assert result == json.loads((ROOT/'review/paired.json').read_bytes())
    diagnostic = json.loads((out/'diagnostics.json').read_bytes())
    assert diagnostic == json.loads((ROOT/'review/diagnostics.json').read_bytes())
    assert diagnostic['post_hoc'] and diagnostic['additional_gs'] == 0
    assert diagnostic['physical_commit'] == result['groups'][0]['commit']
    assert diagnostic['mean_observed_gain_pct'] == pytest.approx(2.95258)
    for row, group in zip(diagnostic['groups'], result['groups'], strict=True):
        assert row['folder'] == group['folder']
        assert row['best_static_by_window'] == row['penalized_by_window']
        assert row['observed_plan'] == ('calendar' if group['day'] == 0 else 'split_home')
        if group['payload'] == 'dense':
            sharing = row['sharing']['calendar']
            assert 0 < sharing['wired']['high_ms'] < .04 * group['inter_ms']
            assert sharing['cpu']['low_ms'] > 30
    assert result['decisions']['formal_gs'] == 224
    assert {(g['day'], g['payload']) for g in result['groups']} == {
        (day, p) for day in (0,5) for p in ('compact','dense')}
    for name, digest in result['source_sha256'].items():
        assert hashlib.sha256((ROOT/name).read_bytes()).hexdigest() == digest
    for g in result['groups']:
        assert g['physical_gs'] == 56
        assert sum(row['n'] for row in g['service_breakdown']) == g['distinct_scored']
        assert sum(row['timeout'] for row in g['service_breakdown']) == g['timeouts']


def test_equal_payload_control_and_first_hop():
    for seed in (15031, 15032):
        a, b = [ROOT/f'd{seed}_r15033_{name}' for name in ('compact','dense')]
        assert (a/'input.json').read_bytes() == (b/'input.json').read_bytes()
        x, y = [json.loads((d/'identity.json').read_bytes()) for d in (a,b)]
        assert x['demand_config'] == y['demand_config']
        for chain in x['services']['services']:
            j = chain[0]
            assert x['services']['input'][j] == y['services']['input'][j]
        wx, wy = [json.loads((d/'whole_calendar.json').read_bytes()) for d in (a,b)]
        assert wx['windows'] == wy['windows']
        assert wx['summary']['inter_s'] == wy['summary']['inter_s'] == 0


def test_sharing_distinguishes_day_boundary_from_expired_work():
    # A single boundary request can add work after 24h. Two expired requests
    # can consume work before 24h that is absent from the completed cohort.
    summary = dict(completed=1500, timeout=2, cpu_ms=105, first_ms=4, inter_ms=8)
    windows = [dict(active=0, utilization=[0.] * 168) for _ in range(12)]
    windows[-1]['active'] = 1
    windows[0]['utilization'][0] = 150/7200
    windows[0]['utilization'][135] = 15/7200
    windows[0]['utilization'][136] = 0.1  # AP excluded
    result = sharing_estimates(summary, windows, 1500)
    assert result['cpu']['low_ms'] == pytest.approx(4)
    assert result['cpu']['high_ms'] == pytest.approx(7)
    assert result['wired']['low_ms'] == pytest.approx(1)
    assert result['wired']['high_ms'] == pytest.approx(4)
