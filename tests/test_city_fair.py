"""Offline controls on the four preregistered city ledgers."""
import hashlib
import json
import os
import subprocess
import sys

import numpy as np
import pytest

from comparison.city_review import isolated_costs, sharing_estimates, window_comparison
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


def test_serial_costs_include_radio_and_every_directed_input_once():
    identity = dict(profile=dict(cpu=[1, 2], ap_mbps=100),
                    services=dict(services=[[0, 1]], input=[1, 2], work=[.1, .4]))
    mats = np.array([[[1,0],[0,1]], [[0,1],[0,1]]], bool)
    paths = np.array([[0., .03], [.04, 0.]])
    costs = isolated_costs(identity, mats, paths)
    np.testing.assert_allclose(costs[:,:,0], [[370, 410], [290, 260]])


def test_position_only_and_changed_bundle_are_separate():
    n = np.array([[[2],[0]], [[0],[1]]])
    costs = np.array([[[1.],[6.]], [[6.],[2.]], [[4.],[1.]]])
    row = window_comparison(n, [(0,1), (1,0), (0,0)], costs)
    assert row['fixed_ms'] == pytest.approx(8/3)
    assert row['relocation_only_ms'] == pytest.approx(4/3)
    assert row['all_changes_ms'] == pytest.approx(5/3)
    assert row['next_composition_gap_ms'] == [3.,1.]


def test_frozen_structure_diagnosis(tmp_path):
    out = tmp_path/'structure'
    subprocess.run([sys.executable, '-B', '-m', 'comparison.city_review', '--structure',
                    '--input', str(ROOT), '--output', str(out)], cwd=PROJECT, check=True,
                   env=dict(os.environ, EDGE_CITY_RESOURCE='15033', EDGE_CITY_PROFILE='compact'))
    data = json.loads((out/'structure.json').read_bytes())
    assert data['additional_gs'] == 0 and data['arrival_fingerprints'] == 26
    assert data['distinct_arrivals'] == 1024530
    coverage = data['placements']
    assert sum(coverage['original_coverage']) == 28
    assert coverage['covered_coverage'] == [10]*4
    assert coverage['legal_per_family'] == 216
    assert len(data['groups']) == 4
    for g in data['groups'].values():
        assert g['network']['egress_mbps'] == [400]*4
        assert g['cross_day']['winners_matched'] == 12
        z = g['isolated']['original']
        assert z['observed']['fixed_ms'] <= min(g['isolated_original_probes_ms'].values())+1e-8
        assert z['fixed_mix']['all_changes_ms'] < .25
        for a in g['network']['arms'].values():
            assert a['cross']['pct'] <= g['network']['arbitrary_layout_link_upper_pct']
            assert 0 <= a['any_shared_time_upper_pct'] < .4
