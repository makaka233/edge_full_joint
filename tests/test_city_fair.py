"""Offline controls on the four preregistered city ledgers."""
import hashlib
import json
import subprocess
import sys

from simulation.native.paths import PROJECT, RESULTS

ROOT = RESULTS/'ENV_FAIR_20261213'


def test_review_reproduces_and_checks_all_four_arms(tmp_path):
    out = tmp_path/'review'
    subprocess.run([sys.executable, '-B', '-m', 'comparison.city_review',
                    '--input', str(ROOT), '--output', str(out)], cwd=PROJECT, check=True)
    result = json.loads((out/'paired.json').read_bytes())
    assert result == json.loads((ROOT/'review/paired.json').read_bytes())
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
