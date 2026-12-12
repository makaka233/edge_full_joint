"""Read-only checks of the compact published ledger. No native files required."""
import csv
from hashlib import sha256

import numpy as np
import pytest

from edge_joint.native7200.validation.urban_density_audit import (
    CASES, ROOT, digest, matrix, name, read)
from edge_joint.native7200.validation.urban_density_physics import _compare, _validate
from edge_joint.native7200.validation.urban_profile import city_profile
from edge_joint.native7200.validation.urban_density_services import _bound

CHECK, REPLAY = ROOT/'check', ROOT/'physical'


def records(file):
    with (REPLAY/file).open(encoding='utf8') as f:
        return list(csv.DictReader(f))


def test_matched_locked_physical_inputs():
    summary = read(CHECK/'summary.json')
    assert read(REPLAY/'identity.json')['score_summary_sha256'] == digest(CHECK/'summary.json')
    assert all(digest(CHECK/p) == v for p, v in summary['hashes'].items())
    cases = {23:{}, 26:{}}
    for seed, day, period in CASES:
        row = read(CHECK/name((seed, day, period)))
        assert len(row['Q']) == len(row['B']) == 5
        for arm in 'QM':
            for i, a in enumerate(row[arm]):
                assert a['latent_sha256'] == row['B'][i]['latent_sha256']
                x = matrix(a)
                assert x.sum(1).tolist() == a['by_stage']
                if not period and i < 2:
                    mode = ('mean', 'sample')[i]
                    cases[day][f's{seed}_{arm}_{mode}'] = x
    _validate(cases, city_profile()['hardware'])
    outcome = read(REPLAY/'physical.json')
    for r in outcome['rows']:
        if r['arm'] != 'ref':
            assert sha256(cases[r['day']][r['arm']]).hexdigest() == r['matrix_sha256']
    counts, pairs = _compare(outcome['rows'], outcome['references'])
    assert counts == outcome['pass_counts']
    assert [str(p['passed']) for p in pairs] == [p['passed'] for p in records('physical_pairs.csv')]


def test_cohort_stage_and_clock_totals():
    outcome = read(REPLAY/'physical.json')
    services = records('by_service.csv')
    stages = records('by_stage.csv')
    assert len(services) == 340 and len(stages) == 952
    for item in outcome['rows'] + outcome['references']:
        def matches(row):
            return int(row['day']) == item['day'] and row['arm'] == item['arm']
        s = list(filter(matches, services))
        assert len(s) == 10 and sum(int(x['requests']) for x in s) == item['arrived']
        assert sum(int(x['timeouts']) for x in s) == item['timeouts']
        ms = sum(int(x['requests'])*float(x['penalized_ms']) for x in s)/item['arrived']
        assert ms == pytest.approx(item['penalized_ms'], abs=1e-7)
        assert item['reward_raw'] == pytest.approx(-.01*ms-item['holding']-item['switch'], abs=1e-8)
        assert item['pending_target'] == 0 and item['completed']+item['timeouts'] == item['arrived']
        x = np.zeros((28, 32), bool)
        for stage in filter(matches, stages):
            nodes = list(map(int, stage['nodes'].split()))
            usage = np.fromstring(stage['by_node'], dtype=int, sep=' ')
            assert usage.size == 32 and usage.sum() == int(stage['dispatched']) <= int(stage['requests'])
            assert set(np.flatnonzero(usage)) <= set(nodes)
            x[int(stage['stage']), nodes] = True
        assert sha256(x).hexdigest() == item['matrix_sha256']
    clocks = records('q_clock_ms.csv')
    assert len(clocks) == 8
    for row in clocks:
        total = sum(float(row[k]) for k in ('cpu_idle','cpu_extra','inter_idle','inter_extra','access','wireless'))
        assert total == pytest.approx(float(row['e2e']), abs=1e-7)


def test_singleton_certificate_does_not_double_charge_a_chain():
    hw = dict(work_by_host_CU=[[1.,1.], [1.,1.]], cpu_CU_s=[1.,1.])
    arrivals = np.zeros(3)
    x = np.eye(2, dtype=bool)
    assert _bound(hw, x, [0,1], arrivals)['unavoidable_at_least'] == 2
    assert _bound(hw, ~np.zeros_like(x), [0,1], arrivals)['unavoidable_at_least'] == 0
