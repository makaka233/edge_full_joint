"""Exercise public ledger replay against a real, previously sealed four-GS trace."""
import json
from itertools import product

import pytest

from edge_joint.native7200.paths import RESULTS
from edge_joint.native7200.validation import urban_v4_report as report


def _archived(policy):
    source = RESULTS/'URBAN_D_VALUE_V3_20261213/physical'
    folder = source/'20271401'
    name = f's15_{policy}_mean'
    row = next(r for r in report._rows(source/'summary.csv')
               if r['arm']==name and r['demand']==folder.name)
    plans, check, inp = [json.loads((folder/f'{key}.json').read_bytes())
                         for key in ('plans', 'verified', 'input')]
    return (folder, row, plans[name], check['arms'][name], report._rows(folder/'services.csv'),
            inp['records'], report.city_profile())


def test_paired_path_and_strict_criterion():
    before, after = [report._path(*_archived(p)) for p in ('I', 'B')]
    pair, services = report._pair(after, before, 'B-I')
    assert pair['passes'] and pair['changed_bits']==127
    assert pair['same_stage_moves'] == 63 and pair['count_changes']==1
    assert pair['timeouts']==-68 and len(services)==10
    assert sum(r['weighted_ms'] for r in services) == pytest.approx(pair['penalized_ms'])
    assert not report._pair(before, after, 'I-B')[0]['passes']
    assert not report._pair(before, before, 'I-I')[0]['passes']
    before[0]['draw'] = '840001'
    with pytest.raises(ValueError, match='Unpaired'):
        report._pair(after, before, 'B-I')


@pytest.mark.parametrize('fault', ['layout', 'reward', 'service', 'clock', 'arrival'])
def test_ledger_corruption(fault):
    args = _archived('I')
    _, row, plan, cert, services, records, _ = args
    if fault == 'layout':
        plan[-1] = ''
    elif fault == 'reward':
        row['reward'] = cert['reward'] = 0
    elif fault == 'service':
        next(r for r in services if r['arm']==row['arm'])['completed'] = '0'
    elif fault == 'clock':
        cert['per_period_ms'][1]['cpu'] += 1
    else:
        records[1]['count'] += 1
    with pytest.raises(ValueError):
        report._path(*args)


def test_crossed_budget_and_weighting():
    keys = list(product(report.SEEDS, report.CASES, report.POLICIES, report.MODES))
    assert len(keys)==36 and set(report.CASES.values())=={(41,3,840000),(46,6,840001)}
    paths = [{'completed':2, 'arrived':3, 'completed_ms':500, 'penalized_ms':12500/3},
             {'completed':3, 'arrived':3, 'completed_ms':300, 'penalized_ms':300}]
    assert report._weighted(paths,'completed_ms','completed') == 380
    assert report._weighted(paths,'penalized_ms','arrived') == pytest.approx(13400/6)
