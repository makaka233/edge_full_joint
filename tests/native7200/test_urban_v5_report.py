"""Validate checkpoint identities, accounting and complete V5 contrast sets."""
from itertools import product
import json

import pytest

from edge_joint.native7200.paths import RESULTS
from edge_joint.native7200.validation import urban_v5_report as report


def test_registered_v5_budget_and_checkpoint_weights():
    data = {}
    for s,d,label in product(report.SEEDS,report.CASES,report.SNAPSHOTS):
        first = d==20271901
        row = dict(arrived=3,completed=2 if first else 3,timeouts=int(first),
                   completed_ms=500 if first else 300,penalized_ms=12500/3 if first else 300,
                   reward=-10 if first else -5,holding=1,switch=0,total_cost=1,replicas=150,
                   p99_completed_ms=700 if first else 400,end_active=1,tail_active=0)
        data[s,d,label] = (row,)
    assert len(data)==28 and set(report.CASES.items())=={(20271901,(48,3)),(20271902,(53,6))}
    summary = list(report._summarize(data))
    assert [r['checkpoint'] for r in summary]==['I0','A1','A4','A8','B1','B4','B8']
    for r in summary:
        assert r['weighted_completed_ms']==380
        assert r['weighted_penalized_ms']==pytest.approx(13400/6)
        assert r['mean_path_reward']==-7.5 and r['timeouts']==2
        assert (r['p99_min_ms'],r['p99_max_ms'])==(400,700)


@pytest.mark.parametrize('change', [
    {'version':'2'}, {'mode':'high'}, {'draw':'840000'}, {'model':'new'},
    {'matrix_sha256':'other'}, {'mean_sha256':'changed'}, {'mean_gap_bits':'1'}
])
def test_identity_consistency_across_tapes(change):
    row = dict(seed='15',policy='B',version='8',arm='s15_B_v8',model='model',draw='',
               mode='mean',mean_sha256='mean',matrix_sha256='matrix',demand='20271901')
    seen = {}
    assert report._identity(row,20271901,seen)==(15,20271901,'B8')
    assert row['mean_gap_bits']=='0'
    row.update(demand='20271902',**change)
    with pytest.raises(ValueError,match='frozen policy'):
        report._identity(row,20271902,seen)


def test_real_trace_detects_reliability_loss():
    # The V4 trace is a counterexample to using a reward-only criterion.
    root = RESULTS/'URBAN_D_VALUE_V4_20261213/run'
    folder = root/'20271501'
    plans,check,inp = [json.loads((folder/f'{k}.json').read_bytes())
                       for k in ('plans','verified','input')]
    services = report._rows(folder/'services.csv')
    rows = report._rows(root/'summary.csv')
    paths = []
    for p in ('L','H'):
        name = f's16_{p}_mean'
        row = next(r for r in rows if r['demand']==folder.name and r['arm']==name)
        paths.append(report._path(folder,row,plans[name],check['arms'][name],
                                  services,inp['records'],report.city_profile()))
    pair,by_service = report._pair(*paths,'L-H')
    assert pair['reward']>0 and pair['penalized_ms']<0 and not pair['passes']
    assert pair['timeouts']==sum(v['timeouts'] for v in by_service)==33
    assert pair['changed_bits']==121 and len(by_service)==10


def test_all_requested_contrasts(monkeypatch):
    assert {'B8-I0','A8-I0','B8-A8','B8-B1','B8-B4'} <= set(report.CONTRASTS)
    keys = set(product(report.SEEDS,report.CASES,report.SNAPSHOTS))
    monkeypatch.setattr(report,'_pair',lambda x,y,c:(x,y,c))
    pairs = list(report._comparisons({k:k for k in keys}))
    assert len(set(pairs))==len(pairs)==4*len(report.CONTRASTS)
    for x,y,c in pairs:
        assert x[:2]==y[:2] and c==x[2]+'-'+y[2]


def test_registered_decision_is_seed_specific_and_arrival_weighted():
    data = {}
    for s,d in product(report.SEEDS,report.CASES):
        count = 100 if d==20271901 else 900
        data[s,d,'B1'] = (dict(arrived=count,penalized_ms=1000,reward=-40,timeouts=1),)
        cost = 600 if d==20271901 else (1060 if s==16 else 900)
        data[s,d,'B8'] = (dict(arrived=count,penalized_ms=cost,reward=-.04*cost,timeouts=1),)
    counts = {'B8-I0':4, 'B8-A8':4}
    result = report._decision(data,counts)
    failed = result['B8_minus_B1']['16']
    assert result['B8_minus_B1']['15']['passes'] and not failed['passes']
    assert failed['delta']['weighted_penalized_ms']==14 and failed['delta']['mean_path_reward']>0
    assert not result['sustained'] and not result['accepted']
    row = data[16,20271902,'B8'][0]
    row.update(penalized_ms=990,reward=-39.6,timeouts=2)
    assert not report._decision(data,counts)['accepted']
    row.update(timeouts=1,reward=-56)
    assert not report._decision(data,counts)['accepted']  # Equal mean reward
    row.update(reward=-39.6)
    assert report._decision(data,counts)['accepted']
    for contrast in counts:
        rejected = report._decision(data,{**counts,contrast:3})
        assert rejected['sustained'] and not rejected['accepted']
        assert not rejected['primary'][contrast]
