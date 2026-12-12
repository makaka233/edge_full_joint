"""Independent checks for fixed-count, host-aware path references."""
from itertools import product
import numpy as np
import pytest

from edge_joint.native7200.validation import urban_position as audit
from edge_joint.native7200.validation.urban_position_paths import Paths, chain_times, winner, score_difference


@pytest.mark.parametrize('mode', list('CNJU'))
def test_path_minimum_matches_every_route(mode):
    rng = np.random.default_rng(348)
    cpu = rng.uniform(.03, .35, (3,4))
    links = rng.uniform(.01,.15,(3,4,4))
    xs = rng.random((16,3,4))>.5
    xs[:,:,0] = True
    path = chain_times(xs,[0,1,2],cpu,links,mode)
    for i,x in enumerate(xs):
        for ap in range(4):
            best = min(sum((0 if mode=='N' else cpu[s,j]) +
                           (0 if mode=='C' else links[s,route[s-1] if s else ap,j])
                           for s,j in enumerate(route))
                       for route in product(*map(np.flatnonzero,x)))
            assert path[i,ap] == pytest.approx(best, abs=1e-12)


def test_history_isolated_and_duplicate_batch_scoring():
    _,city,receipt,seals = audit.inputs()
    hw = city['hardware']
    name = 'check/s14_day23_p0.json'
    row = audit.json.loads(audit._sealed(audit.PREVIOUS/name,seals[name]))
    a,b = [audit.matrix(v) for v in row['Q'][:2]]
    values = []
    for day,key in audit.CASES:
        count, meta = audit.history(city, receipt, day, key)
        assert meta['day'] == day-14
        paths = Paths(hw,count)
        result = {}
        for mode in 'CNJU':
            scores = paths.score(np.stack([a,b,a]),mode)
            assert scores[0] == scores[2]
            assert scores[1] == pytest.approx(paths.score(b[None],mode)[0])
            result[mode] = scores
        assert (result['J']+1e-9 >= result['C'] + result['N']).all()
        values.append(result)
    np.testing.assert_array_equal(values[0]['U'],values[1]['U'])
    assert not np.array_equal(values[0]['J'],values[1]['J'])


def test_tie_stays_or_fewest_changes_in_order():
    seq = np.array([[0,0,0],[0,1,1],[0,0,1],[0,1,0]],dtype=bool)[:,None]
    assert winner(seq,np.array([1.,1.-1e-10,1.,1.])) == (0,4)
    assert winner(seq,np.array([2.,1.,1.,1.])) == (2,3)


def test_row_component_and_bounds():
    q = np.eye(3,dtype=bool)
    alt = np.roll(q,1,1)
    z = q*2 + np.array([3,9,12])[:,None] + np.arange(3)
    d = score_difference(q,alt,z)
    assert d['host_component']==0 and d['interaction_component']==6
    with pytest.raises(ValueError,match='above'):
        score_difference(alt,q,z)
    with pytest.raises(ValueError,match='counts'):
        score_difference(q|alt,alt,z)


def test_missing_cases_block_execution(tmp_path):
    audit.dump(tmp_path/'plan.json',dict(status='verified',groups=8,layouts=40,hashes={}))
    with pytest.raises(ValueError,match='Incomplete'):
        audit.select(tmp_path, {}, {}, {})


def test_criterion_and_identical_layout():
    rows = []
    for day, key in audit.CASES:
        for name in ['ref'] + [f's{s}_{a}_{m}' for a in audit.ARMS for s,m in audit.GROUPS]:
            better = '_J_' in name
            rows.append(dict(day=day,key=key,arm=name,arrived=1,replicas=2,request_sha256='a',
                             main_external_sha256='b',matrix_sha256=str(better),reward_raw=int(better),
                             penalized_ms=500-10*better,p99_completed_ms=500,timeouts=0,
                             cpu=20,wireless=1,access=1,inter=1,penalty=0,holding=.2))
    cases = list(audit.pairs(rows))
    assert len(cases)==56
    assert all(p['passed']==p['pair'].startswith('J') for p in cases)
    for r in rows:
        if '_J_' in r['arm']:
            r['p99_completed_ms'] += 1
    assert not any(p['passed'] for p in audit.pairs(rows))
