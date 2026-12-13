"""Synthetic V6 panels only. No model, simulator, or holdout files needed."""
import csv
import json

import pytest

from edge_joint.native7200.validation.urban_v6_metrics import evaluate


def _rows():
    return [dict(demand=20272001 + i, slot=(i // 2) * 3, seed=17 + j // 6, arm=f'a{j:02d}',
                 arrived=100, timeouts=int(j < 2), reward=j, q32=0., q64=-j, q128=j, q256=j,
                 blind=j // 2, isolated=j, matrix_sha256=str(j), request_sha256=str(i))
            for i in range(8) for j in range(12)]


def test_pairing_denominators_ties_and_regret(tmp_path):
    report = evaluate(_rows()[::-1], tmp_path)
    assert report['primary'] == 'q128' and report['passed']
    assert json.loads(json.dumps(report, allow_nan=False)) == report
    models = report['metrics']
    full = models['q128']['all']
    assert full['pairs'] == full['clear_pairs'] == 8 * 66
    assert full['severe_pairs'] == 8 * 2 * 10
    assert full['severe_accuracy'] == full['accuracy'] == full['clear_accuracy'] == 1.
    assert full['rho'] == pytest.approx(1.)
    assert full['regret'] == 0.
    assert models['q128']['seed18']['pairs'] == 8 * 15
    assert models['q128']['seed18']['severe_accuracy'] is None
    assert models['q128']['slot6']['pairs'] == 2 * 66
    assert models['q32']['all']['accuracy'] == .5
    assert models['q32']['all']['rho'] == 0.
    assert models['q32']['all']['regret'] == 5.5
    assert models['q64']['all']['rho'] == pytest.approx(-1.)
    assert models['q64']['all']['regret'] == 11.
    assert models['blind']['all']['regret'] == .5
    assert models['blind']['all']['accuracy'] == pytest.approx(63 / 66)
    with (tmp_path / 'pairs.csv').open(encoding='utf-8') as f:
        pairs = list(csv.DictReader(f))
    assert len(pairs) == 528
    assert sum(p['seed_a'] != p['seed_b'] for p in pairs) == 8 * 36
    assert float(pairs[0]['delta_reward']) == float(pairs[0]['delta_q128']) == -1.
    with (tmp_path / 'metrics.csv').open(encoding='utf-8') as f:
        assert len(list(csv.DictReader(f))) == 6 * 7


def test_reversals_and_clear_bounds(tmp_path):
    rows = _rows()
    for r in rows:
        # Four large positives, one large negative, three small negatives for each pair.
        if r['demand'] >= 20272005:
            r['reward'] *= -1 if r['demand'] == 20272005 else -.001
    result = evaluate(rows, tmp_path)
    assert not result['passed']
    bound = result['bounds']['all']
    assert bound['matrix_accuracy'] == .5 and bound['slot_accuracy'] == 1.
    assert bound['matrix_clear_accuracy'] == .8 and bound['slot_clear_accuracy'] == 1.
    assert result['metrics']['q128']['all']['clear_pairs'] == 5 * 66
    assert result['metrics']['q128']['all']['rho'] == pytest.approx(0.)


def test_tolerance_and_empty_clear_set_block_promotion(tmp_path):
    rows = _rows()
    for r in rows:
        i = r['reward']
        r['reward'] = 1e-10 if i == 1 else i * .001
        r['q128'] = 2 + 5e-11 if i == 3 else i
    result = evaluate(rows, tmp_path)
    assert not result['passed']
    full = result['metrics']['q128']['all']
    assert full['pairs'] == 8 * 65 and full['accuracy'] == pytest.approx(64.5 / 65)
    assert full['clear_accuracy'] is None
    assert result['bounds']['all']['slot_clear_accuracy'] is None


def test_slot_gate_even_when_global_and_seed_gates_pass(tmp_path):
    rows = _rows()
    for r in rows:
        if r['slot'] == 9:
            # 34 of 66 inversions, equally distributed across the two seeds.
            rank = [7, 5, 6, 8, 9, 10, 2, 0, 1, 3, 4, 11][r['reward']]
            r['q128'] = rank
    report = evaluate(rows, tmp_path)
    assert not report['passed']
    metrics = report['metrics']['q128']
    assert metrics['slot9']['accuracy'] < .50
    for group in ('all', 'seed17', 'seed18'):
        assert metrics[group]['clear_accuracy'] >= .85
        assert metrics[group]['rho'] >= .60


@pytest.mark.parametrize('changes', [
    {'request_sha256': 'drift'}, {'matrix_sha256': 'drift'}, {'arm': 'a01'},
    {'demand': 20271801}, {'arrived': 99}, {'timeouts': 101}, {'reward': float('inf')},
    {'q256': float('nan')}, {'seed': 19}, {'slot': 6},
])
def test_malformed_holdout_rejected_before_writing(changes, tmp_path):
    rows = _rows()
    rows[0].update(changes)
    with pytest.raises(ValueError):
        evaluate(rows, tmp_path)
    assert not list(tmp_path.iterdir())
