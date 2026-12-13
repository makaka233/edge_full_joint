"""Invariants for the frozen-intercept experiment. No city solves or physics."""
import json
from hashlib import sha256

import pytest

from edge_joint.native7200.validation.urban_score_audit import ROOT, selected, summarize
from scripts import native_7200s


def test_zero_gs_gate_rejects_missing_or_changed_provenance(tmp_path):
    for status in ('fail','verified'):
        (tmp_path / 'summary.json').write_text(json.dumps(dict(status=status, actions=216, hashes={})))
        with pytest.raises(ValueError):
            selected(tmp_path)


def test_summary_deduplicates_cold_history_and_reports_exploration_loss():
    rows = []
    for seed in (13, 14):
        for day in (23, 26):
            for p in (0, 4, 8):
                base = dict(mean_hamming=float(p), marginal_error=1., pair_hamming=3.)
                candidate = dict(mean_hamming=0., marginal_error=.5, pair_hamming=2.)
                rows.append(dict(seed=seed, day=day, period=p, offset=1, sigma=.05,
                                 metrics=dict(A=base, B=base, C=candidate, D=candidate)))
    report = summarize(rows)
    assert report['13']['A']['mean_hamming'] == 4.8
    assert not report['14']['D']['aligned_without_diversity_loss']


def test_main_entry_labels_physics_only_by_explicit_selection(capsys):
    folder = 'runs/results/URBAN_D_SCORE_20261213/other'
    for opts in ([], ['--physics-from', folder]):
        native_7200s.main(['audit-d-score','--dry-run','--output',folder,*opts])
        result = json.loads(capsys.readouterr().out)
        assert result['physical_execution_possible'] == bool(opts)
        assert result['native_build_directory'] is None


def test_sealed_arms_agree_with_independent_frozen_replay():
    actions = selected(ROOT / 'completed')
    run = json.loads((ROOT / 'physical/physical.json').read_bytes())
    assert run['new_calls'] == 24 and run['references_reused'] == 2
    assert len(run['rows']) == run['gs'] == 26
    for day, mapping in actions.items():
        rows = [r for r in run['rows'] if r['day'] == day]
        assert len(rows) == 13 and {r['arm'] for r in rows} == set(mapping) | {'ref'}
        assert len({r['request_sha256'] for r in rows}) == 1
        for r in rows:
            if r['arm'] != 'ref':
                assert sha256(mapping[r['arm']]).hexdigest() == r['matrix_sha256']
            assert r['reward_raw'] == pytest.approx(-.01*r['penalized_ms']-r['holding'], abs=1e-10)
            assert r['switch'] == 0 and r['pending_target'] == 0
            assert r['arrived'] == r['completed'] + r['timeouts']
    assert all(r['identical_terminals'] for r in run['reference_checks'])


def test_reference_utilization_lives_in_file():
    for key in (20270211, 20270212):
        name = f'physics/{key}/ref.jsonl'
        initial = (ROOT / 'replay' / name).read_bytes()
        assert len(json.loads(initial)['utilization']) == 168
        assert initial == (ROOT / 'physical' / name).read_bytes()
