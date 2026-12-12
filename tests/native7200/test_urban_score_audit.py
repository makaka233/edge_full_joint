"""Invariants for the frozen-intercept experiment. No city solves or physics."""
import json

import pytest
import torch

from edge_d.graph_action import DELTA, FeasibleHead
from edge_d.score_calibration import StartupScale
from edge_joint.native7200.validation.urban_score_audit import check_shift, selected, summarize
from scripts import native_7200s


def test_cold_constants_are_detached_and_match_pair_scale():
    x = torch.tensor([[1., 2., 3.], [-2., 2., 4.]], requires_grad=True)
    scale = StartupScale.fit(x)
    pairs = torch.combinations(torch.arange(3)).T
    diffs = x.detach()[:, pairs[0]] - x.detach()[:, pairs[1]]
    assert 2 * scale.sigma**2 == pytest.approx(float(diffs.square().mean()))
    assert abs(scale.offset - float(x.detach().double().mean())) <= DELTA
    assert scale.offset % (2 * DELTA) == 0
    assert scale.parameters('A') == (0., .5)
    assert scale.parameters('B') == (scale.offset, .5)
    assert scale.parameters('C') == (0., scale.sigma)
    assert scale.parameters('D') == (scale.offset, scale.sigma)
    with pytest.raises(ValueError):
        StartupScale.fit(torch.ones(2, 3))
    with pytest.raises(ValueError):
        scale.parameters('best')


@pytest.mark.parametrize('sign', [-1., 1.])
def test_shift_does_not_filter_samples_or_cancel_future_intercept(sign):
    head = FeasibleHead([[1, 1]], [[1, 1]] * 3)
    x = torch.tensor([[1., 2., 3.]]) * sign
    scale = StartupScale.fit(x)
    trained_bias = torch.tensor(.25, requires_grad=True)
    future = x + trained_bias
    for a, b in [('A','B'), ('C','D')]:
        draws = [scale.propose(head, future, arm, generator=torch.Generator().manual_seed(7))
                 for arm in (a, b)]
        check_shift(*draws, scale.offset)
        assert float(draws[1].mean.detach().mean()) == pytest.approx(.25)
        grad = torch.autograd.grad(draws[1].log_density, trained_bias)[0]
        assert torch.isfinite(grad) and grad != 0


def test_even_grid_translation_preserves_half_grid_ties():
    x = torch.tensor([[-.5, 1.5, 2.5]], dtype=torch.float64) * DELTA
    head = FeasibleHead([[1,1]], [[1,1]]*3)
    scale = StartupScale.fit(x)
    check_shift(scale.propose(head,x,'A'), scale.propose(head,x,'B'), scale.offset)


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
