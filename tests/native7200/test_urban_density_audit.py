"""Matched density controls must not change the candidate's support."""
from itertools import product

import numpy as np
import pytest
import torch

from edge_d.density_head import DensityHead
from edge_d.graph_action import DELTA
from edge_joint.native7200.validation import urban_density_audit as audit


def test_control_maximizes_original_score_at_realized_total_only():
    head = DensityHead([[1, 1], [1, 1]], [[2, 1], [2, 2], [2, 2]])
    z = torch.tensor([[.41, .42, .4], [-.01, -.02, -.03]])
    q = head(z)
    m = audit.matched(head, q)
    count = q.solution.matrix.sum()
    feasible = [x for bits in product((0, 1), repeat=6)
                if (x := np.reshape(bits, (2, 3))).sum() == count
                and x.any(1).all() and x[:, 0].sum() <= 1]
    assert m.solution.objective == max((np.rint(z.numpy()/DELTA)*x).sum() for x in feasible)
    assert m.solution.matrix.sum() == count and m.latent is q.latent
    assert head(torch.full_like(z, -9.)).solution.matrix.sum() == 2
    assert head(torch.full_like(z, 9.)).solution.matrix.sum() == 5


def test_only_complete_verified_cases_reach_physics(tmp_path):
    audit.save(tmp_path/'summary.json', dict(status='verified', actions={'Q':60, 'M':8}, hashes={}))
    with pytest.raises(ValueError, match='Unverified'):
        audit.selected(tmp_path)


def test_no_experimental_input_drift_or_implicit_training(tmp_path, monkeypatch):
    q = audit.identity()
    assert q['sigma'] == .5 and q['optimizer_steps'] == 0 and q['q_limit_s'] == 30
    assert 'edge_d/density_head.py' in q['source_sha256']
    monkeypatch.setattr(audit, 'ROOT', tmp_path/'authorized')
    with pytest.raises(ValueError, match='fresh folder'):
        audit.run(tmp_path, None)
