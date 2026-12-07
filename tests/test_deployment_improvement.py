import numpy as np
import pytest
import torch

from edge_joint.adaptive_training import matrix_hex
from research.DST_5040.deployment_improvement import collect, exploration_directions, layout_change


def test_exploration_groups_cover_every_joint_deployment_control_once():
    directions = dict(exploration_directions(28, np.random.default_rng(23)))
    columns = torch.stack(list(directions.values())).abs().sum(0)
    assert torch.equal(columns, torch.ones(92))
    assert directions['global_redundancy'][4] == 1
    assert directions['stage_node'][8:].reshape(28, 3)[:, :2].abs().sum() == 56
    assert directions['stage_redundancy'][8:].reshape(28, 3)[:, 2].abs().sum() == 28


def test_layout_change_counts_moves_only_within_the_same_stage():
    minus = np.array([[1, 0, 0, 0], [1, 1, 0, 0], [0, 0, 1, 0]], dtype=bool)
    plus = np.array([[1, 0, 0, 1], [0, 1, 0, 0], [0, 0, 0, 1]], dtype=bool)
    measured = layout_change({'matrix': matrix_hex(plus)}, {'matrix': matrix_hex(minus)}, 3, 4)
    assert measured == {'replica_difference_by_stage': [1, -1, 0], 'replacements_within_stage': 1}


def test_physical_deployment_update_rejects_evaluation_demand():
    with pytest.raises(ValueError, match='training demand'):
        collect(None, dict(split='holdout', part='test'), None, 2, 0, 0, None)


def test_online_deployment_checkpoint_preserves_head_moments_and_schedule(tmp_path):
    from types import SimpleNamespace
    from edge_d.placement import StructuredPlacementPolicy
    from research.DST_5040.deployment_improvement import (
        deployment_optimizer_state, head_optimizer, online_deployment_update,
        restore_deployment_optimizer,
    )

    original = SimpleNamespace(d=StructuredPlacementPolicy())
    assert deployment_optimizer_state(original) is None
    original.paired_d_optimizer = head_optimizer(original)
    for parameter in original.paired_d_optimizer.param_groups[0]['params']:
        parameter.grad = torch.ones_like(parameter)
    original.paired_d_optimizer.step()
    original.paired_d_updates = 1
    saved = deployment_optimizer_state(original)
    restored = SimpleNamespace(d=StructuredPlacementPolicy())
    restore_deployment_optimizer(restored, saved)
    assert restored.paired_d_updates == 1
    for parameter, copied in zip(original.paired_d_optimizer.state.values(),
                                 restored.paired_d_optimizer.state.values(), strict=True):
        assert all(torch.equal(parameter[k], copied[k]) for k in ('step', 'exp_avg', 'exp_avg_sq'))
    with pytest.raises(ValueError, match='duplicated'):
        online_deployment_update(restored, None, tmp_path, 0, 56)
    with pytest.raises(ValueError, match='disagrees'):
        restore_deployment_optimizer(restored, dict(saved, updates=2))
    restore_deployment_optimizer(restored, dict(saved, first_cycle=5))
    assert deployment_optimizer_state(restored)['first_cycle'] == 5
    with pytest.raises(ValueError, match='duplicated'):
        online_deployment_update(restored, None, tmp_path, 5, 56)
    restore_deployment_optimizer(restored, None)
    assert deployment_optimizer_state(restored) is None
