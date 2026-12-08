from copy import deepcopy
from itertools import product
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest
import torch

from edge_joint.adaptive_training import decode_placement
from research.D_LEARNED.policy import DirectMatrixPolicy, decode_scores, install


def world(sizes, capacities):
    sizes, capacities = np.asarray(sizes, float), np.asarray(capacities, float)
    stages, nodes = len(sizes), len(capacities)
    w = SimpleNamespace(c=SimpleNamespace(n=nodes), nodes=np.column_stack((np.ones(nodes), capacities)),
                        stages=np.column_stack((np.zeros((stages, 3)), sizes)))
    return SimpleNamespace(K=stages, N=nodes, spec=sizes, capacity=capacities, w=w)


def test_every_legal_matrix_can_be_selected_and_no_legacy_decoder_runs():
    env = world([(1, 1), (1, 2)], [(2, 3), (1, 2), (2, 3)])
    cfg = SimpleNamespace(d_actor="direct-matrix")
    reachable = 0
    with patch("edge_joint.adaptive_training.decode", side_effect=AssertionError("Legacy decoder ran")):
        for bits in product((False, True), repeat=env.K * env.N):
            matrix = np.array(bits).reshape(env.K, env.N)
            if not matrix.any(axis=1).all() or np.any(matrix.T @ env.spec > env.capacity):
                continue
            result = decode_placement(cfg, env, np.where(matrix, 1., -1.).flatten(), 3)
            assert np.array_equal(result.matrix, matrix)
            reachable += 1
    assert reachable > 20


def test_exact_coverage_and_threshold_only_after_coverage():
    env = world([(1, 1), (2, 3)], [(2, 3), (1, 1)])
    # Highest-scoring (0,0) prevents coverage. Stage 1 must have node 0.
    scores = np.array([[4., 2.], [3., 1.]])
    result = decode_scores(env, scores)
    assert result.coverage_fallback
    assert result.matrix.tolist() == [[False, True], [True, False]]
    with pytest.raises(ValueError, match="No legal layout"):
        decode_scores(world([(3,3), (3,3)], [(3,3)]), np.ones(2))

    env = world([(1, 1)] * 2, [(2, 2)] * 2)
    assert decode_scores(env, np.ones(4)).matrix.all()
    for tie in (0, -1):
        assert decode_scores(env, np.full(4, tie)).matrix.tolist() == [[True, False], [True, False]]
    for invalid in ([1,2,3], [0,0,0,np.nan]):
        with pytest.raises(ValueError, match="finite score"):
            decode_scores(env, invalid)


def test_cell_identity_exact_gaussian_credit_and_finish_parameter():
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(123)
        actor = DirectMatrixPolicy(2, 3)
    base = torch.zeros(2, 3, actor.feature_dim)
    before = actor.mean_from_features(base)
    # With identical observed resources the initial tie-breaking biases are random parameters.
    assert len(before.unique()) == 6
    idx = 4
    with torch.no_grad():
        actor.cell_bias[1,1] += 3.
    delta = actor.mean_from_features(base).detach() - before.detach()
    assert torch.allclose(delta, 3 * torch.nn.functional.one_hot(torch.tensor(idx), 6).float())
    sigma = .4
    mean = actor.mean_from_features(base)
    sample = mean.detach() + sigma * torch.arange(1, 7)
    distribution = torch.distributions.Normal(mean, sigma)
    distribution.log_prob(sample).sum().backward()
    expected = (sample-mean.detach()) / sigma**2
    assert torch.allclose(actor.cell_bias.grad.flatten(), expected)
    assert torch.allclose(actor.finish.grad, -expected.sum())
    with torch.no_grad():
        actor.finish += 2.
    assert torch.allclose(actor.mean_from_features(base), mean.detach()-2.)
    assert actor.mean_from_features(base.expand(4,-1,-1,-1)).shape == (4,6)


def test_restore_switches_actor_and_preserves_learned_scheduler():
    from edge_joint.matched_service import Learners
    from research.S_LEARNED.joint import enable_outcome

    a = Learners(20261113)
    enable_outcome(a)
    legacy_columns = deepcopy(a.state())
    original_hashes = a.hashes()
    install(a)
    direct = deepcopy(a.state())
    assert set(direct) == set(legacy_columns) | {"d_architecture"}
    assert a.hashes()["D"] != original_hashes["D"]
    assert all(a.hashes()[k] == v for k,v in original_hashes.items() if k != "D")
    b = Learners(20261113)
    b.restore(direct)
    assert b.hashes() == a.hashes() and b.cfg.d_actor == "direct-matrix"
    b.restore(legacy_columns)
    assert b.hashes() == original_hashes and b.cfg.d_actor == "structured"
