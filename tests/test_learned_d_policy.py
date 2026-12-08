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


def test_prior_free_scores_raw_inputs_draws_and_checkpoint_restore():
    from statistics import NormalDist
    from edge_joint.matched_service import Learners
    from research.D_LEARNED.policy import install_prior_free
    from research.S_LEARNED.joint import enable_outcome

    seed = 20261113
    legacy, neutral, selective = (Learners(seed) for _ in range(3))
    for learner in (legacy,neutral,selective):
        enable_outcome(learner,cold_start=True,cold_sampling='resident-count')
    install(legacy)
    install_prior_free(neutral)
    install_prior_free(selective,initial_active_probability=.25)
    for learner in (neutral,selective):
        actor = learner.d
        assert torch.equal(actor.cell_bias,legacy.d.cell_bias)
        for k in ('S_online','S_target','T','T_target'):
            assert learner.hashes()[k]==legacy.hashes()[k]
        dims = (actor.stages,actor.nodes,actor.feature_dim)
        x0,x1=torch.zeros(dims),torch.randn(dims)
        assert torch.equal(actor.mean_from_features(x0),actor.mean_from_features(x1))
        assert torch.equal(actor.mean_from_features(x1), (actor.cell_bias - actor.finish).flatten())
        assert actor.plan_feature_dim==legacy.d.plan_feature_dim
    assert selective.d.finish.item()==pytest.approx(-.75*NormalDist().inv_cdf(.25),abs=1e-7)

    # A factual Gaussian return changes trainable observations, per-cell logits and finish.
    with torch.no_grad():
        old_finish=selective.d.finish.item()
    x=torch.ones(dims)
    actions=selective.d.mean_from_features(x).detach()+.1
    loss=-torch.distributions.Normal(selective.d.mean_from_features(x),.5).log_prob(actions).sum()
    selective.dopt.zero_grad()
    loss.backward()
    selective.dopt.step()
    assert selective.d.finish.item()!=old_finish
    assert torch.count_nonzero(selective.d.skip.weight.grad).item()>0
    changed = deepcopy(selective.state())
    fresh = Learners(seed)
    fresh.restore(changed)
    assert fresh.hashes()==selective.hashes()
    assert fresh.d.specification()==changed['d_architecture']
    assert fresh.d.finish.item()==selective.d.finish.item()
    assert torch.equal(fresh.d.mean_from_features(x),selective.d.mean_from_features(x))
    fresh.restore(neutral.state())
    assert fresh.hashes()==neutral.hashes() and fresh.d.initial_active_probability==.5
    fresh.restore(legacy.state())
    assert fresh.cfg.d_actor=='direct-matrix' and fresh.hashes()==legacy.hashes()
    fresh.restore(changed)
    assert fresh.cfg.d_actor=='prior-free-matrix' and fresh.hashes()==selective.hashes()


def test_centered_initialization_is_not_a_runtime_constraint():
    from research.D_LEARNED.policy import center_initial_cell_scores, install_prior_free
    from edge_joint import matched_service as native

    native.install('multi')
    original = native.Learners(20261117)
    baseline = install_prior_free(original, initial_active_probability=.25)
    learner = native.Learners(20261117)
    actor = install_prior_free(learner, initial_active_probability=.25, centered_initial_scores=True)
    torch.testing.assert_close(actor.cell_bias, center_initial_cell_scores(baseline.cell_bias))
    torch.testing.assert_close(actor.cell_bias.std(), baseline.cell_bias.std())
    assert actor.cell_bias.mean(1).abs().max() < 1e-6
    assert actor.cell_bias.mean(0).abs().max() < 1e-6
    with torch.no_grad():
        actor.cell_bias[0] += 1.
        actor.finish.add_(.37)
    assert actor.cell_bias.mean(1)[0] > .99
    state = learner.state(include_scheduler_replay=False)
    recovered = native.Learners(20261117)
    recovered.restore(state)
    torch.testing.assert_close(recovered.d.cell_bias, actor.cell_bias)
    torch.testing.assert_close(recovered.d.finish, actor.finish)
    assert recovered.d.specification()['centered_initial_scores']
