"""D02 unit and integration tests. No physical time or optimizer steps."""
import itertools

import numpy as np
import pytest
import torch

import main
from agents.deployment.actor import D02Actor, DeploymentActor
from agents.deployment.parallel import ParallelPlacement, ResidualPlacement
from comparison.d01 import initial_state, inverse_example
from comparison.d02 import explore, H, PAIRS, models
from simulation.demand import H as DEMAND_PERIOD
from simulation.environment import Runner
from simulation.reward import legal
from training.deployment import paired_proposals, pair_loss, submit, joint_losses


def test_physical_period_uses_integer_replay_boundaries():
    assert H == DEMAND_PERIOD == 7200
    assert len(range(30, H+1, 30)) == 240


def test_launch_has_no_physics_without_flag(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(main, 'RESULTS', tmp_path)
    for flag in ([], ['--physical']):
        assert main.main(['d02', '--dry-run', '--output', str(tmp_path/'D02/test'), *flag]) == 0
        text = capsys.readouterr().out
        assert 'comparison.d02' in text
        assert '"physical_execution_possible": ' + str(bool(flag)).lower() in text
    assert not list(tmp_path.iterdir())


def test_complete_tiny_support_and_arbitrary_batch_dims():
    decoder = ResidualPlacement([[2, 2], [1, 1], [1, 1]], [[3, 3], [2, 2], [1, 1]])
    candidates = np.array(list(itertools.product([False, True], repeat=9))).reshape(-1, 3, 3)
    masks = [x for x in candidates if x.any(1).all() and
             (x.T @ decoder.stage.numpy() <= decoder.node.numpy()).all()]
    assert len(masks) == 28
    z = torch.tensor(np.stack([inverse_example(x, decoder) for x in masks]))
    result = decoder(z.view(2, 2, 7, -1))
    np.testing.assert_array_equal(result.reshape(-1, 3, 3), masks)


def test_excluded_oversize_and_nearby_lower_scores_do_not_charge():
    # Third host has room for two small items, never the large one.
    d = ResidualPlacement([[3, 3], [1, 1], [1, 1]], [[3, 3], [3, 3], [2, 2], [2, 2]])
    x = np.eye(3, 4, dtype=bool)
    z = torch.tensor(inverse_example(x, d))
    z[-9::4] = torch.tensor([1., .999, .998], dtype=z.dtype)
    x[1:, 3] = True
    np.testing.assert_array_equal(d(z), x)


@pytest.mark.parametrize('budget', [[2, 4], [4, 2]])
def test_prefix_no_sequential_backfill_and_ties(budget):
    # At the fourth host 1 fits, 1+2 fails in one resource. The suffix stays
    # out even though a sequential knapsack heuristic could skip item two.
    d = ResidualPlacement([[1, 1], [2, 2], [1, 1]], [[4, 4]]*3 + [budget])
    x = np.eye(3, 4, dtype=bool)
    z = torch.tensor(inverse_example(x, d))
    z[-9::4] = 1.
    x[0, 3] = True
    np.testing.assert_array_equal(d(z), x)
    z[-5] = 0.
    x[2, 3] = True
    np.testing.assert_array_equal(d(z), x)


def test_original_bits_preserved_for_identical_latents():
    old, new = ParallelPlacement(), ResidualPlacement()
    rng = torch.Generator().manual_seed(705)
    for scale in (.01, .5, 1., 100.):
        z = scale*torch.randn(64, 1852, generator=rng)
        z[0] = 0.
        z[1] = 1.
        masks = new(z)
        assert not (old(z) & ~masks).any()
        assert all(legal(x.numpy()) for x in masks)
        assert int(masks[0].sum()) == 28  # No implicit minimum redundancy.
        for row in (0, 1, 2):
            assert torch.equal(masks[row], new(z[row]))


def test_factorial_initialization_and_coverage():
    obs = initial_state(Runner())
    state = torch.random.get_rng_state()
    group = models(13)
    assert torch.equal(state, torch.random.get_rng_state())
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(13)
        original = DeploymentActor()
    with torch.no_grad():
        z = original(obs)
        for name, actor in group.items():
            actual = actor(obs)
            assert torch.equal(actual[:-896], z[:-896])
            if name in ('base', 'residual'):
                assert torch.equal(actual, z)
            else:
                assert torch.equal(actual[-896:], z[-896:]+actor.extra_bias.flatten())
            assert torch.equal(actor.decode._scores(actual)[0], original.decode._scores(z)[0])
        assert torch.equal(original.propose(obs).matrix, group['base'].propose(obs).matrix)
        assert group['both'].propose(obs).matrix.sum() > 28


def test_quantity_explores_under_frozen_coverage_with_no_cpu_filter():
    obs = initial_state(Runner())
    actor = models(14)['both']
    z = actor.propose(obs).latent
    noise = torch.zeros(PAIRS, 1852)
    noise[:, -896:] = .5 * torch.randn(PAIRS, 896, generator=torch.Generator().manual_seed(8402))
    latents = z + torch.cat((noise, -noise))
    witnesses = actor.decode._scores(latents)[0]
    assert torch.equal(witnesses, witnesses[:1].expand_as(witnesses))
    masks = actor.decode(latents)
    result = explore(masks.numpy())
    assert result['unique_counts'] > 1 and result['pair_count_changes'] > 0
    assert len(result['stages_varying']) > 1
    z[-896:] = -1
    assert int(actor.decode(z).sum()) == 28


def test_d02_pair_and_joint_credit_and_engine_identity():
    r = Runner()
    obs = initial_state(r)
    actor = D02Actor(d=16, heads=4, layers=1, bias_seed=14)
    first = submit(r, None, actor.propose(obs))
    pair = paired_proposals(actor, obs, torch.Generator().manual_seed(51))
    sample = actor.propose(obs, generator=torch.Generator().manual_seed(51))
    assert torch.equal(pair.positive, sample.matrix)
    keep = submit(r, first.layout, sample, lambda x: 'KEEP')
    np.testing.assert_array_equal(r.read_layout(), first.layout)
    submit(r, first.layout, sample, lambda x: 'REDEPLOY')
    np.testing.assert_array_equal(r.read_layout(), sample.matrix.numpy())
    mean = actor(obs)
    synthetic = pair_loss(mean, pair, 1., -1.)
    grad = torch.autograd.grad(synthetic, actor.extra_bias, retain_graph=True)[0]
    torch.testing.assert_close(grad.flatten(), -2*pair.noise[-896:])
    loss, _ = joint_losses(mean, keep, torch.tensor(0.), -1.)
    loss.backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in actor.parameters())
    assert r.time == 0
