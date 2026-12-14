"""D01 algebra, zero-arrival native identity and negative controls. No GS."""
from dataclasses import replace
import itertools
from types import SimpleNamespace

import numpy as np
import pytest
import torch

import main
from agents.deployment.actor import DeploymentActor, DeploymentCritic
from agents.deployment.parallel import ParallelPlacement
from comparison.d01 import (
    contention, initial_state, inverse_example, verify_actor, verify_credit, verify_gradient,
)
from simulation.demand import H
from simulation.environment import Runner
from simulation.reward import holding_cost, legal, switch_cost
from simulation.topology import placement_state
from training.deployment import (
    CohortCredit, block_target, independent_return, joint_losses, pair_loss,
    paired_proposals, phase, submit,
)


def generator(seed):
    return torch.Generator().manual_seed(seed)


@pytest.fixture
def setup():
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(13)
        actor = DeploymentActor(d=16, layers=1)
    r = Runner()
    obs = initial_state(r)
    first = submit(r, None, actor.propose(obs))
    return r, actor, obs, first.layout


def test_launcher_is_scoped_and_fresh(tmp_path, monkeypatch):
    monkeypatch.setattr(main, "RESULTS", tmp_path)
    target = tmp_path / 'D01' / 'run'
    argv, _, output = main.command_for('d01', ['--output', str(target)])
    assert 'comparison.d01' in argv and output == target
    assert main.main(['d01', '--dry-run', '--output', str(target)]) == 0
    assert not target.exists()
    target.mkdir(parents=True)
    with pytest.raises(SystemExit):
        main.main(['d01', '--output', str(target)])


@pytest.mark.parametrize('a,b', [
    ([[1, 2], [2, 1]], [[1, 2], [2, 1]]),
    ([[2, 2]]*3, [[2, 2], [2, 2], [1, 1]]),
    ([[0, 2]], [[2, 2]]),
])
def test_unsupported_proof_domain_rejected(a, b):
    with pytest.raises(ValueError):
        ParallelPlacement(a, b)


def test_nested_support_with_shared_and_single_witnesses():
    a = np.array([[3., 2.], [2., 2.], [1., 1.], [1., 1.]])
    b = np.array([[4., 3.], [3., 2.], [2., 2.], [1., 1.]])
    d = ParallelPlacement(a, b)
    examples = []
    for homes in itertools.product(range(4), repeat=4):
        x = np.eye(4, dtype=bool)[list(homes)]
        if (x.T @ a <= b).all():
            examples.append(x)
    z = torch.tensor(np.stack([inverse_example(x, d) for x in examples]))
    np.testing.assert_array_equal(d(z), examples)
    # The constructive support argument also requires a neighborhood.
    delta = torch.rand(z.shape, generator=generator(43))*.01
    np.testing.assert_array_equal(d(z+delta), examples)


def test_random_full_scale_ties_and_malformed_input():
    d = ParallelPlacement()
    assert d.groups.sum(1).tolist() == [16, 20, 32]
    z = torch.randn(2, 16, 1852, generator=generator(11))
    z[:, 0] = 0
    z[:, 1] = 1
    masks = d(z)
    assert masks.dtype == torch.bool and masks.shape == (2, 16, 28, 32)
    assert all(legal(x.numpy()) for x in masks.flatten(0, 1))
    assert torch.equal(masks[0, 3], d(z[0, 3]))
    for bad in (torch.zeros(896), torch.full((1852,), torch.nan)):
        with pytest.raises(ValueError):
            d(bad)


def test_closed_history_only_and_snapshot_isolation(setup):
    r, actor, _, old = setup
    history = [np.ones((32, 10), dtype=int)]
    dem = SimpleNamespace(period=2, macro_time=H, history=history, buffer=object())
    boundary = SimpleNamespace(time=H, physical_snapshot=r.physical_snapshot, read_layout=r.read_layout)
    obs = placement_state(boundary, old, dem)
    dem.buffer = np.ones(123)
    dem.counts = np.full((32, 10), 999999)
    second = placement_state(boundary, old, dem)
    assert torch.equal(actor(obs), actor(second))
    history[0][0, 0] += 5000
    assert obs.counts[0, 0, 0] == 1
    assert not torch.equal(actor(obs), actor(placement_state(boundary, old, dem)))
    with pytest.raises(ValueError):
        placement_state(r, old, dem)
    dem.history.append(history[0])
    with pytest.raises(ValueError):
        placement_state(boundary, old, dem)


def test_sparse_clock_and_gradient_contracts():
    assert verify_gradient()['error'] < 5e-5
    assert verify_actor()['finite_gradients']
    assert sum(phase(k)['propose'] for k in range(84)) == 21
    assert all(phase(k)['timing'] == (k >= 84) for k in range(168))
    for bad in (-1, 168):
        with pytest.raises(ValueError):
            phase(bad)


def test_keep_and_identical_redeploy_credit(setup):
    r, actor, obs, old = setup
    obs = replace(obs, old=torch.tensor(old).float())
    sample = actor.propose(obs, generator=generator(13))
    keep = submit(r, old, sample, lambda _: 'KEEP')
    assert keep.cost == holding_cost(old)
    np.testing.assert_array_equal(r.read_layout(), old)
    switch = submit(r, old, sample, lambda _: 'REDEPLOY')
    assert switch.cost == holding_cost(switch.layout) + switch_cost(old, switch.layout)
    same = submit(r, switch.layout, sample, lambda _: 'REDEPLOY')
    assert same.action == 'REDEPLOY' and not same.changed
    assert same.cost == holding_cost(same.layout)
    mean = actor(obs)
    for decision in (keep, switch, same):
        baseline = torch.tensor(-1., requires_grad=True)
        actor_loss, _ = joint_losses(mean, decision, baseline, -2.)
        gradient = torch.autograd.grad(actor_loss, mean)[0]
        torch.testing.assert_close(gradient, (sample.latent-sample.center)/sample.sigma**2)
        with pytest.raises(ValueError):
            joint_losses(mean+1, decision, baseline, -2.)
    assert r.time == 0


def test_tampering_does_not_install_candidate(setup):
    r, actor, obs, old = setup
    sample = actor.propose(obs, generator=generator(7))
    def malicious(x):
        x.setflags(write=True)
        x[0, 0] = ~x[0, 0]
        return 'REDEPLOY'
    with pytest.raises(ValueError):
        submit(r, old, sample, malicious)
    with pytest.raises(ValueError):
        submit(r, old, replace(sample, matrix=~sample.matrix | sample.matrix))
    np.testing.assert_array_equal(r.read_layout(), old)
    stats = contention(actor.decode, sample)
    assert stats['positive'] == stats['higher_or_tied']+stats['fractional']+stats['accepted']


def test_pair_orientation_stopping_and_frozen_behavior(setup):
    _, actor, obs, old = setup
    actor.eval()
    pair = paired_proposals(actor, obs, generator(123))
    mean = actor(obs)
    reverse = replace(pair, noise=-pair.noise, positive=pair.negative, negative=pair.positive)
    plus = pair_loss(mean, pair, -2., -3.)
    minus = pair_loss(mean, reverse, -3., -2.)
    torch.testing.assert_close(plus, minus)
    assert pair_loss(mean, pair, 1., 1.) == 0
    assert independent_return(old, [.2, .3], 2) == pytest.approx(-5-2*holding_cost(old))
    for invalid in (None, np.nan, np.inf):
        with pytest.raises(ValueError):
            pair_loss(mean, pair, invalid, 1.)
        with pytest.raises(ValueError):
            independent_return(old, [.3, invalid], 2)
    with pytest.raises(ValueError):
        pair_loss(mean+1, pair, -1., -2.)
    with pytest.raises(ValueError):
        DeploymentCritic(d=16)(obs, pair.positive)
    with pytest.raises(ValueError):
        DeploymentCritic(d=16, independent=True)(obs)


def test_cohort_tail_zero_arrivals_and_invalid_reopening():
    assert verify_credit()['error'] < 1e-9
    c = CohortCredit(1)
    assert c.record(0, [[2, 1, .25, .75]], 0.) == -5
    assert not c.settled
    for bad in ([[3, 0, 3, 0]], [[2, 0, .5, 0]], [[2, 0, 1, 1]]):
        with pytest.raises(ValueError):
            c.record(1, bad, 0.)
    with pytest.raises(ValueError):
        c.record(1, [[2, 0, 2, 0]], .01)
    assert c.record(1, [[2, 0, 2, 0]], 0.) == pytest.approx(-5/.99)
    assert c.settled
    with pytest.raises(ValueError):
        c.record(2, [[2, 1, 2, 0]], 0.)
    assert block_target([0, 0, 0, 0], 1.) == pytest.approx(.99**4)
