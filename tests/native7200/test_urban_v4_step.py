"""Synthetic labels for the noise intervention. No rollout, MILP or file writes."""
from dataclasses import replace
import json

import pytest
import torch

from edge_d.graph_action import Proposal, gaussian_log_density
from edge_joint.native7200.validation.urban_graph_audit import fingerprint
from edge_joint.native7200.validation.urban_value import cold, city_profile
from edge_joint.native7200.validation.urban_value_step import assert_equal, update
from edge_joint.native7200.validation.urban_v3_step import candidate
from edge_joint.native7200.validation.urban_v4_step import step


KEYS = tuple(range(830000, 830008))
RETURNS = [-1., -10., -6., -2., -8., -5., -2., -11.]


@pytest.fixture
def state():
    torch.set_num_threads(1)
    return cold(city_profile()['hardware'])


def samples(mean, sigma):
    actions = []
    for key in KEYS:
        noise = torch.randn(mean.shape, dtype=torch.double,
                            generator=torch.Generator().manual_seed(key))
        z = mean.detach().clone().add_(noise, alpha=sigma)
        actions.append(Proposal(None, mean, z, gaussian_log_density(mean, z, sigma)))
    return actions


@pytest.mark.parametrize('mode,arm', [('low', 'D'), ('high', 'B')])
def test_noise_aware_replay_and_kl(state, mode, arm):
    learner = candidate(16, state)
    model, opt, scale = learner
    offset, sigma = scale.parameters(arm)
    with torch.no_grad():
        mean = model.scores(state) - offset
        actions = samples(mean, sigma)
    record = step(learner, state, mode, KEYS, actions, RETURNS)
    json.dumps(record, allow_nan=False)
    assert record['baseline'] == [RETURNS[i ^ 1] for i in range(8)]
    assert record['sigma'] == sigma and record['score_variance'] == 1/sigma**2
    assert record['model_after'] == fingerprint(model) != record['model_before']
    assert record['raw_gradient_norm'] >= record['clipped_norm'] > 0
    assert record['clipped_norm'] <= 5.00001
    delta = model.scores(state).detach() - offset - mean
    assert record['shift']['latent_kl'] == pytest.approx(float(delta.square().sum())/(2*sigma**2))
    assert sum(record['shift']['shares'].values()) == pytest.approx(1.)
    replay = candidate(16, state)
    assert step(replay, state, mode, KEYS, actions, RETURNS) == record
    assert_equal(opt.state_dict(), replay[1].state_dict())
    with pytest.raises(ValueError, match='fresh'):
        step(learner, state, mode, KEYS, actions, RETURNS)

    if mode == 'high':
        old = candidate(16, state)
        scores = old[0].scores(state)
        legacy = update(old, scores, samples(scores-offset, sigma), RETURNS)
        assert all(record[k] == v for k, v in legacy.items())
        assert_equal(opt.state_dict(), old[1].state_dict())


def test_noise_identity_and_reciprocal_baselines(state):
    learner = candidate(15, state)
    model, opt, scale = learner
    mean = model.scores(state).detach() - scale.offset
    actions = samples(mean, scale.sigma)
    a = actions[0]
    for invalid in [replace(a, mean=mean+1), replace(a, latent=a.latent+1),
                    replace(a, log_density=a.log_density+1), replace(a, log_density=None)]:
        with pytest.raises(ValueError, match='density'):
            step(learner, state, 'low', KEYS, [invalid, *actions[1:]], RETURNS)
    for mode, keys in [('mean', KEYS), ('high', KEYS), ('low', KEYS[::-1]), ('low', KEYS[:4]*2)]:
        with pytest.raises(ValueError):
            step(learner, state, mode, keys, actions, RETURNS)
    assert not opt.state
    record = step(learner, state, 'low', KEYS, actions, [-2., -2., -4., -4., -1., -1., -8., -8.])
    assert record['raw_gradient_norm'] == record['parameter_step_norm'] == 0.
    assert record['model_before'] == record['model_after']
    assert record['shift']['latent_kl'] == 0.
