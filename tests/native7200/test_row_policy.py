"""V3 score and gradient checks without physical rollouts or MILP solves."""
from io import BytesIO

import pytest
import torch

from edge_d.row_policy import RowPolicy
from edge_joint.native7200.validation.urban_profile import city_profile
from edge_joint.native7200.validation.urban_value import cold
from edge_joint.native7200.validation.urban_value_step import assert_equal, fresh


@pytest.fixture
def state():
    return cold(city_profile()['hardware'])


@pytest.mark.parametrize('seed', (15, 16))
def test_row_initialization_exact(seed, state):
    base, _, scale = fresh(seed, state)
    old = base.scores(state).double()
    policy = RowPolicy(base, state)
    initial = policy.scores(state)
    assert torch.equal(initial, old)
    assert torch.equal(initial-scale.offset, old-scale.offset)
    assert policy.initial.shape == policy.b.shape == (28,)
    assert policy.b.dtype == policy.initial.dtype == torch.float64
    assert policy.b.requires_grad and not policy.initial.requires_grad
    assert sum(p.numel() for p in policy.parameters()) == 160769+28
    with torch.no_grad():
        assert torch.equal(policy.scores(state), old)


def test_projected_gradient_and_stage_sums(state):
    base, _, _ = fresh(15, state)
    policy = RowPolicy(base, state)
    h = torch.randn((28, 32), dtype=torch.double, generator=torch.Generator().manual_seed(1))
    params = tuple(base.parameters())
    actual = torch.autograd.grad((policy.scores(state)*h).sum(), (*params, policy.b))
    expected = torch.autograd.grad((base.scores(state).double()*(h-h.mean(1, True))).sum(), params)
    for a, e in zip(actual[:-1], expected, strict=True):
        torch.testing.assert_close(a, e, rtol=0, atol=0)
    assert torch.equal(actual[-1], h.sum(1))
    # A constant within each row must only update that row's offset.
    r = torch.arange(28, dtype=torch.double)
    grads = torch.autograd.grad((policy.scores(state)*r[:,None]).sum(), (*params, policy.b))
    assert all(torch.count_nonzero(v)==0 for v in grads[:-1])
    assert torch.equal(grads[-1], 32*r)


def test_row_step_and_checkpoint(state):
    def learner(seed):
        policy = RowPolicy(fresh(seed, state)[0], state)
        return policy, torch.optim.Adam(policy.parameters(), lr=.0003)

    policy, opt = learner(16)
    frozen = policy.initial.clone()
    (policy.scores(state)**2).sum().backward()
    opt.step()
    assert torch.equal(frozen, policy.initial)
    assert 0 < policy.b.abs().max() <= .0003+1e-8
    torch.testing.assert_close(policy.scores(state).mean(1), frozen+policy.b, atol=1e-15, rtol=0)
    payload = BytesIO()
    torch.save((policy.state_dict(), opt.state_dict()), payload)
    payload.seek(0)
    weights, optimizer = torch.load(payload, weights_only=True)
    restored, other = learner(15)
    restored.load_state_dict(weights)
    other.load_state_dict(optimizer)
    assert_equal(policy.state_dict(), restored.state_dict())
    assert_equal(opt.state_dict(), other.state_dict())
    assert torch.equal(policy.scores(state), restored.scores(state))
