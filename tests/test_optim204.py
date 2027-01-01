"""Finite policy and finite audit laws. No simulator or training needed."""

from itertools import product
import json

import numpy as np
import pytest
import torch

from training.optim204 import Mix, Step, pair


def _law(t):
    # Choice 0 stops. Choice 1 admits one conditional draw.
    u, v = t.sigmoid()
    return {(0,): (torch.stack([1-u]).log(), 5.),
            (1, 0): (torch.stack([u, 1-v]).log(), 8.),
            (1, 1): (torch.stack([u, v]).log(), 1.)}


@pytest.mark.parametrize("split", [0, 1, 2])
def test_exact_prefix_and_suffix_gradient(split):
    theta = torch.tensor([.17, -.63], dtype=torch.double, requires_grad=True)
    baseline = torch.tensor(3., requires_grad=True)
    scale = torch.tensor(1., requires_grad=True)

    def expected(t):
        return sum(log.sum().exp() * c for log, c in _law(t).values())

    loss = 0.
    for (a, (la, ca)), (b, (lb, cb)) in product(_law(theta).items(), repeat=2):
        if a[:split] != b[:split]:
            continue
        k = min(split, len(a))
        weight = (la.sum() + lb[k:].sum()).exp().detach()
        loss += weight * pair(la, lb, k, ca * scale, cb * scale, baseline)
    loss.backward()
    assert baseline.grad is None and scale.grad is None
    exact = torch.autograd.grad(expected(theta), theta)[0]
    torch.testing.assert_close(theta.grad, exact, atol=1e-14, rtol=0)
    diff = torch.stack([(expected(theta + h) - expected(theta - h)) / 2e-5
                        for h in torch.eye(2, dtype=torch.double) * 1e-5])
    torch.testing.assert_close(theta.grad, diff, atol=1e-9, rtol=0)


@pytest.mark.parametrize("p", [1., .75, .5, .25])
def test_exact_audit_mean_and_variance(p):
    # Unequal nonzero means distinguish centered from raw residual moments.
    z = torch.tensor([[[1, 3], [2, 4], [7, 3]], [[5, -1], [2, 6], [1, -2]]],
                     dtype=torch.double)
    mix = Mix()
    mix.p, mix.beta = p, np.array([.5, -.25])
    truth = z[:, 2].mean(0)
    mean, var = 0., 0.
    for rows in product(range(2), repeat=4):
        s, m, h = z[list(rows)].unbind(1)
        for j, w in [(i, p/4) for i in range(4)] + [(None, 1-p)]:
            if not w:
                continue
            value = mix.combine(s, m, None if j is None else h[j], j)
            mean += w * value / 16
            var += w * (value-truth).square().sum() / 16
    torch.testing.assert_close(mean, truth, atol=1e-13, rtol=0)
    q = (z @ z.mT).mean(0)
    a = z - z.mean(0)
    c = (a @ a.mT).mean(0)
    r = torch.tensor([-.5, .25, 1.], dtype=torch.double)
    expected = c[2, 2]/4 + r @ (.75*c + (1/p-1)*q) @ r
    torch.testing.assert_close(var, expected, atol=1e-12, rtol=0)


def test_fit_and_audit_gate():
    mix, useless = Mix(), Mix()
    assert mix.p == 1 and not mix.beta.any()
    s, m = torch.eye(2, dtype=torch.double)
    zero = s * 0
    for n in range(32):
        assert mix.p == 1
        w = (-1)**n
        h = w * (3*s - 2*m)
        mix.observe(w*s, w*m, h, 1., 10.)
        useless.observe(zero, zero, h, 1., 10.)
    np.testing.assert_allclose(mix.beta, [3., -2.], atol=1e-6)
    assert mix.p == .25 and useless.p == 1
    with pytest.raises(ValueError):
        useless.combine(zero.repeat(4, 1), zero.repeat(4, 1), None, None)


def _module(value):
    m = torch.nn.Module()
    m.x = torch.nn.Parameter(torch.tensor([value], dtype=torch.double))
    return m


def test_kl_backtracks_independent_and_joint():
    actor, snap, learner = map(_module, [0., 0., .3])
    actor.value = _module(7.)

    def evaluate():
        x, y = actor.x.item(), snap.x.item()
        return x*x + abs(x)**3 + y*y, x - y

    opt = Step()
    info = opt.step(actor, snap, learner, torch.tensor([1., 0.], dtype=torch.double), evaluate)
    json.dumps(info, allow_nan=False)
    assert info["accepted"] and 0 < info["actor_kl"] <= .05
    assert 0 < info["sync_kl"] <= .01 and info["kl"] <= .05
    assert info["actor_backtracks"] and info["sync_backtracks"] == 2
    assert evaluate() == (info["kl"], info["loss"])
    assert actor.value.x.item() == 7. and learner.x.item() == .3
    torch.testing.assert_close(opt.v, torch.tensor([.01, 0.], dtype=torch.double))


def test_sync_cannot_undo_actor_and_zero_gradient_is_not_an_update():
    actor, snap, learner = map(_module, [0., 0., .5])
    opt = Step()

    def evaluate():
        x, y = actor.x.item(), snap.x.item()
        return x*x + y*y, x + 1e4*y

    first = opt.step(actor, snap, learner, torch.ones_like(actor.x), evaluate)
    assert first["accepted"] and actor.x.item() < 0 and snap.x.item() == 0
    ref = actor.x.item()
    second = opt.step(actor, snap, learner, torch.zeros_like(actor.x),
                      lambda: ((actor.x.item()-ref)**2 + snap.x.item()**2, 0.))
    assert not second["accepted"] and second["sync_fraction"] > 0
    assert actor.x.item() == ref
    assert opt.v.item() == pytest.approx(.0099)


def test_shared_value_head_moves_only_under_snapshot_budget():
    actor, snap, learner = map(_module, [0., 0., 0.])
    actor.value = snap.value = _module(0.)
    learner.value = _module(.3)

    def evaluate():
        return actor.value.x.item() ** 2, -actor.value.x.item()

    info = Step().step(actor, snap, learner, torch.zeros(2, dtype=torch.double), evaluate)
    assert not info["accepted"]
    assert info["sync_fraction"] == .25
    assert info["kl"] == info["sync_kl"] == pytest.approx(.075**2)
    assert actor.value.x.item() == pytest.approx(.075)


def test_failed_trials_restore_both_modules():
    actor, snap, learner = map(_module, [0., 0., .5])
    opt = Step()
    g = torch.ones_like(actor.x)

    def reject():
        return (float("nan"), 0.) if actor.x.item() or snap.x.item() else (0., 0.)

    result = opt.step(actor, snap, learner, g, reject)
    assert not result["accepted"] and actor.x.item() == snap.x.item() == 0.
    json.dumps(result, allow_nan=False)
    with pytest.raises(FloatingPointError):
        opt.step(actor, snap, learner, g * float("inf"), reject)

    def broken():
        if snap.x.item():
            raise RuntimeError("bad callback")
        return actor.x.item()**2, actor.x.item()

    with pytest.raises(RuntimeError, match="bad callback"):
        opt.step(actor, snap, learner, g, broken)
    assert actor.x.item() == snap.x.item() == 0.
    assert opt.v.item() == pytest.approx(.01)
