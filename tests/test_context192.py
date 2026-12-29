"""Independent prefix, probability and score checks for the REBUILD192 context policy."""
from dataclasses import replace

import numpy as np
import pytest
import torch
from scipy.special import logsumexp

from simulation.catalog192 import AP, B, M, draw, provision
from simulation.world192 import STEP, World
from training.agent192 import ContextActor, Response, contextual, sample


def test_conditional_features_on_sparse_rows():
    # Native decision.cpp only writes legal cells into a zero-filled buffer.
    n = 4
    raw = np.zeros((M*n+1, 5))
    mask = np.zeros(len(raw), bool)
    cells = [0, 3, 5, 6, 10]
    mask[cells] = True
    raw[cells, 0] = np.log1p([0, 0, 1, 1, 2])
    changes = np.array([[1., 2.], [3., 6.], [-4., 2.], [2., 4.], [7., -1.]])
    raw[cells, 3:] = np.arcsinh(40*changes)
    out = contextual(raw, mask, n)
    assert out.shape == (M*n+1, 11) and np.isfinite(out).all()
    means = np.array([[2., 4.], [2., 4.], [-1., 3.], [-1., 3.], [7., -1.]])
    np.testing.assert_allclose(out[cells, 3:5], changes-means, atol=1e-13)
    np.testing.assert_allclose(out[cells, 5:7], means, atol=1e-13)
    np.testing.assert_array_equal(out[cells[:2], 7:], 0.)
    np.testing.assert_array_equal(out[cells[2:], 7:], out[cells[2:], 3:7])
    np.testing.assert_array_equal(out[3*n:], 0.)  # completely blocked rows and STOP


@pytest.fixture(scope="module")
def deployment():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(192071)
            actor = ContextActor()
        model = Response()
        model.extend = True
        # Nonconstant test curves exercise both resources without fitting any data.
        u = np.linspace(0., 1., model.table.shape[1])
        model.table[:] = np.stack((u*u, .7*u))
        rates = np.random.default_rng(192072).uniform(.01, .1, (AP, B))
        with World(provision(draw("audit", 192071)), STEP) as world:
            trace = sample(world, actor, model, rates, np.random.default_rng(192073))
            yield world, actor, model, rates, trace
    finally:
        torch.set_num_threads(previous)


def test_native_prefix_probabilities(deployment):
    world, actor, model, rates, trace = deployment
    repeated = sample(world, actor, model, rates, None, fixed=trace.ids)
    for name in ("mask", "ids", "logp", "dynamic", "load", "x"):
        np.testing.assert_array_equal(getattr(repeated, name), getattr(trace, name))

    # A scalar-coefficient controller exposes the native five fields directly.
    # Replay exactly the same prefix, without calling contextual on this path.
    def raw_controller(z):
        return z.new_zeros(trace.x.size+1), z.new_zeros(5)

    raw = sample(world, raw_controller, model, rates, None, fixed=trace.ids)
    np.testing.assert_array_equal(trace.mask, raw.mask)
    with torch.no_grad():
        base, weights = (x.numpy() for x in actor(trace.z))
        chosen, full = trace.replay(actor)
    np.testing.assert_array_equal(torch.isfinite(full).numpy(), trace.mask)
    np.testing.assert_allclose(chosen.numpy(), trace.logp, rtol=0., atol=1e-12)
    np.testing.assert_array_equal(weights[-1], 0.)
    seen = np.zeros_like(trace.x)
    regimes = set()
    for k, action in enumerate(trace.ids):
        allowed = trace.mask[k]
        assert allowed[action] and allowed[-1] == seen.any(axis=1).all()
        stage, host = np.nonzero(allowed[:-1].reshape(seen.shape))
        ids = stage*seen.shape[1] + host
        covered = seen.any(axis=1)[stage]
        regimes.update(covered.tolist())
        counts = np.column_stack((seen.sum(1)[stage], seen.sum(0)[host],
                                  np.full(len(ids), k/M)))
        delta = np.sinh(raw.dynamic[k, ids, 3:])/40.
        means = np.empty_like(delta)
        for i in np.unique(stage):
            means[stage == i] = delta[stage == i].mean(0)
        terms = np.column_stack((delta-means, means))
        expected = np.column_stack((np.log1p(counts), terms, terms*covered[:, None]))
        np.testing.assert_allclose(trace.dynamic[k, ids], expected, rtol=0., atol=1e-13)
        np.testing.assert_array_equal(trace.dynamic[k, -1], 0.)
        logits = base.copy()
        logits[ids] += (weights[ids]*expected).sum(1)
        legal = logits[allowed]
        np.testing.assert_allclose(full[k].numpy()[allowed], legal-logsumexp(legal),
                                   rtol=0., atol=1e-12)
        if action != seen.size:
            assert not seen.flat[action]
            seen.flat[action] = 1
    assert regimes == {False, True} and trace.ids[-1] == seen.size
    np.testing.assert_array_equal(seen, trace.x)
    assert np.all(np.any(trace.dynamic[:, :, 7:] != 0., axis=(0, 1)))


def test_row_and_column_context_change_odds(deployment):
    _, actor, _, _, trace = deployment
    # Perturb one cell. Before softmax, a different row AND column has no
    # path from this input. Compare odds against that unaffected control.
    z = trace.z.clone()
    z[0, 0, 0] += 1.
    with torch.no_grad():
        base, coeff = actor(trace.z)
        base2, coeff2 = actor(z)
        original = trace.replay(actor)[1][0]
        changed = replace(trace, z=z).replay(actor)[1][0]
    n = trace.x.shape[1]
    control = n+1
    assert trace.mask[0, [1, n, control]].all()
    assert base[control] == base2[control]
    torch.testing.assert_close(coeff[control], coeff2[control], atol=0., rtol=0.)
    for other in (1, n):
        assert (coeff2[other]-coeff[other]).abs().max() > 1e-9
        shift = (changed[other]-changed[control]) - (original[other]-original[control])
        assert abs(shift) > 1e-9


def test_replay_score_against_fixed_native_path_differences(deployment):
    world, actor, model, rates, trace = deployment
    params = dict(actor.named_parameters())
    score = trace.replay(actor)[0].sum()
    gradients = dict(zip(params, torch.autograd.grad(score, tuple(params.values()))))
    assert all(torch.isfinite(g).all() for g in gradients.values())
    # Evaluate each perturbation through the behavior sampler, holding the
    # entire trajectory fixed. No parameter update or gradient accumulation.
    rng = np.random.default_rng(192074)
    eps = 1e-4
    for name, rows in (("token.weight", slice(None)), ("encoder.0.weight", slice(None)),
                       ("read.2.weight", slice(0, 8)), ("read.2.weight", slice(8, 12)),
                       ("stop.weight", slice(None))):
        direction = torch.zeros_like(params[name])
        direction[rows] = torch.from_numpy(rng.normal(size=direction[rows].shape))
        direction /= direction.norm()
        analytic = float((gradients[name]*direction).sum())

        def value(step):
            def perturbed(z):
                p = {name: params[name] + step*direction}
                return torch.func.functional_call(actor, p, (z,))
            return sample(world, perturbed, model, rates, None, fixed=trace.ids).lp

        fd = (value(eps)-value(-eps))/(2*eps)
        assert abs(analytic) > 1e-8
        assert analytic == pytest.approx(fd, rel=1e-5, abs=2e-9), (name, rows)
