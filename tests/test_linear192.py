"""Shared linear control and H3 at initialization. No rollouts or cost reads."""
import math

import numpy as np
import pytest
import torch
from scipy.special import logsumexp

from simulation.catalog192 import AP, B, M, draw, key, provision
from simulation.world192 import STEP, World
from training.agent192 import ContextActor, Forecast, Response, contextual, estimate, sample
from training.linear192 import LinearActor, fresh
from training.management192 import config


@pytest.fixture(scope="module", autouse=True)
def isolated_rng():
    threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        with torch.random.fork_rng(devices=[]):
            yield
    finally:
        torch.set_num_threads(threads)


@pytest.mark.parametrize("nodes", [17, 32])
def test_shared_readout_and_stop(nodes):
    torch.manual_seed(192941)
    actor = LinearActor()
    params = dict(actor.named_parameters())
    assert {k: p.numel() for k, p in params.items()} == {"static": 18, "dynamic": 11, "stop": 1}
    assert all(p.requires_grad and p.dtype == torch.float64 for p in params.values())
    z = torch.randn(M, nodes, 18, dtype=torch.float64, requires_grad=True)
    b, c = actor(z)
    assert b.shape == (M*nodes + 1,) and c.shape == (M*nodes + 1, 11)
    torch.testing.assert_close(b[:-1], (z*actor.static).sum(-1).flatten()-math.log(nodes))
    torch.testing.assert_close(b[-1:], actor.stop)
    torch.testing.assert_close(c[:-1], actor.dynamic.expand(M*nodes, 11))
    assert not torch.count_nonzero(c[-1])
    # No pooled or token-specific effect on a different cell or STOP.
    diff = torch.autograd.grad(b[1] + b[-1], z)[0].flatten(0, 1)
    torch.testing.assert_close(diff[1], actor.static)
    assert not torch.count_nonzero(diff[torch.arange(M*nodes) != 1])
    assert not torch.count_nonzero(actor(torch.zeros_like(z))[0][:-1] + math.log(nodes))


def check_prefix(path, other):
    torch.testing.assert_close(path.z, other.z, atol=0., rtol=0.)
    for name in ("ids", "mask", "dynamic", "x", "load"):
        np.testing.assert_array_equal(getattr(path, name), getattr(other, name))


def test_native_replay_and_linear_score():
    rng = np.random.default_rng(19297000)
    actor, _, response = fresh(192941)
    assert response.extend and not getattr(response, "scale", False)
    # Exercise all eight response channels separately from the zero-table audit.
    u = np.linspace(0., 1., response.table.shape[1])
    response.table[:] = np.stack((u*u, .7*u))
    rates = rng.uniform(.01, .09, (AP, B))
    s = provision(draw("audit", 19297000))
    with World(s, STEP, management=config(s, 100.)) as w:
        tr = sample(w, actor, response, rates, rng)
        w.check(tr.x)
        assert not tr.factor and tr.ids[-1] == M*s.n
        again = sample(w, actor, response, rates, None, fixed=tr.ids)
        check_prefix(tr, again)
        np.testing.assert_array_equal(tr.logp, again.logp)

        # Recover the five native fields via the scalar controller interface.
        def raw(z):
            return z.new_zeros(M*s.n+1), z.new_zeros(5)

        native = sample(w, raw, response, rates, None, fixed=tr.ids)
        np.testing.assert_array_equal(native.mask, tr.mask)
        for k, mask in enumerate(tr.mask):
            np.testing.assert_array_equal(tr.dynamic[k], contextual(native.dynamic[k], mask, s.n))
        assert (np.abs(tr.dynamic).max(axis=(0, 1)) > 0.).all()
        picked, full = tr.replay(actor)
        np.testing.assert_array_equal(torch.isfinite(full).numpy(), tr.mask)
        np.testing.assert_allclose(picked.detach().numpy(), tr.logp, atol=1.e-12, rtol=0.)

        # Exact linear softmax score, including the STOP indicator. Sum over
        # the actual prefix, with no length normalization or sampled rewards.
        z = tr.z.numpy().reshape(-1, 18)
        logits = tr.dynamic @ actor.dynamic.detach().numpy()
        logits[:, :-1] += z @ actor.static.detach().numpy() - math.log(s.n)
        logits[:, -1] = actor.stop.item()
        logits[~tr.mask] = -np.inf
        lp = logits - logsumexp(logits, axis=1, keepdims=True)
        np.testing.assert_allclose(full.detach().numpy(), lp, atol=1.e-12, rtol=0.)
        mass = -np.exp(lp)
        mass[np.arange(len(tr.ids)), tr.ids] += 1.
        expected = dict(static=mass[:, :-1].sum(0) @ z,
                        dynamic=np.einsum("ij,ijk->k", mass, tr.dynamic),
                        stop=mass[:, -1].sum(keepdims=True))
        params = dict(actor.named_parameters())
        score = dict(zip(params, torch.autograd.grad(picked.sum(), tuple(params.values()))))
        for name, grad in score.items():
            np.testing.assert_allclose(grad.numpy(), expected[name], atol=2.e-11, rtol=1.e-11)
        direction = {k: torch.from_numpy(rng.normal(size=p.shape)) for k, p in params.items()}
        analytic = sum(float(score[k] @ v) for k, v in direction.items())

        def value(step):
            def perturbed(z):
                p = {k: v + step*direction[k] for k, v in params.items()}
                return torch.func.functional_call(actor, p, (z,))
            return sample(w, perturbed, response, rates, None, fixed=tr.ids).lp

        eps = 1.e-5
        fd = (value(eps)-value(-eps))/(2*eps)
        assert fd == pytest.approx(analytic, rel=1.e-6, abs=2.e-8)
        print("linear prefixes", len(tr.ids), "max replay error",
              np.max(np.abs(picked.detach().numpy()-tr.logp)), "directional error", abs(fd-analytic))


@torch.no_grad()
def test_no_future_input_at_cold_start():
    """Neither a hidden traffic tape nor later supply or history can affect D."""
    seed = 192941
    actor, fore, response = fresh(seed)
    s = provision(draw("audit", 19297001))
    noise = key(s.split, s.index, ("actor", seed, 0, 0))

    def path(world):
        rates = estimate(fore, world.history[:world.t]).double().numpy()
        return sample(world, actor, response, rates, np.random.default_rng(noise))

    with World(s, 12*STEP, management=config(s, 100.)) as w:
        baseline = path(w)
        # Counterfactual unseen data only. Never execute this altered tape.
        w.cdf.fill(0.)
        w.caps[1:] *= 2.
        w.history.fill(123)
        altered = path(w)
        check_prefix(baseline, altered)
        np.testing.assert_array_equal(baseline.logp, altered.logp)


def prefix_statistics(actor, tr):
    # Normalization subtracts the same scalar on the legal set, so legal
    # log-probabilities and legal logits have exactly the same population SD.
    chosen, lp = tr.replay(actor)
    np.testing.assert_allclose(chosen.numpy(), tr.logp, atol=1.e-12, rtol=0.)
    np.testing.assert_array_equal(torch.isfinite(lp).numpy(), tr.mask)
    free = tr.mask.sum(1) > 1
    stop = free & tr.mask[:, -1]
    values = lp.numpy()
    legal = [row[ok] for row, ok in zip(values[free], tr.mask[free])]
    entropy = [-np.exp(v) @ v for v in legal]
    assert np.all(np.isfinite(entropy))
    return (np.mean([v.std() for v in legal]), np.mean(entropy),
            np.exp(values[stop, -1]).mean() if stop.any() else np.nan)


@torch.no_grad()
def test_cold_common_prefixes():
    """Equal system and source-path weights. No initialization quality threshold."""
    seed = 192941
    linear, fore, response = fresh(seed)
    torch.manual_seed(seed)
    h3 = ContextActor()
    torch.manual_seed(key("fit", seed, "forecast"))
    reference = Forecast()
    for k, v in reference.state_dict().items():
        torch.testing.assert_close(fore.state_dict()[k], v, atol=0., rtol=0.)
    h3_response = Response()
    h3_response.extend = True
    np.testing.assert_array_equal(response.table, h3_response.table)
    assert not np.any(response.table)
    policies = [(h3, h3_response), (linear, response)]
    rows = np.empty((8, 2, 2, 3))
    counts = np.zeros((8, 2, 3), dtype=int)
    for system, index in enumerate(range(19297001, 19297009)):
        s = provision(draw("audit", index))
        with World(s, 12*STEP, management=config(s, 100.)) as w:
            rate = estimate(fore, w.history[:w.t]).double().numpy()
            np.testing.assert_array_equal(rate, estimate(reference, w.history[:w.t]).double().numpy())
            for source, (actor, model) in enumerate(policies):
                rng = np.random.default_rng(key(s.split, index, ("actor", seed, 0, 0)))
                tr = sample(w, actor, model, rate, rng)
                other = sample(w, *policies[1-source], rate, None, fixed=tr.ids)
                check_prefix(tr, other)
                free = tr.mask.sum(1) > 1
                counts[system, source] = free.sum(), (free & tr.mask[:, -1]).sum(), int(not free[-1])
                rows[system, source, source] = prefix_statistics(actor, tr)
                rows[system, source, 1-source] = prefix_statistics(policies[1-source][0], other)
            assert w.t == 0

    # A path with no free STOP opportunity has no conditional STOP statistic.
    # Keep it in all other measures and report the missing count explicitly.
    assert np.isfinite(rows[..., :2]).all()
    missing = counts[:, :, 1] == 0
    np.testing.assert_array_equal(np.isnan(rows[..., 2]), np.repeat(missing[..., None], 2, axis=2))
    print("sources H3/linear, counts free, optional STOP, forced STOP", counts.sum(0).tolist(),
          "paths without optional STOP", missing.sum(0).tolist())
    print("policy H3/linear, columns legal SD, entropy (nat), optional STOP probability")
    print("by source", np.nanmean(rows, axis=0).tolist())
    print("equal system means", np.nanmean(np.nanmean(rows, axis=1), axis=0).tolist())
