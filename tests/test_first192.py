"""Static fixtures only. Exercise the native prefix and flow without a World."""
from types import SimpleNamespace

import numpy as np
import pytest
from scipy.special import logsumexp
import torch

from simulation.catalog192 import M, AP
from training import agent192 as h3, first192 as first


@pytest.fixture(scope="module")
def scene():
    threads = torch.get_num_threads()
    torch.set_num_threads(1)
    rng = np.random.default_rng(941)
    n = 4
    edges = n*n
    ram = np.r_[np.ones(M), np.full(n, M)].astype("i")
    paths = np.eye(edges).reshape(n, n, edges)
    paths[np.arange(n), np.arange(n)] = 0.
    s = SimpleNamespace(n=n, edges=edges, ram=ram, disk=ram.copy(), paths=paths,
                        route=np.arange(edges, dtype="i").reshape(n, n),
                        dst=np.tile(np.arange(n, dtype="i"), n),
                        entry=np.arange(AP, dtype="i") % n,
                        work=rng.uniform(10., 200., (M, n)), mb=rng.uniform(.1, 2., M+8))
    pins = np.zeros((M, n), np.uint8)
    pins[0, 0] = 1  # a pin consumes space but does not cover this row

    def check(x):
        assert x.shape == pins.shape and x.dtype == np.uint8
        assert (x <= 1).all() and x.any(1).all()

    w = SimpleNamespace(s=s, t=0, last=None, pins=pins, check=check,
                        previous=pins.copy(), cached=pins.copy(), residual=np.zeros((n, 2)),
                        caps=rng.uniform(60., 200., (1, n+edges+AP)))
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(941)
        net = h3.ContextActor()
    response = h3.Response()
    response.extend = True
    u = np.linspace(0., 1., h3.GRID+1)
    response.table[:] = np.stack((u*u, .7*u))
    try:
        yield w, net, response, rng.uniform(.01, .1, (AP, 8))
    finally:
        torch.set_num_threads(threads)


def test_disabled_delegates(scene, monkeypatch):
    marker = object()
    rng = np.random.default_rng(1)
    fixed = [1, 2]

    def original(*args, **kw):
        assert all(a is b for a, b in zip(args, (*scene, rng), strict=True))
        assert kw == dict(fixed=fixed, factor=False)
        return marker

    monkeypatch.setattr(h3, "sample", original)
    assert first.sample(*scene, rng, fixed=fixed) is marker


def test_empty_response_exact_identity(scene):
    w, actor, _, rates = scene
    cold = h3.Response()
    cold.extend = True
    a = h3.sample(w, actor, cold, rates, np.random.default_rng(8))
    b = first.sample(w, actor, cold, rates, np.random.default_rng(8), factor="first")
    for key in ("ids", "mask", "dynamic", "logp", "x", "load"):
        np.testing.assert_array_equal(getattr(a, key), getattr(b, key))
    for lhs, rhs in zip(a.replay(actor), b.replay(actor)):
        torch.testing.assert_close(lhs, rhs, rtol=0., atol=0.)
    ga, gb = [torch.autograd.grad(trace.replay(actor)[0].sum(), tuple(actor.parameters()))
              for trace in (a, b)]
    for lhs, rhs in zip(ga, gb):
        torch.testing.assert_close(lhs, rhs, rtol=0., atol=0.)


@pytest.mark.parametrize("path", ("draw", "saturate", "early_stop"))
def test_full_support_and_independent_probabilities(scene, path):
    w, actor, _, _ = scene
    n, size = w.s.n, M*w.s.n
    fixed = {"draw": None, "saturate": np.arange(size+1),
             "early_stop": np.arange(0, size+1, n)}[path]
    tr = first.sample(*scene, np.random.default_rng(39), fixed=fixed, factor="first")
    assert isinstance(tr, h3.Trace) and tr.factor == "first"
    base = h3.sample(*scene, None, fixed=tr.ids)
    for key in ("mask", "dynamic", "x", "load"):
        np.testing.assert_array_equal(getattr(tr, key), getattr(base, key))
    b, c = [v.detach().numpy() for v in actor(tr.z)]
    chosen, full = tr.replay(actor)
    p = full.detach().numpy()
    np.testing.assert_array_equal(np.isfinite(p), tr.mask)
    np.testing.assert_allclose(chosen.detach().numpy(), tr.logp, rtol=0., atol=2e-12)
    assert np.max(abs(tr.logp-base.logp)) > 1e-8
    covered = set()
    draws = np.random.default_rng(39)
    for k, (action, legal, d) in enumerate(zip(tr.ids, tr.mask, tr.dynamic)):
        score = b+(c*d).sum(-1)
        reduced = b+(c[:, :3]*d[:, :3]).sum(-1)
        for i in range(M):
            ids = np.arange(i*n, (i+1)*n)
            ids = ids[legal[ids]]
            if len(ids) and i not in covered:
                score[ids] += logsumexp(reduced[ids])-logsumexp(score[ids])
        score[~legal] = -np.inf
        np.testing.assert_allclose(p[k], score-logsumexp(score), rtol=0., atol=2e-12)
        if path == "draw":
            assert action == np.argmax(score+h3.race(draws, size+1))
        covered.add(action//n)
    if path == "saturate":
        assert tr.mask[-1].sum() == 1 and tr.logp[-1] == 0.
        assert not tr.mask[n, :n].any()
    if path == "early_stop":
        assert tr.mask[-1].sum() > 1 and tr.logp[-1] < 0.
    gradients = torch.autograd.grad(chosen.sum(), tuple(actor.parameters()))
    assert all(torch.isfinite(g).all() for g in gradients)


def test_zero_weights_do_not_suppress_normalizer_gradient(scene):
    w, _, model, rates = scene
    n = w.s.n
    path = np.arange(0, M*n+1, n)
    b = torch.zeros(M*n+1, dtype=torch.double)
    c = torch.zeros((M*n+1, 11), dtype=torch.double, requires_grad=True)
    direction = torch.zeros_like(c)
    direction[0, 5] = 1.

    def at(e):
        return first.sample(w, lambda z: (b, c+e*direction), model, rates, None,
                            fixed=path, factor="first")

    tr = at(0.)
    pick, _ = tr.replay(lambda z: (b, c))
    grad = torch.autograd.grad(pick[0], c)[0][0, 5].item()
    assert grad > 1e-6
    assert grad == pytest.approx((1.-1./n)*tr.dynamic[0, 0, 5], abs=1e-13)
    eps = 1e-4
    fd = (at(eps).logp[0]-at(-eps).logp[0])/(2*eps)
    assert grad == pytest.approx(fd, abs=2e-10)


def test_pinned_capacity_excludes_illegal_nodes_from_both_masses(scene):
    original, actor, model, rates = scene
    s = SimpleNamespace(**vars(original.s))
    s.ram, s.disk = s.ram.copy(), s.disk.copy()
    s.ram[M] = s.disk[M] = 1  # node zero has space for its pinned cell only
    w = SimpleNamespace(**{**vars(original), "s": s})
    path = np.r_[0, np.arange(s.n+1, M*s.n, s.n), M*s.n]
    ref = h3.sample(w, actor, model, rates, None, fixed=path)
    tr = first.sample(w, actor, model, rates, None, fixed=path, factor="first")
    np.testing.assert_array_equal(tr.mask, ref.mask)
    j = s.n  # row one, node zero
    assert not tr.mask[:, j].any() and tr.mask[0, j+1:j+s.n].all()
    b, c = actor(tr.z)
    bump = torch.zeros_like(b)
    bump[j] = 5000.

    def huge(z):
        return b+bump, c

    changed = first.sample(w, huge, model, rates, None, fixed=path, factor="first")
    np.testing.assert_array_equal(changed.logp, tr.logp)
    picked, full = changed.replay(huge)
    np.testing.assert_allclose(picked.detach().numpy(), tr.logp, rtol=0., atol=2e-12)
    torch.testing.assert_close(full, tr.replay(actor)[1], rtol=0., atol=0.)
    gb, gc = torch.autograd.grad(picked.sum(), (b, c))
    assert gb[j] == 0. and torch.count_nonzero(gc[j]) == 0


def test_initial_actor_direction_matches_native_fixed_path(scene):
    w, actor, model, rates = scene
    path = np.arange(0, M*w.s.n+1, w.s.n)
    tr = first.sample(*scene, None, fixed=path, factor="first")
    params = dict(actor.named_parameters())
    rng = torch.Generator().manual_seed(941)
    delta = {k: torch.randn(v.shape, dtype=v.dtype, generator=rng)*.1 for k, v in params.items()}
    gradients = torch.autograd.grad(tr.replay(actor)[0].sum(), tuple(params.values()))
    grad = sum((delta[k]*g).sum().item() for k, g in zip(params, gradients))

    def at(e):
        values = {k: v+e*delta[k] for k, v in params.items()}
        net = lambda z: torch.func.functional_call(actor, values, (z,))
        return first.sample(w, net, model, rates, None, fixed=path, factor="first").lp

    eps = 1e-5
    assert abs(grad) > 1e-5
    assert grad == pytest.approx((at(eps)-at(-eps))/(2*eps), abs=5e-9, rel=1e-8)


def test_invalid_and_tiny_weights(scene):
    w, actor, model, rates = scene
    n = w.s.n
    with pytest.raises(ValueError, match="per-cell"):
        first.sample(w, lambda z: (torch.zeros(M*n+1), torch.zeros(11)), model,
                     rates, None, factor="first")
    for path in ([0, 0, M*n], [M*n], [-1, M*n], [0]):
        with pytest.raises(ValueError):
            first.sample(w, actor, model, rates, None, fixed=path, factor="first")

    def tiny(z):
        b, c = actor(z)
        b = b.clone()
        b[0] -= 1000.
        return b, c

    tr = first.sample(w, tiny, model, rates, None, fixed=np.arange(0, M*n+1, n), factor="first")
    assert tr.underflow > 0 and tr.logp[0] < -990.
    np.testing.assert_allclose(tr.replay(tiny)[0].detach().numpy(), tr.logp, rtol=0., atol=2e-12)
