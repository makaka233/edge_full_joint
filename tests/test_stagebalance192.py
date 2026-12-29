"""Independent two-stage probability oracle for H8. No World, training or weights."""
from types import SimpleNamespace

import numpy as np
import pytest
from scipy.special import logsumexp
import torch

from simulation.catalog192 import AP, BUS, M
from training import agent192 as base
from training.stagebalance192 import AdjustedTrace, draw_trace


@pytest.fixture(scope="module", autouse=True)
def one_thread():
    old = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        yield
    finally:
        torch.set_num_threads(old)


def law(tr, b, c):
    """P(row) times P(location | row), never add or subtract logit offsets."""
    n = tr.x.shape[1]
    covered = set()
    full = np.full(tr.mask.shape, -np.inf)
    for k, (mask, d, pick) in enumerate(zip(tr.mask, tr.dynamic, tr.ids, strict=True)):
        columns = (0, 1, 2, 4, 6, 8, 10)
        logits = b+(d*c).sum(1)
        partial = b+(d[:, columns]*c[:, columns]).sum(1)
        masses = []
        blocks = []
        for i in range(M):
            cells = np.flatnonzero(mask[i*n:(i+1)*n])+i*n
            if len(cells):
                ref = logits if i in covered else partial
                masses.append(logsumexp(ref[cells]))
                blocks.append((cells, logits[cells]-logsumexp(logits[cells])))
        if mask[-1]:
            masses.append(logits[-1])
            blocks.append(([-1], np.zeros(1)))
        for prob, (cells, conditional) in zip(masses-logsumexp(masses), blocks, strict=True):
            full[k, cells] = prob+conditional
        assert mask[pick]
        covered.add(pick//n)
    return full


def compare(tr, actor):
    picked, full = tr.replay(actor)
    with torch.no_grad():
        b, c = (v.numpy() for v in actor(tr.z))
    ref = law(tr, b, c)
    lp = full.detach().numpy()
    np.testing.assert_array_equal(np.isfinite(lp), tr.mask)
    np.testing.assert_allclose(logsumexp(lp, axis=1), 0., atol=2.e-12)
    np.testing.assert_allclose(lp, ref, rtol=0., atol=2.e-11)
    np.testing.assert_allclose(picked.detach().numpy(), ref[np.arange(len(ref)), tr.ids],
                               rtol=0., atol=2.e-11)
    return picked, full


def synthetic(saturate=False):
    """Stage 0 becomes covered, then exhausted while the others are still empty."""
    n = 3
    size = n*M
    rng = np.random.default_rng(142)
    order = list(range(n))+[n*i+1 for i in range(1, M)]
    if saturate:
        order.extend(j for j in range(size) if j not in set(order))
    ids = np.asarray(order+[size], np.int64)
    mask = np.zeros((len(ids), size+1), dtype=bool)
    dynamic = np.zeros((len(ids), size+1, 11))
    x = np.zeros((M, n), np.uint8)
    for k, cell in enumerate(ids):
        rows = x.sum(1)
        mask[k, :-1] = x.ravel() == 0
        mask[k, -1] = rows.min() > 0
        vals = dynamic[k, :-1].reshape(M, n, 11)
        vals[:, :, 0] = np.log1p(rows[:, None])
        vals[:, :, 1] = np.log1p(x.sum(0))
        vals[:, :, 2] = np.log1p(k/M)
        vals[:, :, 3:5] = rng.normal(size=(M, n, 2))
        vals[:, :, 5:7] = rng.normal(size=(M, 1, 2))
        vals[:, :, 7:11] = vals[:, :, 3:7]*(rows[:, None, None] > 0)
        if cell != size:
            x.flat[cell] = 1
    tr = AdjustedTrace(torch.tensor(rng.normal(size=(M, n, 18)), dtype=torch.double), mask,
                       dynamic, ids, np.zeros(len(ids)), x, np.zeros(n))
    b = torch.tensor(rng.normal(size=size+1), dtype=torch.double)
    c = torch.tensor(rng.normal(size=(size+1, 11)), dtype=torch.double)
    c[-1] = 0.
    return tr, b, c


@pytest.mark.parametrize("saturate", [False, True])
@pytest.mark.parametrize("extreme", [False, True])
def test_all_prefixes_empty_covered_stop_and_extremes(saturate, extreme):
    tr, b, c = synthetic(saturate)
    if extreme:
        b[0], b[1], b[6], b[-1] = 1200., -1250., 953., 1012.
        c[0, 3], c[2, 5], c[4, 4] = -2300., 1800., 1250.
    b.requires_grad_()
    c.requires_grad_()
    selected, full = compare(tr, lambda z: (b, c))
    assert not tr.mask[3:, :3].any()
    assert tr.mask[-1, -1] and not tr.mask[0, -1]
    assert bool(tr.mask[-1].sum() == 1) == saturate
    if saturate:
        assert selected[-1].item() == 0.
        g = torch.autograd.grad(selected[-1], (b, c), retain_graph=True)
        assert not any(torch.count_nonzero(v) for v in g)
    elif not extreme:
        assert selected[-1].item() < 0.
    if extreme:
        assert full[0, 1].item() < -745.
    # Once a row has no alternatives it must carry neither probability nor
    # gradient, even when another row has nearly singular unnormalized mass.
    late = torch.autograd.grad(selected[3:].sum(), (b, c), retain_graph=True)
    assert all(torch.isfinite(v).all() and not torch.count_nonzero(v[:3]) for v in late)
    assert all(torch.isfinite(v).all() for v in torch.autograd.grad(selected.sum(), (b, c)))


def test_zero_cpu_coefficients_still_have_conditional_derivative():
    tr, b, c = synthetic()
    c.zero_().requires_grad_()
    selected, full = compare(tr, lambda z: (b, c))
    # First selection, CPU influences only the location inside the chosen row.
    g = torch.autograd.grad(selected[0], c, retain_graph=True)[0]
    p = torch.softmax(b[:3], dim=0)[0].item()
    assert g[0, 3].item() == pytest.approx((1.-p)*tr.dynamic[0, 0, 3], abs=1.e-12)
    assert g[4, 5].item() == pytest.approx(0., abs=1.e-12)
    mass = torch.logsumexp(full[0, :3], dim=0)
    dm = torch.autograd.grad(mass, c, retain_graph=True)[0]
    assert dm[:, [3, 5, 7, 9]].abs().max().item() < 1.e-12
    assert dm[:, [4, 6]].abs().max().item() > 1.e-5
    # After just one placement, the two surviving cells compete with ALL rows.
    g = torch.autograd.grad(selected[1], c)[0]
    p = full[1, 1].exp().item()
    for j in (3, 5, 7, 9):
        assert g[1, j].item() == pytest.approx((1.-p)*tr.dynamic[1, 1, j], abs=1.e-12)


def test_centered_difference_all_output_channels_and_stop():
    tr, b, c = synthetic()
    b.requires_grad_()
    c.requires_grad_()
    p = tr.replay(lambda z: (b, c))[0]
    gb, gc = (v.numpy() for v in torch.autograd.grad(p.sum(), (b, c)))
    rng = np.random.default_rng(401)
    b, c = b.detach().numpy(), c.detach().numpy()
    for j in range(12):
        db, dc = np.zeros_like(b), np.zeros_like(c)
        if j == 11:
            db[-1] = 1.
        else:
            dc[:-1, j] = rng.normal(size=len(c)-1)

        def reference(eps):
            lp = law(tr, b+eps*db, c+eps*dc)
            return lp[np.arange(len(lp)), tr.ids].sum()

        eps = 1.e-5
        finite = (reference(eps)-reference(-eps))/(2*eps)
        assert abs(finite) > 1.e-6
        assert (gb*db).sum()+(gc*dc).sum() == pytest.approx(finite, abs=5.e-8, rel=1.e-7)


@pytest.fixture(scope="module")
def fixture():
    """Static route arrays and prefix capacity oracle only. No physical clock."""
    n = 4
    edges = n*n
    rng = np.random.default_rng(818)
    cap = np.r_[np.ones(M), 1., M, M, M].astype(np.int32)
    paths = np.eye(edges).reshape(n, n, edges)
    paths[np.arange(n), np.arange(n)] = 0.
    s = SimpleNamespace(n=n, edges=edges, ram=cap, disk=cap.copy(), paths=paths,
                        route=np.arange(edges, dtype=np.int32).reshape(n, n),
                        dst=np.tile(np.arange(n, dtype=np.int32), n),
                        entry=np.arange(AP, dtype=np.int32) % n,
                        work=rng.uniform(25., 210., (M, n)), mb=rng.uniform(.5, 2., M+8))
    pins = np.zeros((M, n), dtype=np.uint8)
    pins[0, 0] = 1

    def check(x):
        assert x.dtype == np.uint8 and x.shape == pins.shape
        assert (x <= 1).all() and x.any(1).all()
        assert (np.maximum(x, pins).sum(0) <= cap[M:]).all()

    w = SimpleNamespace(s=s, pins=pins, previous=pins.copy(), cached=pins.copy(), residual=np.zeros((n, 2)),
                        t=0, last=None, check=check, caps=rng.uniform(90., 280., (1, n+edges+AP)))
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(817)
        actor = base.ContextActor()
    response = base.Response()
    response.extend, response.work, response.scale = True, True, False
    grid = np.linspace(0., 1., base.GRID+1)
    response.table[:] = np.stack([3.*grid**2, grid*.7])
    return w, actor, response, rng.uniform(.005, .04, (AP, 8))


@pytest.mark.parametrize("mixture", ["none", "point", "spread"])
def test_draws_masks_and_market_dynamics(fixture, mixture):
    w, actor, response, rates = fixture
    forecast = rates.sum(0)
    q = {"none": None, "point": forecast[None],
         "spread": np.stack((.1*forecast, 1.9*forecast))}[mixture]
    tr = draw_trace(w, actor, response, rates, np.random.default_rng(91), market=q)
    assert isinstance(tr, AdjustedTrace) and isinstance(tr, base.Trace)
    pick, full = compare(tr, actor)
    np.testing.assert_allclose(pick.detach().numpy(), tr.logp, rtol=0., atol=3.e-12)
    # Recompute legality, point dynamics and wire channels under exactly this path.
    point = base.sample(w, actor, response, rates, None, fixed=tr.ids)
    for name in ("mask", "ids", "x", "load"):
        np.testing.assert_array_equal(getattr(point, name), getattr(tr, name))
    np.testing.assert_allclose(tr.dynamic[..., [0, 1, 2, 4, 6, 8, 10]],
                               point.dynamic[..., [0, 1, 2, 4, 6, 8, 10]], atol=2.e-12, rtol=0.)
    assert tr.mask[0, 0] and not tr.mask[:, w.s.n:-1:w.s.n].any()
    if mixture != "spread":
        np.testing.assert_allclose(tr.dynamic, point.dynamic, atol=3.e-12, rtol=0.)
    else:
        assert np.max(abs(tr.dynamic-point.dynamic)) > .01
    # A common race over the entire support is stronger than matching only
    # the probability of the final selected cell.
    draws = np.random.default_rng(91)
    prefix = np.zeros_like(tr.x)
    for k, j in enumerate(tr.ids):
        u = draws.random(tr.mask.shape[1])
        assert ((u > 0.) & (u < 1.-2.**-53)).all()
        noise = -np.log(-np.log1p(-u))
        assert j == np.argmax(full[k].detach().numpy()+noise)
        if mixture == "spread" and k in (0, 1, 3, 12, len(tr.ids)-2):
            check_market_delta(w, response.table[0], q, prefix, tr.mask[k], tr.dynamic[k])
        if j < prefix.size:
            prefix.flat[j] = 1
    np.testing.assert_array_equal(prefix, tr.x)


def check_market_delta(w, table, q, prefix, mask, d):
    def expected(x):
        share = x/np.maximum(1, x.sum(axis=1, keepdims=True))
        load = (q[:, BUS]@(share*w.s.work))/w.caps[0, :w.s.n]
        return np.interp(load/(1.+load), np.arange(513)/512., table).sum(1).mean()

    ref = expected(prefix)
    for j in np.flatnonzero(mask[:-1]):
        new = prefix.copy()
        new.flat[j] = 1
        assert d[j, 3]+d[j, 5] == pytest.approx(expected(new)-ref, abs=2.e-12)


def test_warm_prefix_pins_extreme_logits_and_tiny_weights(fixture):
    w, actor, response, rates = fixture
    n = w.s.n
    caps = np.concatenate([w.caps, .75*w.caps], axis=0)
    pairs = np.ones((M, n, 4))
    warm = SimpleNamespace(**{**vars(w), "t": 1, "last": (None, pairs, None), "caps": caps})
    with pytest.raises(ValueError):
        draw_trace(warm, actor, response, rates, np.random.default_rng(80), market=rates.sum(0)[None])

    def high(z):
        b, c = actor(z)
        b = b.clone()
        b[n] = 1.e5     # illegal because node 0 is fully pinned
        b[0] = -1100.   # a pinned cell is legal but does not cover its row
        b[n+1] = 1100.
        return b, c

    tr = draw_trace(warm, high, response, rates, np.random.default_rng(80))
    selected, full = compare(tr, high)
    np.testing.assert_allclose(selected.detach().numpy(), tr.logp, rtol=0., atol=5.e-11)
    assert tr.underflow > 0 and tr.max_range > 2000.
    assert not tr.mask[:, n].any() and tr.mask[0, 0] and tr.ids[0] == n+1
    assert torch.isfinite(full[0, 0]) and full[0, 0] < -2000.
    grads = torch.autograd.grad(selected.sum(), tuple(actor.parameters()))
    assert all(torch.isfinite(g).all() for g in grads)


def test_empty_response_identical_initial_draw_and_score(fixture):
    w, net, _, rates = fixture
    response = base.Response()
    response.extend = True
    a = base.sample(w, net, response, rates, np.random.default_rng(75))
    b = draw_trace(w, net, response, rates, np.random.default_rng(75), market=rates.sum(0)[None])
    for field in ("ids", "mask", "dynamic", "logp", "x", "load"):
        np.testing.assert_array_equal(getattr(a, field), getattr(b, field))
    ga, gb = [torch.autograd.grad(t.replay(net)[0].sum(), tuple(net.parameters())) for t in (a, b)]
    for u, v in zip(ga, gb, strict=True):
        torch.testing.assert_close(u, v, rtol=0., atol=1.e-11)


def test_network_direction_no_weights_or_fit(fixture):
    w, net, r, rates = fixture
    tr = draw_trace(w, net, r, rates, np.random.default_rng(101))
    params = dict(net.named_parameters())
    grads = torch.autograd.grad(tr.replay(net)[0].sum(), tuple(params.values()))
    gen = torch.Generator().manual_seed(436)
    direction = {k: torch.randn(a.shape, dtype=a.dtype, generator=gen)*.08 for k, a in params.items()}
    derivative = sum((g*direction[k]).sum().item() for k, g in zip(params, grads, strict=True))

    def at(eps):
        p = {k: a+eps*direction[k] for k, a in params.items()}
        with torch.no_grad():
            b, c = (v.numpy() for v in torch.func.functional_call(net, p, (tr.z,)))
        lp = law(tr, b, c)
        return lp[np.arange(len(lp)), tr.ids].sum()
    eps = 1.e-5
    assert abs(derivative) > 1.e-5
    assert derivative == pytest.approx((at(eps)-at(-eps))/(2*eps), rel=1.e-7, abs=5.e-8)
