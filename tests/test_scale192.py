"""H4 signed physical-response scaling. Only generated inputs, no training."""
import math

import numpy as np
import pytest
import torch
from scipy.special import logsumexp

from simulation.catalog192 import AP, B, M, draw, provision
from simulation.world192 import STEP, World
from training.agent192 import ContextActor, Response, contextual, rescale, sample


def reference(d, mask):
    """Scalar RMS oracle including zero-valued feasible cells, excluding STOP."""
    live = np.flatnonzero(mask[:-1])
    expected = np.zeros_like(d)
    expected[:, :3] = d[:, :3]
    if len(live):
        for col in range(3, 11):
            values = d[live, col]
            rms = math.hypot(*values) / math.sqrt(len(live))
            expected[live, col] = values / (rms or 1.)
    return expected


@pytest.mark.parametrize("stop", [False, True])
def test_only_legal_cells_set_rms_including_zeros(stop):
    mask = np.array([1, 0, 1, 0, 1, 1, stop], bool)
    d = np.arange(77, dtype=float).reshape(7, 11)
    d[[1, 3, 6], 3:] = 1.e12  # masked and STOP values must not affect any column
    d[[0, 2, 4, 5], 3:] = [[3, 0, 0, -1, 4, 0, -2, 1],
                             [4, 0, 0, -1, 3, 0,  2, 0],
                             [0, 0, 5, -1, 0, 1,  2, 0],
                             [0, 0, 0, -1, 0, 0,  0, 0]]
    got = rescale(d.copy(), mask.copy())
    np.testing.assert_allclose(got, reference(d, mask), rtol=1e-13, atol=0.)
    np.testing.assert_array_equal(got[:, :3], d[:, :3])
    np.testing.assert_array_equal(got[[1, 3, 6], 3:], 0.)
    np.testing.assert_allclose(got[[0, 2, 4, 5], 3], [1.2, 1.6, 0., 0.])
    np.testing.assert_array_equal(got[[0, 2, 4, 5], 6], -1.)  # no centering


@pytest.mark.parametrize("legal", [[], [1], [0, 1, 3]])
def test_only_stop_or_zero_response(legal):
    mask = np.zeros(5, bool)
    mask[legal] = mask[-1] = True
    d = np.ones((5, 11))
    d[legal, 3:] = 0.
    with np.errstate(all="raise"):
        got = rescale(d.copy(), mask.copy())
    assert np.isfinite(got).all()
    np.testing.assert_array_equal(got, reference(d, mask))


def test_physical_unit_change_preserves_signed_features():
    n = 3
    raw = np.zeros((M*n + 1, 5))
    cells = np.array([0, 1, 3, 5])
    mask = np.zeros(len(raw), bool)
    mask[cells] = True
    raw[cells[2:], 0] = np.log1p(1.)
    delta = np.array([[1., -2.], [5., -6.], [-3., 1.], [1., 7.]])

    def transformed(units):
        raw[cells, 3:] = np.arcsinh(40*delta*units)
        before = contextual(raw, mask, n)
        after = rescale(before.copy(), mask.copy())
        np.testing.assert_array_equal(np.sign(after[cells, 3:]), np.sign(before[cells, 3:]))
        return after

    ordinary = transformed([1., 1.])
    converted = transformed([1.e-8, 1.e6])
    np.testing.assert_allclose(converted, ordinary, rtol=1e-12, atol=0.)


def test_scaled_behavior_replay_and_score():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(192081)
            actor = ContextActor()
        model = Response()
        model.extend = model.scale = True
        u = np.linspace(0., 1., model.table.shape[1])
        model.table[:] = np.stack((.05*u**2, 2*u))
        rates = np.random.default_rng(192082).uniform(.01, .09, (AP, B))
        with World(provision(draw("audit", 192081)), STEP) as w:
            path = sample(w, actor, model, rates, np.random.default_rng(192083))
            again = sample(w, actor, model, rates, None, fixed=path.ids)
            for field in ("ids", "x", "mask", "dynamic", "logp", "load"):
                np.testing.assert_array_equal(getattr(again, field), getattr(path, field))
            unscaled = Response()
            unscaled.extend = True
            unscaled.scale = False
            unscaled.table[:] = model.table
            raw = sample(w, actor, unscaled, rates, None, fixed=path.ids)
            np.testing.assert_array_equal(raw.mask, path.mask)
            np.testing.assert_array_equal(raw.load, path.load)
            assert not np.allclose(raw.logp, path.logp)
            assert not path.factor and path.ids[-1] == path.x.size
            with torch.no_grad():
                bias, coeff = (v.numpy() for v in actor(path.z))
            picks, full = path.replay(actor)
            np.testing.assert_allclose(picks.detach().numpy(), path.logp, rtol=0., atol=1e-12)
            np.testing.assert_array_equal(torch.isfinite(full).numpy(), path.mask)
            for k, allowed in enumerate(path.mask):
                expected = reference(raw.dynamic[k], allowed)
                np.testing.assert_allclose(path.dynamic[k], expected, rtol=1e-12, atol=1e-13)
                logits = (bias + (coeff*expected).sum(1))[allowed]
                np.testing.assert_allclose(full[k].detach().numpy()[allowed],
                                           logits-logsumexp(logits), rtol=0., atol=1e-12)
            params = dict(actor.named_parameters())
            scores = dict(zip(params, torch.autograd.grad(picks.sum(), tuple(params.values()))))
            assert all(torch.isfinite(g).all() for g in scores.values())
            # Readout 0 is static, 1..3 are prefix counts, 4..11 use the scaled fields.
            name = "read.2.weight"
            assert (scores[name][4:].norm(dim=1) > 0.).all()
            direction = torch.zeros_like(params[name])
            rng = np.random.default_rng(192084)
            direction[4:] = torch.from_numpy(rng.normal(size=direction[4:].shape))
            direction /= direction.norm()

            def value(step):
                def perturbed(z):
                    p = {name: params[name] + step*direction}
                    return torch.func.functional_call(actor, p, (z,))
                return sample(w, perturbed, model, rates, None, fixed=path.ids).lp

            eps = 1e-4
            fd = (value(eps)-value(-eps))/(2*eps)
            analytic = float((scores[name]*direction).sum())
            assert analytic == pytest.approx(fd, rel=2e-6, abs=2e-9)
            print("prefixes", len(path.ids), "logp error", np.max(np.abs(picks.detach().numpy()-path.logp)),
                  "directional error", abs(analytic-fd))
    finally:
        torch.set_num_threads(previous)
