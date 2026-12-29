"""Independent categorical oracle, autograd and synthetic result tests. No physical execution."""
import importlib.util
import unittest

if importlib.util.find_spec("training.category192") is None:
    from training import category192_draft as c
else:
    from training import category192 as c
from tests.test_stagebalance192 import synthetic
import numpy as np
from scipy.special import logsumexp
import torch


def fixture(saturate=False):
    base, b, coeff = synthetic(saturate)
    return c.CategoryTrace(**vars(base)), b, coeff


def oracle(trace, b, coeff):
    """R is one group. U contributes one group per live stage. Multiply by conditional site law."""
    n = trace.x.shape[1]
    expected = np.full(trace.mask.shape, -np.inf)
    before = np.zeros_like(trace.x)
    mixed = []
    for t, (d, mask, cell) in enumerate(zip(trace.dynamic, trace.mask, trace.ids, strict=True)):
        scores = c.balance(b, coeff, d, mask, before)
        logits = b+(coeff*d).sum(1)
        no_cpu = b+(coeff*d)[:, [0, 1, 2, 4, 6, 8, 10]].sum(1)
        live = np.flatnonzero(mask[:-1])
        covered = before.any(1)[live//n]
        r, u = live[covered], live[~covered]
        groups = []
        if u.size:
            groups.extend(u[u//n == i] for i in np.unique(u//n))
            if r.size:
                groups.append(r)
            masses = [logsumexp(no_cpu[cells]) for cells in groups]
            for cells, mass in zip(groups, masses, strict=True):
                expected[t, cells] = mass-logsumexp(masses)+logits[cells]-logsumexp(logits[cells])
        else:
            expected[t, mask] = logits[mask]-logsumexp(logits[mask])
        old = c.h8.balance(b, coeff, d, mask, before)
        if u.size and r.size:
            mixed.append(t)
            np.testing.assert_allclose(scores[r]-scores[r[0]], old[r]-old[r[0]], atol=2.e-12)
            np.testing.assert_array_equal(scores[u], old[u])
        else:
            np.testing.assert_array_equal(scores, old)
        np.testing.assert_allclose(scores[mask]-logsumexp(scores[mask]), expected[t, mask],
                                   rtol=0., atol=1.e-10)
        if cell != before.size:
            before.flat[cell] = 1
    return expected, mixed


class CategoryTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def test_all_prefixes_and_extremes(self):
        for saturate in (True, False):
            for extreme in (True, False):
                tr, b, coeff = fixture(saturate)
                if extreme:
                    b[0], b[6], b[-1] = 1200., -1900., 1220.
                    coeff[2, 3], coeff[4, 4], coeff[20, 7] = -2400., 1810., -1044.
                expected, mixed = oracle(tr, b.numpy(), coeff.numpy())
                self.assertTrue(mixed)
                self.assertNotIn(0, mixed)
                self.assertNotIn(3, mixed)
                self.assertNotIn(len(tr.ids)-1, mixed)
                b.requires_grad_()
                coeff.requires_grad_()
                picks, full = tr.replay(lambda _: (b, coeff))
                np.testing.assert_allclose(full.detach().numpy(), expected, rtol=0., atol=1.e-10)
                np.testing.assert_allclose(full.detach().exp().sum(1), 1., rtol=0., atol=1.e-12)
                np.testing.assert_array_equal(np.isfinite(full.detach().numpy()), tr.mask)
                np.testing.assert_allclose(picks.detach().numpy(), expected[np.arange(len(tr.ids)), tr.ids],
                                           rtol=0., atol=1.e-10)
                picks.sum().backward()
                self.assertTrue(torch.isfinite(b.grad).all() and torch.isfinite(coeff.grad).all())

    def test_derivative_matches_finite_differences(self):
        tr, b, coeff = fixture()
        b.requires_grad_()
        coeff.requires_grad_()
        objective = lambda: tr.replay(lambda _: (b, coeff))[0].sum()
        objective().backward()
        for tensor, index in ((b, 1), (b, -1), (coeff, (2, 3)), (coeff, (4, 4)),
                              (coeff, (3, 9)), (coeff, (3, 10)), (coeff, (6, 2))):
            old = tensor[index].item()
            eps = 1.e-5
            with torch.no_grad():
                tensor[index] = old+eps
                hi = objective()
                tensor[index] = old-eps
                lo = objective()
                tensor[index] = old
            self.assertAlmostEqual(float(tensor.grad[index]), float((hi-lo)/(2*eps)), delta=2.e-7)

    def test_empty_group_all_steps_and_no_nan(self):
        tr, b, coeff = fixture()
        # Restrict an in-memory toy mask to its chosen cells. Every prefix has only one live group.
        tr.mask[:] = False
        tr.mask[np.arange(len(tr.ids)), tr.ids] = True
        coeff.requires_grad_()
        picks, _ = tr.replay(lambda _: (b, coeff))
        picks.sum().backward()
        torch.testing.assert_close(picks, torch.zeros_like(picks))
        torch.testing.assert_close(coeff.grad, torch.zeros_like(coeff.grad))

    def test_direction_not_hard_coded(self):
        tr, b, coeff = fixture()
        x = np.zeros_like(tr.x)
        x.flat[0] = 1
        mask = tr.mask[1]
        d = np.zeros_like(tr.dynamic[1])
        d[1:3, 3] = 1.
        for value in (-5., 0., 5.):
            coeff[1:3, 3] = value
            new = c.balance(b.numpy(), coeff.numpy(), d, mask, x)
            old = c.h8.balance(b.numpy(), coeff.numpy(), d, mask, x)
            self.assertAlmostEqual(float(new[1]-old[1]), -value)

    def test_independent_screen_and_side_effects(self):
        cpu = dict(h8=dict(original_step_over=7, severe=7, unstable=7, weighted_s=99.),
                   category=dict(original_step_over=2, severe=3, unstable=5, weighted_s=31.))
        fresh = dict(new_unstable=[], relative=-.1)
        stable = dict(episodes=12, relative=.01)
        self.assertTrue(c.screen(cpu, fresh, stable))
        self.assertFalse(c.screen(cpu, dict(fresh, new_unstable=[1]), stable))
        self.assertFalse(c.screen(cpu, fresh, dict(episodes=0)))
        self.assertFalse(c.screen(cpu, fresh, dict(stable, relative=.03)))
        cpu["category"]["severe"] = 7
        self.assertFalse(c.screen(cpu, fresh, stable))


if __name__ == "__main__":
    unittest.main()
