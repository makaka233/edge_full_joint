"""Exact checks of actual-action violation credit and its control variate."""
from unittest import TestCase

import torch
from torch.nn import functional as F

from training.learning import actual_constraint_terms


class TestActualConstraintLearning(TestCase):
    @staticmethod
    def inputs():
        generator = torch.Generator().manual_seed(15802)
        optional = torch.rand((3, 2, 22, 32), generator=generator) < .08
        coverage = F.one_hot(torch.randint(32, (3, 22), generator=generator), 32).bool()
        gates = torch.rand((3, 16), generator=generator) < .5
        need = torch.randint(1, 10, (22, 2), generator=generator).double()
        caps = torch.randint(8, 22, (3, 32, 2), generator=generator).double()
        return optional, coverage, gates, need, caps

    @staticmethod
    def direct_cost(optional, coverage, gates, need, caps):
        endpoints = optional | coverage[:, None]
        actual = torch.where(gates.repeat_interleave(2, 1)[:, None], endpoints[:, 1], endpoints[:, 0])
        used = torch.einsum("bij,iq->bjq", actual.double(), need.double())
        return (used/caps-1).clamp_min(0).sum((1, 2))

    def test_optional_finite_changes_and_inactive_credit(self):
        optional, coverage, gates, need, caps = self.inputs()
        saved = [t.clone() for t in (optional, coverage, gates)]
        cost, delta, _, _ = actual_constraint_terms(optional, coverage, gates, need, caps)
        torch.testing.assert_close(cost, self.direct_cost(optional, coverage, gates, need, caps))
        generator = torch.Generator().manual_seed(15803)
        for k in torch.randperm(optional.numel(), generator=generator)[:16]:
            index = tuple(int(v) for v in torch.unravel_index(k, optional.shape))
            b, e, i, j = index
            off, on = optional.clone(), optional.clone()
            off[index], on[index] = False, True
            c0 = self.direct_cost(off, coverage, gates, need, caps)
            c1 = self.direct_cost(on, coverage, gates, need, caps)
            _, d0, _, _ = actual_constraint_terms(off, coverage, gates, need, caps)
            _, d1, _, _ = actual_constraint_terms(on, coverage, gates, need, caps)
            torch.testing.assert_close(delta[index], c1[b]-c0[b], atol=1e-12, rtol=1e-12)
            torch.testing.assert_close(d0[index], d1[index], atol=1e-12, rtol=1e-12)
            if int(gates[b, j//2]) != e or coverage[b, i, j]:
                self.assertEqual(float(delta[index]), 0.)
        for original, after in zip(saved, (optional, coverage, gates), strict=True):
            torch.testing.assert_close(original, after)

    def test_every_coverage_position_and_gate_finite_difference(self):
        optional, coverage, gates, need, caps = self.inputs()
        _, _, cd, gd = actual_constraint_terms(optional, coverage, gates, need, caps)
        for b, i in ((0, 0), (1, 7), (2, 21)):
            absent = coverage.clone()
            absent[b, i] = False
            c0 = self.direct_cost(optional, absent, gates, need, caps)
            for j in range(32):
                selected = absent.clone()
                selected[b, i, j] = True
                c1 = self.direct_cost(optional, selected, gates, need, caps)
                _, _, changed, _ = actual_constraint_terms(optional, selected, gates, need, caps)
                torch.testing.assert_close(cd[b, i, j], c1[b]-c0[b], atol=1e-12, rtol=1e-12)
                torch.testing.assert_close(cd[b, i], changed[b, i], atol=1e-12, rtol=1e-12)
        for b in range(3):
            for g in range(16):
                off, on = gates.clone(), gates.clone()
                off[b, g], on[b, g] = False, True
                c0 = self.direct_cost(optional, coverage, off, need, caps)
                c1 = self.direct_cost(optional, coverage, on, need, caps)
                _, _, _, d0 = actual_constraint_terms(optional, coverage, off, need, caps)
                _, _, _, d1 = actual_constraint_terms(optional, coverage, on, need, caps)
                torch.testing.assert_close(gd[b, g], c1[b]-c0[b], atol=1e-12, rtol=1e-12)
                torch.testing.assert_close(d0[b, g], d1[b, g], atol=1e-12, rtol=1e-12)

    def test_three_local_gradients_equal_conditional_expectations(self):
        optional, coverage, gates, need, caps = self.inputs()
        _, od, cd, gd = actual_constraint_terms(optional, coverage, gates, need, caps)
        index = tuple(int(v) for v in torch.unravel_index(od.argmax(), od.shape))
        b = index[0]
        off, on = optional.clone(), optional.clone()
        off[index], on[index] = False, True
        costs = [self.direct_cost(o, coverage, gates, need, caps)[b] for o in (off, on)]
        logit = torch.tensor(.37, dtype=torch.float64, requires_grad=True)
        p = logit.sigmoid()
        exact = (1-p)*costs[0]+p*costs[1]
        local = p*od[index]
        torch.testing.assert_close(torch.autograd.grad(exact, logit, retain_graph=True)[0],
                                   torch.autograd.grad(local, logit)[0], atol=1e-12, rtol=1e-12)

        b, i = 1, 7
        costs = []
        for j in range(32):
            selected = coverage.clone()
            selected[b, i] = False
            selected[b, i, j] = True
            costs.append(self.direct_cost(optional, selected, gates, need, caps)[b])
        logits = torch.linspace(-1, 1, 32, dtype=torch.float64, requires_grad=True)
        p = logits.softmax(-1)
        exact, local = (p*torch.stack(costs)).sum(), (p*cd[b, i]).sum()
        torch.testing.assert_close(torch.autograd.grad(exact, logits, retain_graph=True)[0],
                                   torch.autograd.grad(local, logits)[0], atol=1e-12, rtol=1e-12)

        b, g = (int(v) for v in torch.unravel_index(gd.abs().argmax(), gd.shape))
        off, on = gates.clone(), gates.clone()
        off[b, g], on[b, g] = False, True
        costs = [self.direct_cost(optional, coverage, z, need, caps)[b] for z in (off, on)]
        logit = torch.tensor(-.23, dtype=torch.float64, requires_grad=True)
        p = logit.sigmoid()
        exact, local = (1-p)*costs[0]+p*costs[1], p*gd[b, g]
        torch.testing.assert_close(torch.autograd.grad(exact, logit, retain_graph=True)[0],
                                   torch.autograd.grad(local, logit)[0], atol=1e-12, rtol=1e-12)

    def test_control_variate_preserves_nonterminal_residual_and_illegal_credit(self):
        # A single gate changes actual violation. The arbitrary residual R
        # represents later outcomes too; it must remain in the score term.
        optional, coverage, gates, need, caps = self.inputs()
        _, _, _, gd = actual_constraint_terms(optional, coverage, gates, need, caps)
        b, g = (int(v) for v in torch.unravel_index(gd.abs().argmax(), gd.shape))
        costs = []
        for outcome in (False, True):
            draw = gates.clone()
            draw[b, g] = outcome
            costs.append(self.direct_cost(optional, coverage, draw, need, caps)[b])
        violations = torch.stack(costs)
        for residual in (torch.zeros(2, dtype=torch.float64), torch.tensor([.2, -.4], dtype=torch.float64)):
            logit = torch.tensor(.51, dtype=torch.float64, requires_grad=True)
            p = logit.sigmoid()
            probability = torch.stack((1-p, p))
            c = 2+violations+residual
            exact = (probability*c).sum()
            # Expected score estimator with sampling probabilities detached.
            estimated = (probability.detach()*(c-2-violations)*probability.log()).sum()+p*gd[b, g]
            torch.testing.assert_close(torch.autograd.grad(exact, logit, retain_graph=True)[0],
                                       torch.autograd.grad(estimated, logit)[0], atol=1e-12, rtol=1e-12)

    def test_scale_validation_and_quota_preserving_permutation(self):
        optional = torch.zeros((1, 2, 22, 32), dtype=torch.bool)
        coverage = F.one_hot(torch.zeros((1, 22), dtype=torch.long), 32).bool()
        gates = torch.zeros((1, 16), dtype=torch.bool)
        need, caps = torch.ones((22, 2)), torch.full((32, 2), 11.)
        cost, _, _, _ = actual_constraint_terms(optional, coverage, gates, need, caps)
        torch.testing.assert_close(cost, torch.tensor([2.], dtype=torch.float64))
        permutation = torch.arange(31, -1, -1)
        permuted = self.direct_cost(optional[..., permutation], coverage[..., permutation],
                                    gates, need, caps[permutation])
        torch.testing.assert_close(cost, permuted)
        bad = gates.double()
        bad[0, 0] = .5
        with self.assertRaisesRegex(ValueError, "gates"):
            actual_constraint_terms(optional, coverage, bad, need, caps)
        absent = coverage.clone()
        absent[0, 0] = False
        with self.assertRaisesRegex(ValueError, "exactly one"):
            actual_constraint_terms(optional, absent, gates, need, caps)
