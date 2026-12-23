"""Exact resource-credit checks; no simulator, solver or learned checkpoint."""
from unittest import TestCase

import torch
from torch.nn import functional as F

from training.learning import coverage_constraint_terms


class TestCoverageLearning(TestCase):
    @staticmethod
    def inputs():
        generator = torch.Generator().manual_seed(15702)
        optional = torch.rand((3, 2, 22, 32), generator=generator) < .08
        coverage = F.one_hot(torch.randint(32, (3, 22), generator=generator), 32).bool()
        need = torch.randint(1, 10, (22, 2), generator=generator).double()
        caps = torch.randint(8, 22, (3, 32, 2), generator=generator).double()
        return optional, coverage, need, caps

    @staticmethod
    def direct_cost(optional, coverage, need, caps):
        endpoints = optional | coverage[:, None]
        used = torch.einsum("beij,iq->bejq", endpoints.double(), need.double())
        if caps.ndim == 2:
            caps = caps.expand(len(optional), -1, -1)
        return (used/caps[:, None]-1).clamp_min(0).mean((1, 2, 3))

    def test_optional_credit_matches_direct_finite_changes(self):
        optional, coverage, need, caps = self.inputs()
        saved_optional, saved_coverage = optional.clone(), coverage.clone()
        cost, delta, _ = coverage_constraint_terms(optional, coverage, need, caps)
        torch.testing.assert_close(cost, self.direct_cost(optional, coverage, need, caps))
        positions = [(0, 0, 0, int(coverage[0, 0].nonzero()[0])),
                     (1, 1, 7, int(coverage[1, 7].nonzero()[0]))]
        generator = torch.Generator().manual_seed(15703)
        for k in torch.randperm(optional.numel(), generator=generator)[:12]:
            positions.append(tuple(int(v) for v in torch.unravel_index(k, optional.shape)))
        for b, e, i, j in positions:
            off, on = optional.clone(), optional.clone()
            off[b, e, i, j] = False
            on[b, e, i, j] = True
            c0 = self.direct_cost(off, coverage, need, caps)
            c1 = self.direct_cost(on, coverage, need, caps)
            _, d0, _ = coverage_constraint_terms(off, coverage, need, caps)
            _, d1, _ = coverage_constraint_terms(on, coverage, need, caps)
            torch.testing.assert_close(delta[b, e, i, j], c1[b]-c0[b], atol=1e-14, rtol=1e-12)
            torch.testing.assert_close(d0[b, e, i, j], d1[b, e, i, j], atol=1e-14, rtol=1e-12)
            if coverage[b, i, j]:
                self.assertEqual(float(delta[b, e, i, j]), 0.)
        torch.testing.assert_close(optional, saved_optional)
        torch.testing.assert_close(coverage, saved_coverage)

    def test_every_categorical_position_matches_direct_cost(self):
        optional, coverage, need, caps = self.inputs()
        _, _, delta = coverage_constraint_terms(optional, coverage, need, caps)
        for b, i in ((0, 0), (1, 7), (2, 21)):
            absent = coverage.clone()
            absent[b, i] = False
            c0 = self.direct_cost(optional, absent, need, caps)
            for j in range(32):
                selected = absent.clone()
                selected[b, i, j] = True
                c1 = self.direct_cost(optional, selected, need, caps)
                _, _, changed_delta = coverage_constraint_terms(optional, selected, need, caps)
                torch.testing.assert_close(delta[b, i, j], c1[b]-c0[b], atol=1e-14, rtol=1e-12)
                # Conditional credit must not depend on this stage's draw.
                torch.testing.assert_close(changed_delta[b, i], delta[b, i], atol=1e-14, rtol=1e-12)

    def test_categorical_local_gradient_equals_exact_conditional_expectation(self):
        optional, coverage, need, caps = self.inputs()
        _, _, delta = coverage_constraint_terms(optional, coverage, need, caps)
        b, i = 1, 7
        costs = []
        for j in range(32):
            selected = coverage.clone()
            selected[b, i] = False
            selected[b, i, j] = True
            costs.append(self.direct_cost(optional, selected, need, caps)[b])
        logits = torch.linspace(-1, 1, 32, dtype=torch.float64, requires_grad=True)
        p = logits.softmax(-1)
        exact = (p*torch.stack(costs)).sum()
        local = (p*delta[b, i]).sum()
        exact_gradient = torch.autograd.grad(exact, logits, retain_graph=True)[0]
        local_gradient = torch.autograd.grad(local, logits)[0]
        torch.testing.assert_close(local_gradient, exact_gradient, atol=1e-14, rtol=1e-12)
        self.assertGreater(float(exact_gradient.abs().sum()), 0.)

    def test_optional_local_gradient_equals_exact_conditional_expectation(self):
        optional, coverage, need, caps = self.inputs()
        _, delta, _ = coverage_constraint_terms(optional, coverage, need, caps)
        index = tuple(int(v) for v in torch.unravel_index(delta.argmax(), delta.shape))
        b, e, i, j = index
        off, on = optional.clone(), optional.clone()
        off[index] = False
        on[index] = True
        c0 = self.direct_cost(off, coverage, need, caps)[b]
        c1 = self.direct_cost(on, coverage, need, caps)[b]
        logits = torch.tensor(.37, dtype=torch.float64, requires_grad=True)
        p = logits.sigmoid()
        exact = (1-p)*c0+p*c1
        local = p*delta[index]
        exact_gradient = torch.autograd.grad(exact, logits, retain_graph=True)[0]
        local_gradient = torch.autograd.grad(local, logits)[0]
        torch.testing.assert_close(local_gradient, exact_gradient, atol=1e-14, rtol=1e-12)
        self.assertGreater(float(exact_gradient), 0.)

    def test_known_scaling_and_shared_capacities(self):
        optional = torch.zeros((2, 2, 22, 32), dtype=torch.bool)
        coverage = F.one_hot(torch.zeros((2, 22), dtype=torch.long), 32).bool()
        need = torch.ones((22, 2))
        caps = torch.full((2, 32, 2), 100.)
        caps[0, 0] = 11
        cost, _, _ = coverage_constraint_terms(optional, coverage, need, caps)
        torch.testing.assert_close(cost, torch.tensor([4/128, 0.], dtype=torch.float64))
        global_cost, _, _ = coverage_constraint_terms(optional, coverage, need, caps[0])
        torch.testing.assert_close(global_cost, cost[0].repeat(2))
        # With no resource excess, coverage itself has no positive penalty.
        zero, _, _ = coverage_constraint_terms(optional, coverage, need, caps[1])
        torch.testing.assert_close(zero, torch.zeros(2, dtype=torch.float64))

    def test_invalid_latent_samples_and_resources_are_rejected(self):
        optional, coverage, need, caps = self.inputs()
        bad_optional = optional.double()
        bad_optional[0, 0, 0, 0] = .5
        with self.assertRaisesRegex(ValueError, "binary"):
            coverage_constraint_terms(bad_optional, coverage, need, caps)
        absent = coverage.clone()
        absent[0, 0] = False
        with self.assertRaisesRegex(ValueError, "exactly one"):
            coverage_constraint_terms(optional, absent, need, caps)
        multiple = coverage.clone()
        multiple[0, 0] = True
        with self.assertRaisesRegex(ValueError, "exactly one"):
            coverage_constraint_terms(optional, multiple, need, caps)
        caps[0, 0, 0] = 0
        with self.assertRaisesRegex(ValueError, "resource"):
            coverage_constraint_terms(optional, coverage, need, caps)
