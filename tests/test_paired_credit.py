"""Mathematical checks for real-cost paired log-ratio regression."""

import math
import unittest

import torch

from training.paired_credit import (
    DEFAULT_ETA,
    paired_credit_diagnostics,
    paired_log_ratio_loss,
    paired_log_ratio_residual,
)


class PairedCreditTests(unittest.TestCase):
    def test_zero_effect_has_zero_sample_gradient_at_frozen_policy(self):
        a = torch.tensor([-0.3, -12.0], requires_grad=True)
        b = torch.tensor([-1.2, -0.1], requires_grad=True)
        loss = paired_log_ratio_loss(a, b, a.detach(), b.detach(),
                                     [75.0, 0.4], [75.0, 0.4])
        loss.backward()
        self.assertEqual(loss.item(), 0.0)
        self.assertTrue(torch.equal(a.grad, torch.zeros_like(a)))
        self.assertTrue(torch.equal(b.grad, torch.zeros_like(b)))

    def test_rare_category_receives_logit_difference_gradient(self):
        logits = torch.tensor([-30.0, 30.0], dtype=torch.float64,
                              requires_grad=True)
        new = logits.log_softmax(0)
        self.assertLess(new[0].exp().item(), 1e-20)
        loss = paired_log_ratio_loss(new[0], new[1], new[0].detach(),
                                     new[1].detach(), 0.0, 0.1/DEFAULT_ETA)
        loss.backward()
        self.assertAlmostEqual(loss.item(), 0.01, places=12)
        torch.testing.assert_close(logits.grad,
                                   torch.tensor([-0.2, 0.2], dtype=torch.float64))

    def test_one_period_improvement_is_not_diluted_in_target(self):
        reference_arrivals = 147_873_600.0
        period_arrivals = 122.25*7200
        difference = -0.1*period_arrivals/reference_arrivals
        self.assertAlmostEqual(difference, -0.1/168)
        zero = torch.tensor(0.0, requires_grad=True)
        residual = paired_log_ratio_residual(zero, zero, 0.0, 0.0,
                                              0.25+difference, 0.25)
        self.assertAlmostEqual(residual.item(), -0.1, places=12)

    def test_later_cost_can_reverse_the_current_period_gain(self):
        # Improving one period by 0.1 s does not erase an adverse later suffix.
        one_period_gain = -0.1/168
        future_cost = 0.02
        a = torch.tensor(0.0, requires_grad=True)
        b = torch.tensor(0.0, requires_grad=True)
        residual = paired_log_ratio_residual(
            a, b, 0.0, 0.0, 0.25+one_period_gain+future_cost, 0.25)
        self.assertAlmostEqual(residual.item(), 3.26, places=12)
        residual.square().backward()
        self.assertGreater(a.grad.item(), 0.0)
        self.assertLess(b.grad.item(), 0.0)

    def test_common_prefix_subtraction_preserves_credit(self):
        a = torch.tensor(-0.4, dtype=torch.float64)
        b = torch.tensor(-1.3, dtype=torch.float64)
        full = paired_log_ratio_residual(a, b, -0.4, -1.3, 128.25, 128.5)
        suffix = paired_log_ratio_residual(a, b, -0.4, -1.3, 0.25, 0.5)
        self.assertEqual(full.item(), suffix.item())

    def test_gibbs_tilt_is_zero_population_residual(self):
        old_logits = torch.tensor([1.0, -1.0, 0.5], dtype=torch.float64)
        costs = torch.tensor([0.3, 0.6, 0.1], dtype=torch.float64)
        eta = 2.0
        old = old_logits.log_softmax(0)
        new = (old_logits-eta*costs).log_softmax(0)
        self.assertAlmostEqual(new.exp().sum().item(), 1.0)
        for a in range(3):
            for b in range(3):
                residual = paired_log_ratio_residual(
                    new[a], new[b], old[a], old[b], costs[a], costs[b], eta=eta)
                self.assertAlmostEqual(residual.item(), 0.0, places=14)

    def test_old_probabilities_and_measured_costs_are_constants(self):
        a = torch.tensor(-0.3, requires_grad=True)
        b = torch.tensor(-1.0, requires_grad=True)
        old_a = torch.tensor(-0.4, requires_grad=True)
        old_b = torch.tensor(-0.9, requires_grad=True)
        cost_a = torch.tensor(0.4, requires_grad=True)
        cost_b = torch.tensor(0.3, requires_grad=True)
        loss = paired_log_ratio_loss(a, b, old_a, old_b, cost_a, cost_b)
        loss.backward()
        self.assertIsNotNone(a.grad)
        self.assertIsNotNone(b.grad)
        for frozen in (old_a, old_b, cost_a, cost_b):
            self.assertIsNone(frozen.grad)

    def test_failure_target_is_exposed_without_clipping(self):
        zero = torch.zeros(2, dtype=torch.float64)
        costs_a = [0.1/168, 90.0]
        costs_b = [0.0, 0.0]
        residual = paired_log_ratio_residual(zero, zero, zero, zero,
                                              costs_a, costs_b)
        self.assertAlmostEqual(residual[0].item(), 0.1)
        self.assertEqual(residual[1].item(), 15_120.0)
        diagnostics = paired_credit_diagnostics(
            residual, costs_a, costs_b, risk_a=[False, True],
            risk_b=[False, False])
        self.assertEqual(diagnostics["normal_pairs"], 1)
        self.assertEqual(diagnostics["risk_pairs"], 1)
        self.assertEqual(diagnostics["mixed_risk_pairs"], 1)
        self.assertAlmostEqual(diagnostics["normal_target_abs_max"], 0.1)
        self.assertEqual(diagnostics["risk_target_abs_max"], 15_120.0)
        self.assertGreater(diagnostics["loss_mean"], 100_000_000)

    def test_empty_diagnostic_group_has_no_fabricated_maximum(self):
        zero = torch.tensor(0.0)
        diagnostics = paired_credit_diagnostics(zero, 1.0, 1.0,
                                                 risk_a=False, risk_b=False)
        self.assertEqual(diagnostics["risk_pairs"], 0)
        self.assertIsNone(diagnostics["risk_target_abs_max"])

    def test_reductions_are_explicit(self):
        zero = torch.zeros(2)
        args = (zero, zero, zero, zero, [0.1, 0.2], [0.0, 0.0])
        each = paired_log_ratio_loss(*args, eta=1.0, reduction="none")
        self.assertAlmostEqual(paired_log_ratio_loss(*args, eta=1.0).item(),
                               each.mean().item())
        self.assertAlmostEqual(paired_log_ratio_loss(*args, eta=1.0,
                                                     reduction="sum").item(),
                               each.sum().item())
        with self.assertRaises(ValueError):
            paired_log_ratio_loss(*args, reduction="median")

    def test_rejects_cross_batch_broadcasting_and_nonfinite_inputs(self):
        zero = torch.zeros(2)
        with self.assertRaises(ValueError):
            paired_log_ratio_loss(zero, torch.zeros(2, 1), zero, zero, 0.0, 0.0)
        with self.assertRaises(ValueError):
            paired_log_ratio_loss(zero, zero, zero, zero,
                                   torch.zeros(2, 1), 0.0)
        for eta in (0.0, -1.0, math.inf, math.nan):
            with self.assertRaises(ValueError):
                paired_log_ratio_loss(zero, zero, zero, zero, 0.0, 0.0, eta=eta)
        with self.assertRaises(ValueError):
            paired_log_ratio_loss(zero, zero, zero, zero, math.nan, 0.0)
        with self.assertRaises(ArithmeticError):
            paired_log_ratio_loss(zero, zero, zero, zero, 90.0, 0.0, eta=1e308)
        with self.assertRaises(ArithmeticError):
            paired_log_ratio_loss(zero, zero, zero, zero, 9.5e153, 0.0,
                                   eta=1.0, reduction="sum")


if __name__ == "__main__":
    unittest.main()
