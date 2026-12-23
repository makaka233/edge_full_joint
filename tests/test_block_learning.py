"""Small exact checks of certificate reward credit; no simulator or training."""
from unittest import TestCase

import torch

from training.learning import block_constraint_terms


class TestBlockLearning(TestCase):
    @staticmethod
    def inputs():
        generator = torch.Generator().manual_seed(15602)
        bits = torch.rand((3, 2, 22, 32), generator=generator) < .08
        need = torch.randint(1, 10, (22, 2), generator=generator).double()
        caps = torch.randint(8, 22, (3, 32, 2), generator=generator).double()
        return bits, need, caps

    def test_conditional_difference_matches_eight_direct_finite_changes(self):
        bits, need, caps = self.inputs()
        original = bits.clone()
        _, delta = block_constraint_terms(bits, need, caps)
        generator = torch.Generator().manual_seed(15603)
        positions = torch.randperm(bits.numel(), generator=generator)[:8]
        for position in positions.tolist():
            b, e, i, j = torch.unravel_index(torch.tensor(position), bits.shape)
            off, on = bits.clone(), bits.clone()
            off[b, e, i, j] = False
            on[b, e, i, j] = True
            c0, d0 = block_constraint_terms(off, need, caps)
            c1, d1 = block_constraint_terms(on, need, caps)
            torch.testing.assert_close(delta[b, e, i, j], c1[b]-c0[b], atol=1e-14, rtol=1e-12)
            # Conditional credit must not depend on the sampled value of this bit.
            torch.testing.assert_close(d0[b, e, i, j], d1[b, e, i, j], atol=1e-14, rtol=1e-12)
        torch.testing.assert_close(bits, original)

    def test_local_expectation_matches_direct_autograd_for_one_bernoulli(self):
        bits = torch.zeros((1, 2, 22, 32), dtype=torch.bool)
        bits[0, 1, 0, 0] = True
        need, caps = torch.ones((22, 2)), torch.full((32, 2), 100.)
        off, on = bits.clone(), bits.clone()
        on[0, 0, 0, 0] = True
        c0, _ = block_constraint_terms(off, need, caps)
        c1, delta = block_constraint_terms(on, need, caps)
        logits = torch.tensor(.37, dtype=torch.float64, requires_grad=True)
        probability = logits.sigmoid()
        exact = probability*c1[0]+(1-probability)*c0[0]
        local = probability*delta[0, 0, 0, 0].detach()
        exact_gradient = torch.autograd.grad(exact, logits, retain_graph=True)[0]
        local_gradient = torch.autograd.grad(local, logits)[0]
        torch.testing.assert_close(local_gradient, exact_gradient, atol=1e-14, rtol=1e-12)
        torch.testing.assert_close(exact_gradient, -probability.detach()*(1-probability.detach())/22)

    def test_cost_scaling_and_per_batch_capacities(self):
        bits = torch.zeros((2, 2, 22, 32), dtype=torch.uint8)
        need = torch.ones((22, 2))
        caps = torch.ones((2, 32, 2))*100
        empty, _ = block_constraint_terms(bits, need, caps)
        torch.testing.assert_close(empty, torch.ones(2, dtype=torch.float64))
        # Every row is covered in either endpoint, in one block. Only batch 0
        # has overloaded column 0: two endpoints x two resources, excess 1.
        bits[:, :, :, 0] = 1
        caps[0, 0] = 11
        cost, _ = block_constraint_terms(bits, need, caps)
        torch.testing.assert_close(cost, torch.tensor([4/128, 0.], dtype=torch.float64))

    def test_rejects_nonbinary_and_invalid_resources(self):
        bits, need, caps = self.inputs()
        bad = bits.double()
        bad[0, 0, 0, 0] = .5
        with self.assertRaisesRegex(ValueError, "binary"):
            block_constraint_terms(bad, need, caps)
        caps[0, 0, 0] = 0
        with self.assertRaisesRegex(ValueError, "resource"):
            block_constraint_terms(bits, need, caps)
