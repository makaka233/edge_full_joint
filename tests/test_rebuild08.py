"""Verify that only the new scalar can move the feasible-pair mean."""
import unittest

import numpy as np
import torch

from agents.deployment.model import AgentD
from agents.deployment.observation import encode
from training.environment import Environment, load_library, read_catalog
from training.rollout import CENTER_ROOT


class CenteredPolicyTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        dll = load_library(CENTER_ROOT / "engine.dll")
        cat = read_catalog(dll)
        with Environment(dll, 1, 2) as env:
            self.obs = encode(*env.observe())
        torch.manual_seed(20261216)
        self.base = AgentD(cat, feedback=True)
        torch.manual_seed(20261216)
        self.model = AgentD(cat, feedback=True, center=True)
        self.mask = torch.from_numpy(np.all(cat.stages[:, None, -2:] <= cat.nodes[:, 1:], axis=-1))

    def test_cold_initialization(self):
        self.assertTrue(torch.equal(self.model.fits, self.mask))
        old, old_value = self.base(self.obs)
        new, new_value = self.model(self.obs)
        self.assertTrue(torch.equal(old, new))
        self.assertTrue(torch.equal(old_value, new_value))
        self.assertTrue(self.model.mean_logit.requires_grad)
        torch.testing.assert_close(new[self.mask].mean(), self.model.mean_logit)

    def test_mean_jacobian(self):
        scores, _ = self.model(self.obs)
        scores[self.mask].mean().backward()
        self.assertAlmostEqual(self.model.mean_logit.grad.item(), 1., places=6)
        for name, p in self.model.named_parameters():
            if name != "mean_logit" and p.grad is not None:
                self.assertLess(p.grad.abs().max().item(), 1e-6, name)

    def test_translation_and_contrasts(self):
        with torch.no_grad():
            old, _ = self.model(self.obs)
            self.model.actor[-1].bias.add_(4.)
            shifted, _ = self.model(self.obs)
            torch.testing.assert_close(old, shifted, rtol=0, atol=1e-6)
            self.model.stage_bias[3].add_(1.)
            changed, _ = self.model(self.obs)
            torch.testing.assert_close(changed[self.mask].mean(), self.model.mean_logit)
            torch.testing.assert_close(changed[3] - changed[4], old[3] - old[4] + 1.)
            self.model.mean_logit.add_(.25)
            final, _ = self.model(self.obs)
            torch.testing.assert_close(final, changed + .25)


if __name__ == "__main__":
    unittest.main()
