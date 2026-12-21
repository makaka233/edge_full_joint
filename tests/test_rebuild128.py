"""No engine advancement or optimizer updates."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
import torch
from torch import nn

from agents.deployment.adaptive import Coverage
from agents.deployment.hierarchy import CAP, NEED, decision
from agents.deployment.placement import PlacementPolicy, PlacementAgent
from training.placement_cli import visible
from training.graph_attention import state
if __package__:
    from .report_rebuild128 import verdict
else:
    from report_rebuild128 import verdict


class Constant(nn.Module):
    def encode(self, inputs):
        return inputs

    def forward(self, encoded, active, width):
        return torch.zeros(2, 22, 32, dtype=torch.double), torch.zeros(2, dtype=torch.double)


class TestPlacement(unittest.TestCase):
    def setUp(self):
        self.caps = tuple(k for k, n in CAP.items() for _ in range(n))
        self.frame = np.zeros(157)
        self.frame[32:96] = np.array(self.caps).T.flatten()
        self.obs = np.zeros(13160)
        self.source = Coverage(Constant())
        self.policy = PlacementPolicy(Constant())
        self.policy.import_generator(self.source)

    @torch.no_grad()
    def test_no_timing_parameters(self):
        self.assertFalse(hasattr(self.policy, "keep_logit"))
        self.assertEqual(set(self.policy.state_dict()), set(self.source.state_dict())-{"retain"})
        self.assertIn("retain", self.source.state_dict())
        self.assertEqual(self.policy.spread.item(), self.source.spread.item())

    @torch.no_grad()
    def test_same_matrix_still_has_generator_probability(self):
        rng = lambda: np.random.default_rng(128)
        x, lp, _ = decision(self.source, None, self.caps, rng())
        self.obs[6144:6848] = x.flatten()
        inputs = state(self.obs, 24, self.frame, 3)
        self.source.retain.fill_(100.)
        self.assertGreater(self.source.keep_logit(inputs, self.caps).item(), 90)
        agent = PlacementAgent.__new__(PlacementAgent)
        agent.actor = self.policy
        t = agent.act(self.obs, 24, self.frame, 3, rng())
        np.testing.assert_array_equal(x, t.action)
        self.assertTrue(x.any(1).all() and (x.T @ NEED <= self.caps).all())
        self.assertLess(t.logp, -1.)
        self.assertAlmostEqual(lp.item(), t.logp, places=9)
        replay = decision(self.policy, inputs, self.caps, action=x)[1]
        self.assertAlmostEqual(replay.item(), t.logp, places=9)

    def test_visible(self):
        with TemporaryDirectory() as folder:
            path = Path(folder)/"obs.npz"
            for valid in (24, 8):
                np.savez(path, obs=self.obs, frame=self.frame, valid=valid, period=3)
                if valid == 24:
                    self.assertEqual(visible(path)[1], valid)
                else:
                    with self.assertRaises(ValueError):
                        visible(path)
            self.frame[32] += .25
            np.savez(path, obs=self.obs, frame=self.frame, valid=24, period=3)
            with self.assertRaises(ValueError):
                visible(path)


class TestProtocol(unittest.TestCase):
    def test_all_four_criteria_are_required(self):
        a = dict(continuous=12, severe=2)
        b = dict(continuous=13, severe=2)
        c = dict(new=[], time=[3., 2.])
        self.assertTrue(verdict(a, b, c))
        self.assertFalse(verdict(a, a, c))
        self.assertFalse(verdict(a, dict(b, severe=3), c))
        self.assertFalse(verdict(a, b, dict(c, new=[1])))
        self.assertFalse(verdict(a, b, dict(c, time=[3., 3.])))
        self.assertFalse(verdict(a, b, dict(c, time=[None, None])))
