"""REBUILD10 checks that do not use any scored simulation periods."""
from itertools import product
import unittest

import numpy as np
import torch

from agents.deployment.model import AgentD
from agents.deployment.observation import encode
from training.a2c import losses, ratio_targets
from training.environment import Environment, load_library, read_catalog
from training.rollout import RATIO_ROOT


def example(bit):
    # Select only the second decision. First contributes (D,N)=(10,100).
    count, delay = (100, 44) if bit else (50, 30)
    final = dict(arrived=100+count, pending=0, delay=10+delay, done=True)
    return ([dict(cost=10/175, arrivals=100),
             dict(cost=delay/175, arrivals=count, report=final)], None)


class RatioTests(unittest.TestCase):
    def test_expected_gradient(self):
        # J=(40+14*p)/(150+50*p), p=sigmoid(theta), theta=0.
        # The chosen K=175 equals E[N] here, so the scales coincide.
        mean = 0.
        for bits in product((0, 1), repeat=8):
            targets = ratio_targets([example(b) for b in bits], 175.)
            theta = torch.tensor(0., dtype=torch.double, requires_grad=True)
            x = theta.new_tensor(bits)
            log_probs = x*theta-torch.nn.functional.softplus(theta)
            v = torch.full_like(log_probs, .25, requires_grad=True)
            actor, _ = losses(v, theta.new_tensor(targets[1::2]), log_probs, normalizer=8)
            actor.backward()
            self.assertIsNone(v.grad)
            mean += theta.grad.item()/256
        self.assertAlmostEqual(mean, 25/175**2, places=12)

    def test_tail_and_truncation(self):
        steps, _ = example(0)
        steps.append(dict(cost=2/175, arrivals=0,
                          report=dict(arrived=150, pending=0, delay=42, done=True)))
        targets = ratio_targets([(steps, None), example(1)], 175.)
        self.assertAlmostEqual(targets[2], 200*2/175**2)
        self.assertAlmostEqual(targets[0]+targets[3], 0.)
        with self.assertRaises(ValueError):
            ratio_targets([(steps, object()), example(1)], 175.)

    def test_time_is_critic_only(self):
        torch.set_num_threads(1)
        torch.manual_seed(20261216)
        dll = load_library(RATIO_ROOT / "engine.dll")
        model = AgentD(read_catalog(dll), feedback=True, center=True, occupancy=True)
        with Environment(dll, 50000, 2, occupancy=True) as env:
            raw, n = env.observe()
            self.assertEqual(raw.size, 13160)
            self.assertEqual(n, 0)
            self.assertEqual(env.audit()["marks"], 0)
        obs = encode(raw, n)
        first, v = model(obs, 1.)
        last, w = model(obs, 0.)
        self.assertTrue(torch.equal(first, last))
        self.assertNotEqual(v.item(), w.item())
        raw[:256] = 0.
        raw[6144:6848] = 0.
        raw[7016:7016+256] = 0.
        raw[7016+2*8+3] = 3.
        obs = encode(raw, 1)
        self.assertAlmostEqual(obs.history[2, 3, 47].item(), np.log(4), places=6)
        self.assertEqual(obs.history[:, :, -24:].sum().item(), 256)
        raw[-1] = 0.
        with self.assertRaises(ValueError):
            encode(raw, 1)
