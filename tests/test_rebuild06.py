"""Agent-D accounting, policy identity and learning invariants."""
import unittest

import numpy as np
import torch

from agents.deployment.feasibility import Feasibility
from agents.deployment.inference import sample
from agents.deployment.model import AgentD
from training.a2c import losses, peer_advantage, update
from training.environment import Environment, Report, load_library, read_catalog
from training.rollout import DLL, results
from training.trajectory import Lane


class DeploymentRunTests(unittest.TestCase):
    def test_other_lanes_only(self):
        # Timesteps aligned by lane, not by location in the flattened tensor.
        x = torch.tensor([2., 4., 8., 5., 0., 3., 2.], requires_grad=True)
        adv = peer_advantage(x, [3, 2, 2])
        torch.testing.assert_close(adv, torch.tensor([-2., 3., 8., 2.5, -3., -.5, 0.]))
        self.assertFalse(adv.requires_grad)
        v = torch.tensor([3., 3.], requires_grad=True)
        p = torch.zeros(2, requires_grad=True)
        actor, critic = losses(v, torch.tensor([1., 5.]), p, [1, 1], 2)
        actor.backward()
        torch.testing.assert_close(p.grad, torch.tensor([-2., 2.]))
        self.assertIsNone(v.grad)
        self.assertEqual(critic.item(), 2.)

    def test_no_partial_mean(self):
        cfg = dict(lanes=2, eval_groups=1, train_groups=1)
        a = Lane(1, 3, Report(7201, 100, 100, 0, 20., 0., True))
        b = Lane(2, 4, Report(7200, 200, 199, 1, 39., 1., False))
        state = dict(finished=[a.result()], lanes=[b], tick=2, updates=[])
        self.assertIsNone(results(state, cfg, "eval")["mean_ms"])
        b.report = Report(7202, 200, 200, 0, 70., 0., True)
        state.update(lanes=[], finished=[a.result(), b.result()])
        self.assertEqual(results(state, cfg, "eval")["mean_ms"], 300.)
        self.assertIsNone(results(state, cfg, "train")["mean_ms"])

    def test_sample_and_bootstrap(self):
        torch.set_num_threads(1)
        dll = load_library(DLL)
        cat = read_catalog(dll)
        model = AgentD(cat)
        check = Feasibility(cat.nodes[:, 1:], cat.stages[:, 6:])
        with Environment(dll, 1, 2) as env:
            obs = env.observe()
            lane = Lane(1, 33)
            first = lane.choose(env, model, check)
            restored = Lane(1, 33, rng_state=lane.rng_state)
            action = lane.choose(env, model, check)
            other = restored.choose(env, model, check)
            for key, val in other["decision"].items():
                np.testing.assert_array_equal(val, action["decision"][key])
            with self.assertRaises(ValueError):
                sample(obs, model, None, check)
        opt = torch.optim.Adam(model.parameters(), lr=1e-4)
        cfg = dict(critic_weight=.5, max_grad_norm=.1, regular_decisions=2, peer_baseline=True)
        metrics = update(model, opt, [([dict(first, cost=1.)], obs),
                                      ([dict(action, cost=2.)], None)], cfg)
        self.assertEqual(metrics["bootstrap"], [first["value"], 0.])
        self.assertAlmostEqual(metrics["targets"][0], 1. + first["value"], places=6)
        self.assertEqual(metrics["targets"][1], 2.)
        self.assertLessEqual(torch.cat([p.grad.flatten() for p in model.parameters()]).norm(), .10001)


if __name__ == "__main__":
    unittest.main()
