"""No simulator advance. Check probabilities, prefix derivatives and old inputs."""
import unittest

import numpy as np
import torch

from agents.deployment.feasibility import Feasibility
from agents.deployment.model import AgentD
from agents.deployment.observation import encode
from agents.deployment.policy import Decision, decode, feedback_probabilities, path_log_prob
from training.environment import load_library, read_catalog
from training.rollout import FEEDBACK_ROOT, ROOT


def check_path(scores, decision, cpu):
    """Scalar reference in actual traversal order, using raw Gcycles/s."""
    p = scores.double().sigmoid().detach().numpy()
    error = np.zeros(len(p))
    probabilities = np.zeros_like(p)
    for v in decision.nodes:
        for k in decision.stages[v]:
            if not decision.free[k, v]:
                continue
            q = np.clip(p[k, v] + error[k] / max(cpu), 0., 1.)
            probabilities[k, v] = q
            error[k] += cpu[v] * (p[k, v] - decision.layout[k, v])
            if abs(error[k]) > max(cpu) + 1e-12:
                raise AssertionError("stage discrepancy exceeds one largest CPU")
    return probabilities[:, decision.nodes][decision.free[:, decision.nodes]]


class FeedbackTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        cls.cat = read_catalog(load_library(FEEDBACK_ROOT / "engine.dll"))
        cls.check = Feasibility(cls.cat.nodes[:, 1:], cls.cat.stages[:, 6:])

    def test_independent_stage_bias(self):
        torch.manual_seed(20261216)
        baseline = AgentD(self.cat)
        torch.manual_seed(20261216)
        model = AgentD(self.cat, feedback=True)
        for name, value in baseline.state_dict().items():
            self.assertTrue(torch.equal(value, model.state_dict()[name]))
        raw = np.zeros(7016)
        raw[:6848] = np.nan
        inputs = encode(raw, 0)
        logits, value = model(inputs)
        ref, ref_value = baseline(inputs)
        self.assertTrue(torch.equal(logits, ref) and torch.equal(value, ref_value))
        logits[3].mean().backward()
        torch.testing.assert_close(model.stage_bias.grad, torch.eye(22)[3])

    def test_prefix_gradient(self):
        # The first bit affects the second. The physically forced bit does not.
        decision = Decision(np.array([[1, 0, 1]], dtype=np.uint8),
                            np.array([[True, True, False]]), np.array([1, 2, 0]),
                            np.zeros((3, 1), dtype=int))
        weights = torch.tensor([1., .5, .75], dtype=torch.double)
        z = torch.tensor([[-.4, .1, 1.]], dtype=torch.double, requires_grad=True)
        self.assertTrue(torch.autograd.gradcheck(lambda x: path_log_prob(x, decision, weights), (z,)))
        path_log_prob(z, decision, weights).backward()
        self.assertEqual(z.grad[0, 2], 0)
        p = z.detach().sigmoid()[0]
        expected = -p[1] + .5 * p[1] * (1 - p[1]) / (p[0] + .5 * p[1])
        torch.testing.assert_close(z.grad[0, 1], expected)

    def test_clipped_branch_and_later_gradient(self):
        # First skip makes the second selection certain. The second base
        # probability still contributes to the third decision.
        d = Decision(np.array([[0, 1, 1]], dtype=np.uint8), np.ones((1, 3), bool),
                     np.arange(3), np.zeros((3, 1), int))
        w = torch.ones(3, dtype=torch.double)
        z = torch.logit(torch.tensor([[.8, .4, .5]], dtype=torch.double)).requires_grad_()
        q, _ = feedback_probabilities(z, d, w)
        np.testing.assert_allclose(q.detach(), [.8, 1., .7])
        self.assertTrue(torch.autograd.gradcheck(lambda x: path_log_prob(x, d, w), (z,)))
        d.layout[0, 1] = 0
        with self.assertRaises(ValueError):
            path_log_prob(z, d, w)

    def check_scores(self, scores, weights, seed):
        d = decode(scores.numpy(), self.check, np.random.default_rng(seed), weights)
        self.check.validate(d.layout)
        expected = check_path(scores, d, self.cat.nodes[:, 0])
        actual, taken = feedback_probabilities(scores, d, weights)
        np.testing.assert_allclose(actual, expected, rtol=0, atol=1e-14)
        expected_log = np.log(np.where(taken.numpy(), expected, 1 - expected)).sum()
        self.assertAlmostEqual(path_log_prob(scores, d, weights).item(), expected_log, places=9)

    def test_extreme_scores(self):
        model = AgentD(self.cat, feedback=True)
        for z in (-1000., 0., 1000.):
            self.check_scores(torch.full((22, 32), z), model.feedback_cpu, 6)

    def test_recorded_observations(self):
        first = ROOT / "train-r1/actions-0003.pt"
        if not first.exists():
            self.skipTest("optional REBUILD06 observations not present")
        batch = torch.load(first, map_location="cpu", weights_only=False)
        torch.manual_seed(20261216)
        model = AgentD(self.cat, feedback=True)
        with torch.no_grad():
            for seed, steps in batch.items():
                for step in steps:
                    z, _ = model(encode(*step["observation"]))
                    self.check_scores(z, model.feedback_cpu, seed)


if __name__ == "__main__":
    unittest.main()
