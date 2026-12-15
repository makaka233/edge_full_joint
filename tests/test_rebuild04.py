"""No simulation advance or optimizer step in these tests."""
import itertools
import unittest

import numpy as np
import torch

from agents.deployment.feasibility import Feasibility
from agents.deployment.model import AgentD
from agents.deployment.observation import encode
from agents.deployment.policy import decode, path_log_prob
from training.a2c import cost_targets, losses
from training.deployment import DLL, peak_memory_mib, verify_area
from training.environment import Environment, Report, load_library, read_catalog


class DeploymentTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        cls.dll = load_library(DLL)
        cls.catalog = read_catalog(cls.dll)
        cls.check = Feasibility(cls.catalog.nodes[:, 1:], cls.catalog.stages[:, 6:])

    def test_brute_force(self):
        # Check both possible bit values against independent exhaustive completions.
        capacities = np.array([[2, 2], [2, 3], [1, 3]])
        needs = np.array([[1, 2], [1, 2], [2, 1]])
        check = Feasibility(capacities, needs)
        layouts = np.array(list(itertools.product((0, 1), repeat=9))).reshape(-1, 3, 3)
        valid = layouts[(layouts.any(axis=2).all(axis=1)) &
                        (layouts.transpose(0, 2, 1) @ needs <= capacities).all(axis=(1, 2))]
        for nodes in itertools.permutations(range(3)):
            order = [(k, v) for v in nodes for k in (2, 0, 1)]
            for target in valid:
                scores = np.where(target, 1., -1.)
                # Exact signs can realize any target. Equal magnitudes use stable ties.
                self.assertTrue(np.array_equal(decode(scores, check).layout, target))
                prefix = np.zeros_like(target)
                remaining = valid
                for i, (k, v) in enumerate(order):
                    later = tuple(sorted(check.capacities[w] for w in nodes[i//3+1:]))
                    for bit in (0, 1):
                        prefix[k, v] = bit
                        cap = tuple(2 * (capacities[v] - prefix[:, v] @ needs))
                        uncovered = set(np.flatnonzero(~prefix.any(axis=1)))
                        eligible = uncovered & {j for j, w in order[i+1:] if w == v}

                        def counts(ids):
                            return tuple(sum(check.kind[x] == g for x in ids)
                                         for g in range(len(check.total)))
                        self.assertEqual(check.possible(cap, later, counts(uncovered), counts(eligible)),
                                         bool((remaining[:, k, v] == bit).any()))
                    prefix[k, v] = target[k, v]
                    remaining = remaining[remaining[:, k, v] == target[k, v]]

    def test_history(self):
        raw = np.zeros(7016)
        raw[:6144] = np.nan
        for n in (8, 16, 24):
            raw[:n*256] = np.repeat(np.arange(n), 256)
            x = encode(raw, n)
            np.testing.assert_allclose(x.history[0, 0, 24-n:24], np.log1p(np.arange(n)[::-1]), rtol=1e-6)
            self.assertEqual(x.history[0, 0, 24:].sum(), n)
            self.assertEqual(x.history[0, 0, 23], 0)

    def test_real_catalog(self):
        self.assertTrue(self.check.four_suffice)
        self.assertEqual(len(set(map(tuple, self.catalog.links[:, :2]))), 104)
        self.assertEqual(self.catalog.stages[15, 0], 5)
        self.assertGreater(peak_memory_mib(), 0)
        for sign in (-1., 0., 1.):
            decision = decode(np.full((22, 32), sign), self.check)
            self.check.validate(decision.layout)
            if sign <= 0:
                self.assertEqual(decision.layout.sum(), 22)

    def test_network_and_probability(self):
        with Environment(self.dll, 111, 84) as env:
            x = encode(*env.observe())
        self.assertFalse(x.old.any() or x.history.any())
        torch.manual_seed(7)
        model = AgentD(self.catalog)
        self.assertEqual(sum(p.numel() for p in model.parameters()), 46546)
        logits, value = model(x)
        scores = logits.detach().numpy()
        self.assertEqual(scores.shape, (22, 32))
        self.assertTrue(torch.isfinite(value))
        a, b = [decode(scores, self.check) for _ in range(2)]
        np.testing.assert_array_equal(a.layout, b.layout)
        decision = decode(scores, self.check, np.random.default_rng(2))
        logits.retain_grad()
        path_log_prob(logits, decision).backward()
        expected = ((torch.tensor(decision.layout).float() - logits.detach().sigmoid())
                    * torch.from_numpy(decision.free))
        torch.testing.assert_close(logits.grad, expected)
        for param in model.parameters():
            if param.grad is not None:
                self.assertTrue(torch.isfinite(param.grad).all())

    def test_end_of_segment(self):
        report = Report(14400., 3, 2, 1, 7., 3., False)
        steps = [{"cost": .3}, {"cost": .7}]
        verify_area(steps, report, 10.)
        with self.assertRaises(AssertionError):
            verify_area(steps, report, 9.)

    def test_returns(self):
        self.assertEqual(cost_targets([2., 3.], 4.), [9., 7.])
        self.assertEqual(cost_targets([2., 3.], 0.), [5., 3.])
        value, logp = torch.tensor([5.], requires_grad=True), torch.tensor([-2.], requires_grad=True)
        actor, critic = losses(value, torch.tensor([4.]), logp)
        actor.backward()
        self.assertIsNone(value.grad)
        self.assertEqual(logp.grad.item(), -1.)
        self.assertEqual(critic.item(), .5)


if __name__ == "__main__":
    unittest.main()
