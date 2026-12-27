"""Exact small-tree checks for REBUILD174's sampled actor cost gradient.

The reference differentiates the whole expected cost, without the score
estimator or the conditional model. Sampling masses in the estimator are
numbers fixed at the behavior policy. No claim about a learned bootstrap is
made here.
"""
from itertools import product
from types import SimpleNamespace
import unittest

import torch

from agents.actor174 import Choice, Readout, set_loss
from agents.physics174 import WIDTH


class ActorGradients(unittest.TestCase):
    def setUp(self):
        self.before = torch.get_num_threads()
        torch.set_num_threads(1)
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(174002)
            self.actor = Readout().double()
            self.model = Readout().double()
            self.rows = torch.tensor([[0., 0.], [1., 0.], [0., 1.], [1., 1.]],
                                     dtype=torch.float64)
            # Site zero cannot host both stages. Site one must cover all missing
            # stages. An empty first set therefore forces the second set to 3.
            self.features = torch.randn(4, 2, WIDTH, dtype=torch.float64)
            self.validity = torch.tensor([[True, True, True, False]] +
                                         [[(i | j) == 3 for j in range(4)]
                                          for i in range(3)])
        self.episodes = []
        p = [torch.softmax(self.actor(x, self.rows).masked_fill(~ok, -torch.inf), 0)
             for x, ok in zip(self.features, self.validity)]
        objective = 0.
        for a, b in product(range(3), range(4)):
            if not self.validity[a + 1, b]:
                continue
            # Non-additive arbitrary costs, including a large interaction.
            cost = .1 + 1.14 * a + 2.5 * b - 5.8 * (a == 2 and b == 3)
            mass = p[0][a] * p[a+1][b]
            objective = objective + mass * cost
            steps = []
            for i, j in ((0, a), (a + 1, b)):
                step = Choice(self.rows, self.validity[i], j, self.features[i],
                              p[i].detach().log(), .07 + .33 * i)
                self.assertEqual(float(step.lp.exp()[~step.valid].sum()), 0.)
                steps.append(step)
            path = SimpleNamespace(steps=steps, controls={0: -2., 1: .3 - .2 * a})
            self.episodes.append(((a, b), path, cost, float(mass.detach())))
        self.reference = torch.autograd.grad(objective, tuple(self.actor.parameters()))
        self.assertAlmostEqual(sum(t[-1] for t in self.episodes), 1., places=13)
        self.assertGreater(sum(float(v.square().sum()) for v in self.reference), 1e-6)

    def tearDown(self):
        torch.set_num_threads(self.before)

    def check_grad(self, objective):
        params = tuple(self.actor.parameters()) + tuple(self.model.parameters())
        grads = torch.autograd.grad(objective, params, allow_unused=True)
        for got, expected in zip(grads, self.reference):
            torch.testing.assert_close(got, expected, atol=3e-12, rtol=3e-12)
        self.assertTrue(all(g is None for g in grads[len(self.reference):]))

    def test_single_tree_and_frozen_conditional_model(self):
        for amplitude in (0., 7.):
            with self.subTest(model_amplitude=amplitude):
                with torch.no_grad():
                    for i, v in enumerate(self.model.parameters()):
                        v.fill_(amplitude * (.01 if i < 2 else .025))
                average = 0.
                for _, path, y, p in self.episodes:
                    loss, aux = set_loss(self.actor, self.model, path, y, 3.7)
                    self.assertTrue(torch.isfinite(aux))
                    average = average + p * loss
                self.check_grad(average)

    def test_shared_prefix_independent_suffix_and_half_weights(self):
        for cut in (0, 1, 2):
            with self.subTest(split=cut):
                total = 0.
                average = 0.
                for a, path_a, ya, pa in self.episodes:
                    same = [ep for ep in self.episodes if ep[0][:cut] == a[:cut]]
                    prefix_mass = sum(ep[-1] for ep in same)
                    # Independent conditional draws include the identical pair.
                    for _, path_b, yb, pb in same:
                        weight = pa * pb / prefix_mass
                        total += weight
                        x = set_loss(self.actor, self.model, path_a, ya, 3.7,
                                     difference=ya-yb, split=cut)[0]
                        y = set_loss(self.actor, self.model, path_b, yb, 3.7,
                                     difference=yb-ya, split=cut)[0]
                        average = average + .5 * weight * (x + y)
                self.assertAlmostEqual(total, 1., places=12)
                self.check_grad(average)


if __name__ == '__main__':
    unittest.main()
