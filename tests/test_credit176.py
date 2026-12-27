"""Finite exact checks for REBUILD176 latent policy credit. No simulator."""
from itertools import product
import math
import unittest

import torch

from agents.rank176 import Select, surrogate


D = torch.float64


def law(theta, order):
    """Exact two-step feasible proposals. Stage subsets are two-bit masks.

    Site 0 holds at most one identity and site 1 holds at most two.
    The complete distribution is obtained by conditioning on all legal
    continuations at both positions. Prefixes within one draw are dependent.
    """
    feasible = [(a, b) for a in range(3) for b in range(4) if a | b == 3]
    out = {}
    def visit(prefix, options, logp):
        if len(prefix) == 2:
            assert len(options) == 1
            out[options[0]] = logp
            return
        node = order[len(prefix)]
        choices = sorted(set(x[node] for x in options))
        columns = []
        for mask in choices:
            columns.append([float(mask & 1), float(mask >> 1),
                            float((prefix[0] if prefix else 0) & mask), float(node * mask)])
        cond = torch.log_softmax(torch.tensor(columns, dtype=D) @ theta, 0)
        for m, p in zip(choices, cond):
            visit(prefix + [m], [x for x in options if x[node] == m], logp+p)
    visit([], feasible, theta.new_zeros(()))
    return out


class ExactCreditTests(unittest.TestCase):
    def setUp(self):
        self.addCleanup(torch.set_num_threads, torch.get_num_threads())
        self.addCleanup(torch.set_rng_state, torch.random.get_rng_state())
        torch.set_num_threads(1)
        torch.manual_seed(176)

    def test_entire_legal_law_joint_score_and_selection(self):
        # Compare to direct differentiation through the finite expectation,
        # including all ordered pools, duplicate draws and both node orders.
        for n in (2, 3):
            theta = torch.tensor([.21, -.6, .39, .05], dtype=D, requires_grad=True)
            phi = torch.tensor([.44, -.19], dtype=D, requires_grad=True)
            aux = torch.tensor([-9., 4., 3.4, 2., -1.3], dtype=D, requires_grad=True)
            expected = estimator = 0.
            for order in ((0, 1), (1, 0)):
                logp = law(theta, order)
                self.assertEqual(set(logp), {(0, 3), (1, 2), (1, 3), (2, 1), (2, 3)})
                self.assertAlmostEqual(float(torch.stack(list(logp.values())).exp().sum().detach()), 1., places=14)
                masks = torch.tensor(list(logp), dtype=D)
                u, v = masks.T
                # Selection and generation share one parameter. Other logits
                # depend on no information about their siblings.
                scores = phi[0]*u + phi[1]*v + theta[2]*(u*v).sin()
                costs = .2 + u + v + 3.*(u == 1)*(v == 3) - 2.*(u == 2)*(v == 1)
                probs = torch.zeros(len(masks), dtype=D)
                lp_all = torch.stack(list(logp.values()))
                for pool in product(range(5), repeat=n):
                    idx = torch.tensor(pool)
                    lp, logits = lp_all[idx], scores[idx]
                    qhat = aux[idx] + theta[3]  # deliberately wrong differentiable control
                    mass = lp.sum().exp()
                    p = logits.softmax(0)
                    expected = expected + .5 * mass * p.dot(costs[idx])
                    probs.index_add_(0, idx, (mass*p).detach())
                    for j in range(n):
                        # State/order-only baseline. Sampling masses must not
                        # themselves participate in the estimator's gradient.
                        y = float(costs[idx[j]]) - (3.7 if order[0] else -1.8)
                        estimator = estimator + .5 * (mass*p[j]).detach() * surrogate(
                            lp, logits, j, qhat, y)
                self.assertAlmostEqual(float(probs.sum()), 1., places=13)
                self.assertTrue((probs > 0).all())
            actual = torch.autograd.grad(estimator, (theta, phi, aux),
                                         allow_unused=True, retain_graph=True)
            exact = torch.autograd.grad(expected, (theta, phi))
            self.assertIsNone(actual[2])
            for got, want in zip(actual[:2], exact):
                self.assertGreater(float(want.norm()), 1.e-5)
                torch.testing.assert_close(got, want, rtol=2.e-12, atol=2.e-12)

    def test_categorical_probabilities_and_duplicate_proposals(self):
        logits = torch.tensor([1., -.4, -.4, 2.], dtype=D, requires_grad=True)
        proposal = torch.tensor([-2., -1., -1., -5.], dtype=D, requires_grad=True)
        p = logits.detach().exp()
        p = p / p.sum()
        for i in range(4):
            obj = surrogate(proposal, logits, i, torch.zeros(4, dtype=D), 1.)
            # With zero controls and unit cost dL/dlogit = e_i - p.
            grad, = torch.autograd.grad(obj, logits)
            reconstructed = torch.eye(4, dtype=D)[i] - grad
            torch.testing.assert_close(reconstructed, p, rtol=1.e-13, atol=1.e-13)
            self.assertAlmostEqual(float(reconstructed[1]+reconstructed[2]), 2*float(p[1]))
        with self.assertRaises(ValueError):
            surrogate(proposal[:1], logits[:1], 0, torch.zeros(1), 1.)
        for i in (-1, 4):
            with self.assertRaises(ValueError):
                surrogate(proposal, logits, i, torch.zeros(4), 1.)

    def test_saturated_probabilities_do_not_divide_by_rounded_zero(self):
        for dtype in (torch.float32, D):
            for z in ([25., -25.], [24., -24., -23.], [25., 25., 25.], [-25.]*6):
                s = torch.tensor(z, dtype=dtype, requires_grad=True)
                q = torch.arange(len(z), dtype=dtype) - 1.
                proposal = (-1. - torch.arange(len(z), dtype=dtype)).requires_grad_()
                # Compute the reference from unnormalized exponentials. Even
                # if p_i rounds to one the mass of the other actions is > 0.
                w = s.detach().double().exp()
                p = w / w.sum()
                for a in range(len(z)):
                    objective = surrogate(proposal, s, a, q, 4.)
                    grad, rank = torch.autograd.grad(objective, (proposal, s))
                    self.assertTrue(torch.isfinite(objective))
                    self.assertTrue(torch.isfinite(grad).all() and torch.isfinite(rank).all())
                    ref = []
                    for i in range(len(z)):
                        remaining = torch.arange(len(z)) != i
                        other = w[remaining]
                        b = other.dot(q[remaining].double()) / other.sum()
                        scale = 1. if i == a else -w[i] / other.sum()
                        ref.append(scale*(4.-float(q[a])) + p[i]*(float(q[i])-b))
                    torch.testing.assert_close(grad.double(), torch.stack(ref), rtol=2.e-6, atol=1.e-10)
                    prob = torch.eye(len(z), dtype=D)[a] - p
                    exact = prob * (4.-float(q[a])) + p * (q.double()-p.dot(q.double()))
                    torch.testing.assert_close(rank.double(), exact, rtol=2.e-6, atol=1.e-10)

    def test_dependent_second_draw_breaks_the_identity(self):
        # Counterexample. Draw X~Bernoulli(sigmoid(t)), then Y depends on X.
        # Uniform selection, cost equal to the selected bit. Subtracting the
        # other candidate's mean from the X score now removes real signal.
        t = torch.tensor(0., dtype=D, requires_grad=True)
        expected = estimator = 0.
        for x, y in product(range(2), repeat=2):
            first = torch.nn.functional.logsigmoid((2*x-1)*t)
            second = torch.nn.functional.logsigmoid(t.new_tensor((2*y-1)*(2*x-1)*3.))
            lp = torch.stack((first, second))
            mass = lp.sum().exp()
            expected = expected + mass * .5 * (x+y)
            for i, outcome in enumerate((x, y)):
                estimator = estimator + mass.detach() * .5 * surrogate(
                    lp, torch.zeros_like(lp), i, torch.zeros_like(lp), outcome)
        ref, = torch.autograd.grad(expected, t, retain_graph=True)
        got, = torch.autograd.grad(estimator, t)
        self.assertAlmostEqual(float(ref-got), .25*math.tanh(1.5), places=13)
        self.assertGreater(abs(float(ref-got)), .2)

    def test_unused_proposal_must_not_change_the_next_state(self):
        # Even independent draws are insufficient if the unused matrix
        # influences the second period after the selected action executes.
        for leak in (0., 1.):
            t = torch.tensor(0., dtype=D, requires_grad=True)
            expected = estimator = 0.
            for pair in product(range(2), repeat=2):
                lp = torch.nn.functional.logsigmoid(t.new_tensor(pair).mul(2).sub(1)*t)
                mass = lp.sum().exp()
                for a in range(2):
                    future = .3 + .2*pair[a] + leak*.4*pair[1-a]
                    for cost, p in ((0., 1.-future), (1., future)):
                        expected = expected + .5*mass*p*cost
                        estimator = estimator + .5*mass.detach()*p*surrogate(
                            lp, torch.zeros_like(lp), a, torch.zeros_like(lp), cost)
            ref, = torch.autograd.grad(expected, t, retain_graph=True)
            got, = torch.autograd.grad(estimator, t)
            self.assertAlmostEqual(float(ref), .25*(.2 + leak*.4), places=13)
            self.assertAlmostEqual(float(ref-got), .2*leak, places=13)

    def test_selection_logits_are_separable_before_softmax(self):
        model = Select().double()
        fields = [torch.randint(2, (4, 22, 32)).double(), torch.rand(4, 136, dtype=D)*1.e7,
                  torch.rand(4, 136, dtype=D), torch.rand(4, dtype=D), torch.full((4,), 7.)]
        ref = model(*fields)
        changed = [v.clone() for v in fields]
        for v in changed:
            v[1] *= 0.
        alt = model(*changed)
        idx = [0, 2, 3]
        torch.testing.assert_close(ref[idx], alt[idx], rtol=0, atol=0)
        self.assertNotEqual(float(ref[1].detach()), float(alt[1].detach()))
        self.assertTrue((ref.abs() <= 24.).all())


if __name__ == "__main__":
    unittest.main()
