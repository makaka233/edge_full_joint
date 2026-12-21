"""Pure accounting and finite probability-space tests, no policy or simulator calls."""
from itertools import product
import unittest
import numpy as np
from training.deployment_feedback import feedback, outcome, Outcome, NOMINAL, PERIODS


def row(t, area, n=1, left=1, f=0, done=False):
    return dict(report=dict(time=t, arrived=n, completed=n-left, pending=left,
                            age=area if left else 0., delay=0. if left else area, done=done),
                risk=dict(area=area, time=t, pending=left, reason=f))


class Accounting(unittest.TestCase):
    def test_crossing(self):
        first = row(7200, 2)
        second = row(14400, 5, left=0)
        partial = outcome([first], 2)
        self.assertIsNone(partial.failure)
        with self.assertRaises(ValueError):
            feedback([partial, partial])
        y = outcome([first, second], 2)
        self.assertEqual(y.status, "window")
        self.assertIsNone(y.delay)
        self.assertEqual(y.increments, (2, 3))
        self.assertAlmostEqual(sum(y.rewards), -5/NOMINAL)

    def test_tail(self):
        rows = [row(7200*i, 0, 0, 0) for i in range(1, PERIODS)]
        rows.append(row(7200*PERIODS, 2))
        self.assertIsNone(outcome(rows, PERIODS).failure)
        end = row(7200*PERIODS+3, 5, left=0, done=True)
        y = outcome(rows+[end], PERIODS)
        self.assertEqual(len(y.rewards), PERIODS)
        self.assertEqual(y.delay, 5.)
        self.assertEqual(y.increments[-1], 5.)
        with self.assertRaises(ValueError):
            outcome(rows+[end, end], PERIODS)
        with self.assertRaises(ValueError):
            outcome(rows+[row(7200*PERIODS+3, 5, n=2, left=0, done=True)], PERIODS)

    def test_failure(self):
        s = outcome([row(7200, 3)], 1)
        f = outcome([row(6000, 1000000000, 80000, 80000, f=2)], 1)
        self.assertIsNone(f.delay)
        self.assertEqual(f.failure, 1)
        np.testing.assert_allclose(feedback([f, s])[1], [.5, -.5])
        self.assertEqual(feedback([f, f])[0], "stop")
        with self.assertRaises(ValueError):
            outcome([row(6000, 1, f=1), row(14400, 3)], 2)
        with self.assertRaises(ValueError):
            outcome([row(7200, 5), row(14400, 2)], 2)

    def test_all_pass_expectation(self):
        # Enumerate every iid three-trajectory batch. First two outcomes
        # finish with different arrival counts. Third has no known delay.
        k = PERIODS*NOMINAL
        options = [Outcome("settled", 0, k, 0, k, (), PERIODS),
                   Outcome("settled", 0, 2*k, 0, 6*k, (), PERIODS),
                   Outcome("risk", 2, k, 80000, 7*k, (), PERIODS)]
        p = np.array([.2, .5, .3])
        expected = np.zeros((2, 3))
        for combo in product(range(3), repeat=3):
            mode, w = feedback([options[i] for i in combo])
            scores = np.eye(3)[list(combo)]-p
            expected[int(mode == "settled")] += np.prod(p[list(combo)])*(w @ scores)
        jac = np.diag(p)-np.outer(p, p)
        b = p[0]+2*p[1]
        a = p[0]+6*p[1]
        target = (p[0]+p[1])*((jac[0]+6*jac[1])*b-a*(jac[0]+2*jac[1]))
        np.testing.assert_allclose(expected[0], jac[2], atol=1e-14)
        np.testing.assert_allclose(expected[1], target, atol=1e-14)

    def test_weights(self):
        a = outcome([row(7200, 10, 10)], 1)
        b = outcome([row(7200, 20, 20)], 1)
        c = outcome([row(7200, 20, 10)], 1)
        np.testing.assert_allclose(feedback([a, b])[1], [0, 0], atol=1e-20)
        self.assertGreater(feedback([a, c])[1][1], 0)
        self.assertEqual(feedback([outcome([row(7200, 0, 0, 0)], 1)]*2)[0], "empty")
