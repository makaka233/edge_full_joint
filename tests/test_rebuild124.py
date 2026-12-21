"""Unit checks without physical steps or parameter updates."""
from contextlib import nullcontext
from itertools import product
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import torch

from agents.deployment.agent_d import advantages, combine, targets
from training.agent_d_run import compare, Simulation
from training.deployment_feedback import outcome, NOMINAL, Outcome


def arm(*values):
    return [dict(seed=i, area=x or 0, f=int(x is None), pending=0, n=10,
                 steps=[dict(report=dict(time=5, arrived=10), exogenous="fixed", fingerprint=i)])
            for i, x in enumerate(values)]


class Integrated(unittest.TestCase):
    def test_gate(self):
        ref = arm(12, 6, None)
        self.assertEqual(compare(ref, arm(None, 4, 5))["reason"], "new_failure")
        self.assertEqual(compare(ref, arm(20, 7, 6))["reason"], "risk_reduced")
        self.assertTrue(compare(ref, arm(11, 4, None))["accept"])
        self.assertFalse(compare(ref, arm(15, 6, None))["accept"])
        bad = arm(1, 2, None)
        bad[1]["pending"] = 73350
        self.assertEqual(compare(ref, bad)["reason"], "more_pending")
        bad[1]["steps"][0]["fingerprint"] = 6
        with self.assertRaises(ArithmeticError):
            compare(ref, bad)

    def test_gradient(self):
        r = torch.tensor([1., 0.], dtype=torch.double)
        for d in (r, -r, torch.zeros_like(r), torch.tensor([-2., 1.], dtype=torch.double)):
            g, info = combine(r, d)
            self.assertGreater(float(g @ r), 0)
            self.assertAlmostEqual(g.norm().item(), 1.)
            self.assertEqual(info["projected"], bool(d @ r < 0))
        g, _ = combine(r*0, r*0)
        self.assertFalse(g.any())
        with self.assertRaises(ArithmeticError):
            combine(r, r*float("nan"))

    def test_mixed(self):
        k = NOMINAL*2
        items = [Outcome("window", 0, k, 0, k, (), 2),
                 Outcome("window", 0, 2*k, 0, 6*k, (), 2),
                 Outcome("risk", 2, k, 80000, 7*k, (), 2)]
        y = targets(items)
        w = advantages(y, torch.zeros_like(y), torch.arange(3))
        self.assertLess(w[0, 1], 0)
        self.assertGreater(w[1, 1], 0)
        self.assertEqual(w[2, 1], 0)
        self.assertGreater(w[2, 0], 0)
        z = targets([items[2]]*3)
        self.assertFalse(advantages(z, y, torch.arange(3)).any())
        with self.assertRaises(ValueError):
            targets([items[1], Outcome("interrupted", 0, 1, 1, 0, (), 2)])

    def test_cross_products_without_baseline(self):
        # Derivative of the success-weighted ratio, including mixed batches.
        p = torch.tensor([.2, .5, .3], dtype=torch.double)
        all_y = torch.tensor([[0, .01, 1], [0, .06, 2], [1, 0, 0]], dtype=torch.double)
        result = torch.zeros_like(p)
        for batch in product(range(3), repeat=3):
            ids = list(batch)
            y = all_y[ids]
            a = advantages(y, torch.zeros_like(y), torch.arange(3))[:, 1]
            score = torch.eye(3, dtype=torch.double)[ids]-p
            result += p[ids].prod()*(a @ score)
        jac = torch.diag(p)-torch.outer(p, p)
        a, m = all_y[:, 1], all_y[:, 2]
        expected = (m @ p)*(a @ jac)-(a @ p)*(m @ jac)
        torch.testing.assert_close(result, expected, atol=1e-14, rtol=0)

    def test_terminal_tail(self):
        # Drive the actual loop through 168 actions and one settlement step.
        actions, calls = [], []
        def act(*args):
            actions.append(len(actions)+1)
            return actions[-1]
        agent = SimpleNamespace(cfg=dict(horizon=168, seed=1, workers=1), act=act)
        env = SimpleNamespace(observe=lambda: (np.zeros(13160), 0), resources=lambda: np.zeros(157))
        def fake(env, action, j, prev):
            calls.append(action)
            final = j == 168
            t = min(j+1, 168)*7200+3*final
            area = max(t-168*7200+2, 0)
            report = dict(time=t, pending=int(j == 167), done=final, delay=area if final else 0,
                          age=0 if final else area, arrived=int(j >= 167), completed=int(final))
            return dict(report=report, risk=dict(reason=0, time=t, pending=report["pending"], area=area))
        with patch("training.agent_d_run.Environment", return_value=nullcontext(env)), \
             patch("training.agent_d_run.advance", side_effect=fake):
            rows, paths, z = Simulation(None).draw(agent, [1])
        self.assertEqual(calls[-2:], [168, 168])
        self.assertEqual(len(paths[0]), 168)
        self.assertEqual(z[0].increments[-1], 5)
        self.assertEqual(outcome(rows[0]["steps"], 168).delay, 5)
