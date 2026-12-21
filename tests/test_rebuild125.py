"""Adaptive policy sanity checks. No physical steps, no training."""
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch
from torch import nn

from agents.deployment.adaptive import mixed_logp, Coverage, quality_weights, choose
from agents.deployment.hierarchy import CAP, NEED, decision
from training.adaptive_run import selection, quality
from training.adaptive_cli import transfer
from training.agent_d_cli import disjoint


class Tiny(nn.Module):
    """Use all legal splits of the full hierarchy with a constant scorer."""
    def encode(self, ctx):
        return ctx

    def forward(self, encoded, active, width):
        return torch.zeros(2, 22, 32, dtype=torch.double), torch.zeros(2, dtype=torch.double)


def row(seed, values, failure=0):
    steps = []
    n, a = 0, 0.
    for j, v in enumerate(values):
        n += 100
        a += v*100
        steps.append(dict(report=dict(time=7200*(j+1), arrived=n), fingerprint=n,
                          risk=dict(reason=failure if j == len(values)-1 else 0, area=a), exogenous=seed))
    return dict(seed=seed, f=failure, pending=0, n=n, area=a, steps=steps)


class Adaptive(unittest.TestCase):
    def test_transfer_uses_retained_model_and_tracks_all_scenes(self):
        current = SimpleNamespace(cfg=dict(horizon=6), dev=[99], agent=SimpleNamespace(actor=nn.Linear(1,1)))
        previous = SimpleNamespace(cfg=dict(horizon=2))
        kept = SimpleNamespace(step=4, agent=SimpleNamespace(actor=nn.Linear(1,1)))
        with patch("training.adaptive_cli.restore", side_effect=[(previous,None),(kept,None)]), \
                patch("training.adaptive_cli.used", return_value=[[1,16],[90,8]]), \
                patch("training.adaptive_cli.sha", return_value="hash"):
            info = transfer(None, current, "short")
        self.assertEqual(info["batch"], 4)
        torch.testing.assert_close(current.agent.actor.weight, kept.agent.actor.weight)
        with self.assertRaises(ValueError):
            disjoint(16, 2, info["ranges"])
        with self.assertRaises(ValueError):
            disjoint(97, 2, info["ranges"])
        disjoint(17, 73, info["ranges"])

    def test_settlement_uses_last_action(self):
        a = row(1, [.5]*168+[.6])
        b = row(2, [.5]*168)
        a["steps"][-1]["report"]["arrived"] = a["steps"][-2]["report"]["arrived"]
        self.assertEqual(quality([a,b])["continuous"], 1)
        w = quality_weights([a,b])
        self.assertEqual(len(w),336)
        self.assertAlmostEqual(w[167].item(), .5)
        self.assertAlmostEqual(w[335].item(), -.5)

    def test_mixture(self):
        p = torch.tensor([.05, .45, .50], dtype=torch.double)
        z = torch.tensor(.7, dtype=torch.double, requires_grad=True)
        probs = torch.stack([mixed_logp(z, lp, j == 1).exp() for j, lp in enumerate(p.log())])
        expected = (1-z.sigmoid())*p
        expected[1] += z.sigmoid()
        torch.testing.assert_close(probs, expected)
        probs.sum().backward()
        self.assertAlmostEqual(z.grad.item(), 0)

    def test_full_action(self):
        net = Coverage(Tiny())
        caps = tuple(cap for cap, n in CAP.items() for _ in range(n))
        empty = torch.zeros(22, 32, dtype=torch.double)
        rng = np.random.default_rng(125)
        init = (torch.empty(0), empty)
        x, p, _ = choose(net, init, caps, rng)
        self.assertIsNone(net.keep_logit(init, caps))
        self.assertTrue((x.T @ NEED <= caps).all())
        torch.testing.assert_close(p, choose(net, init, caps, action=x)[1])
        history = torch.zeros((8, 32, 8, 2), dtype=torch.double)
        history[..., 0] = np.log1p(1.)
        history[..., 1] = np.log1p(.4)/10
        ctx = (history, torch.tensor(x))
        self.assertGreater(net.keep_logit(ctx, caps).item(), 0.)
        y, logp, _ = choose(net, ctx, caps, np.random.default_rng(3))
        np.testing.assert_array_equal(y, x)
        torch.testing.assert_close(logp, choose(net, ctx, caps, action=y)[1])
        logp.backward()
        self.assertGreater(net.retain.grad[0], 0)
        history[..., 1] = np.log1p(100.)/10
        self.assertLess(net.keep_logit(ctx, caps).item(), 0.)
        y, logp, _ = choose(net, ctx, caps, np.random.default_rng(3))
        self.assertFalse(np.array_equal(y, x))
        torch.testing.assert_close(logp, choose(net, ctx, caps, action=y)[1])
        self.assertIsNone(net.keep_logit((history, torch.ones_like(empty)), caps))

    def test_root_concentration(self):
        net = Coverage(Tiny())
        u, g = net(None, None, 32)
        self.assertGreater(u[1].mean().item(), 2)
        self.assertEqual(g.softmax(0)[1].item(), .5)
        self.assertEqual(net(None, None, 16)[0].max().item(), 0)

    def test_credit(self):
        a = row(1, [.5, 20])
        b = row(2, [12, .3])
        c = row(3, [2], 1)
        d = quality_weights([a, b, c])
        self.assertEqual(len(d), 5)
        self.assertAlmostEqual(d[0].item(), d[2].item())
        self.assertGreater(d[1].item(), d[3].item())
        self.assertGreater(d[4].item(), 0)
        self.assertEqual(quality([a, b, c])["severe"], 3)

    def test_promotion(self):
        a = [row(1, [.4, 1.1]), row(2, [.4, .6])]
        b = [row(1, [.8, .9]), row(2, [.7, .8])]
        self.assertTrue(selection(a, b)["accept"])
        b[0] = row(1, [.4, .4], 1)
        self.assertFalse(selection(a, b)["accept"])
        self.assertFalse(selection(a, a)["accept"])
