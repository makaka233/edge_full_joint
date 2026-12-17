"""Synthetic checks with the frozen catalog, no simulation steps."""
import itertools
import json
from pathlib import Path
import unittest

import numpy as np
import torch

from agents.deployment.feasibility import Feasibility
from agents.deployment.inference import Deployer, live_check, sample
from agents.deployment.observation import encode, resources
from agents.deployment.prefix import PrefixAgentD, branches, log_distribution
from training.environment import Report, load_library, read_catalog, read_routes
from training.path_update import batches, surrogate, targets, optimizers, update_group
from training.prefix_run import validate_seeds
from training.rollout import PREFIX_ROOT as ROOT, cohort
from training.trajectory import Lane


class PrefixTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        dll = load_library(ROOT/"engine.dll")
        cls.cat, cls.routes = read_catalog(dll), read_routes(dll)
        cls.cfg = json.loads(Path("configs/rebuild35.json").read_text())
        raw = np.zeros(13160)
        raw[:6848] = np.nan
        raw[7016:] = np.nan
        cls.obs = raw, 0
        f = np.ones(157)
        f[:96] = cls.cat.nodes.T.flatten()
        f[112:134], f[134:156] = cls.cat.stages[:, 3], cls.cat.stages[:, 4]
        f[-1] = f[112:134].min()
        cls.frame = f

    def setUp(self):
        torch.manual_seed(350000)
        self.model = PrefixAgentD(self.cat, self.routes)

    def action(self, seed, **kwargs):
        return sample(self.obs, self.model, np.random.default_rng(seed),
                      live_check(self.cat, self.frame), frame=self.frame, **kwargs)

    def test_exact_support(self):
        check = Feasibility([(3, 3), (2, 2), (2, 3)], [(2, 1), (1, 2), (1, 2)])
        valid = []
        for bits in itertools.product([0, 1], repeat=9):
            x = np.array(bits).reshape(3, 3)
            if x.any(1).all() and (x.T @ check.needs <= check.capacities).all():
                valid.append(x)
        for order in itertools.permutations(range(3)):
            for x in valid:
                y = np.zeros_like(x)
                for k, j in enumerate(order):
                    for a in [*np.flatnonzero(x[:, j]), 3]:
                        compatible = [z for z in valid if np.array_equal(z[:, order[:k]], y[:, order[:k]])
                                      and (z[:, j] >= y[:, j]).all()]
                        legal = [not y[i, j] and any(z[i, j] for z in compatible) for i in range(3)]
                        legal.append(any(np.array_equal(z[:, j], y[:, j]) for z in compatible))
                        room = check.capacities[j] - y[:, j] @ check.needs
                        future = tuple(sorted(check.capacities[u] for u in order[k+1:]))
                        covered = y.any(1)
                        missing = np.bincount(np.array(check.kind)[~covered], minlength=len(check.types))
                        got = branches(check, room, future, missing.tolist(), covered, y[:, j])
                        np.testing.assert_array_equal(got, legal)
                        if a < 3:
                            y[a, j] = 1

    def test_forced_and_free(self):
        mask = torch.zeros(4, 23, dtype=torch.bool)
        mask[0, -1] = mask[1, 0] = True
        mask[2:, :2] = True
        mask[3, -1] = True
        add = torch.zeros(4, requires_grad=True)
        lp = log_distribution(add, torch.zeros(4, 22), mask)
        np.testing.assert_allclose(lp.exp().detach().sum(1), 1.)
        self.assertEqual(lp[0, -1], 0.)
        self.assertEqual(lp[1, 0], 0.)
        self.assertAlmostEqual(lp[2, 0].exp().item(), .5)
        self.assertAlmostEqual(lp[3, 0].exp().item(), .25)
        lp[range(4), [-1, 0, 0, 0]].sum().backward()
        np.testing.assert_allclose(add.grad, [0, 0, 0, .5])

    def test_sampling_replay_and_isolation(self):
        a = self.action(101)
        d = a["decision"]
        active = d["mask"][:, -1] & d["mask"][:, :-1].any(1)
        np.testing.assert_allclose(1-np.exp(d["log_probs"][active, -1]), .7767109663)
        for row in np.exp(d["log_probs"][:, :-1]):
            np.testing.assert_allclose(row[row > 0], row.max())
        self.assertTrue(54 <= len(d["actions"]) <= 228)
        torch.nn.init.normal_(self.model.stage_head[-1].weight, std=.05)
        torch.nn.init.normal_(self.model.continue_head[-1].weight, std=.05)
        a = self.action(11, remaining=.2, reference=.55)
        d = a["decision"]
        b = self.action(11, remaining=1, reference=8.)
        np.testing.assert_array_equal(b["decision"]["actions"], d["actions"])
        ctx = self.model.prepare(encode(*self.obs), resources(self.frame), d["order"])
        lp = self.model.replay(ctx, d).sum()
        self.assertAlmostEqual(lp.item(), a["log_prob"], delta=2e-5)
        lp.backward()
        self.assertGreater(self.model.stage_head[-1].weight.grad.norm(), 0)
        self.assertIsNone(self.model.critic[-1].weight.grad)
        torch.save(self.model.state_dict(), ROOT/"synthetic.pt")
        policy = Deployer(self.cat, ROOT/"synthetic.pt", 11, routes=self.routes)
        np.testing.assert_array_equal(policy.act(self.obs, self.frame), d["layout"])

    def test_sign_clip_and_batches(self):
        r = torch.tensor([1., 1., .7, 1.3, 1.3, .7], requires_grad=True)
        surrogate(r, torch.tensor([1, -1, -1, 1, -1, 1]), .2).sum().backward()
        np.testing.assert_array_equal(r.grad, [-1, 1, 0, 0, 1, -1])
        chunks = batches(8, 168, np.random.default_rng(360000))
        np.testing.assert_array_equal(np.sort(np.concatenate(chunks)), np.arange(1344))
        for chunk in chunks:
            np.testing.assert_array_equal(np.bincount(chunk//168), np.full(8, 42))
        self.assertEqual(validate_seeds(self.cfg, 8), 72*178)
        self.assertEqual(cohort(self.cfg, "train", 2)[3].seed, 35000000+16*19)

    def test_frozen_targets_and_updates(self):
        lanes = []
        for i in range(2):
            l = Lane(i, i+1)
            l.report = Report(100., 4, 4, 0, 4.*(1+i), 0., True)
            l.steps = [dict(self.action(i*4+t), cost=(1+i)/4, arrivals=1, remaining=1-t/4)
                       for t in range(4)]
            lanes.append(l)
        x, g, a, stats = targets(self.model, lanes, 4, 4)
        self.assertEqual(stats["factors"], [(2., 1.), (1., 1.)])
        np.testing.assert_allclose(g, [-1, -.75, -.5, -.25, 1, .75, .5, .25])
        self.assertFalse(x.requires_grad or a.requires_grad)
        torch.testing.assert_close(a, -g)
        stats = update_group(self.model, optimizers(self.model, self.cfg), lanes,
                             dict(self.cfg, window_periods=4, cost_scale=4),
                             np.random.default_rng(777))
        self.assertEqual(stats["updates"][0]["upstream_grad"], 0.)
        self.assertGreater(stats["updates"][-1]["upstream_grad"], 0.)
        self.assertGreater(stats["updates"][-1]["critic_change"], 0.)
