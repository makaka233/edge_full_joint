"""No simulator steps. Check the approved short-segment policy and return equations."""
from copy import deepcopy
import io
import json
from pathlib import Path
import unittest

import numpy as np
import torch

from agents.deployment.inference import Deployer, live_check, sample
from agents.deployment.prefix import PrefixAgentD, StageRows
from training.environment import Report, load_library, read_catalog, read_routes
from training.path_update import optimizers
from training.prefix_a2c import cost_gae, references, targets, update_segment
from training.prefix_run import validate_seeds
from training.rollout import SYNC_ROOT
from training.trajectory import Lane


class SyncTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        cls.cfg = json.loads(Path("configs/rebuild39.json").read_text())
        dll = load_library(SYNC_ROOT/"engine.dll")
        cls.cat, cls.routes = read_catalog(dll), read_routes(dll)
        raw = np.zeros(13160)
        raw[:6848] = np.nan
        raw[7016:] = np.nan
        cls.obs = raw, 0
        frame = np.ones(157)
        frame[:96] = cls.cat.nodes.T.flatten()
        frame[112:134], frame[134:156] = cls.cat.stages[:, 3], cls.cat.stages[:, 4]
        frame[-1] = frame[112:134].min()
        cls.frame = frame

    def setUp(self):
        torch.manual_seed(self.cfg["model_seed"])
        self.model = PrefixAgentD(self.cat, self.routes, stage_rows=True)

    def test_rows(self):
        head = StageRows()
        z = torch.ones(2, 22, 64)
        self.assertEqual(sum(p.numel() for p in head.parameters()), 1408)
        self.assertFalse(head(z).any())
        head(z)[:, 3].sum().backward()
        self.assertEqual(head.weight.grad.count_nonzero(), 64)
        self.assertTrue((head.weight.grad[3] == 2).all())

    def test_gae(self):
        cost = torch.tensor([[1., -1., 1., -1.]])
        v = torch.zeros_like(cost)
        for b, expected in [(0., [.625, -.75, .5, -1.]), (2., [.875, -.25, 1.5, 1.])]:
            a, target = cost_gae(cost, v, torch.tensor([b]), .5)
            np.testing.assert_allclose(a[0], -np.array(expected))
            np.testing.assert_allclose(target[0], expected)
        a, target = cost_gae(cost, torch.ones_like(cost), torch.tensor([0.]), 1.)
        np.testing.assert_allclose(target[0], [0., -1., 0., -1.])

    def test_reference(self):
        values = [(5., 1), (4., 2), (3., 1)]
        np.testing.assert_allclose(references([], values), [7/3, 4, 3])
        np.testing.assert_allclose(references([(10., 2), (2., 1)], values), [4]*3)
        with self.assertRaises(ValueError):
            references([], [(1., 2), (0., 0)])
        self.assertEqual(validate_seeds(self.cfg, 4), 40*178)

    def action(self, seed, model=None):
        return sample(self.obs, model or self.model, np.random.default_rng(seed),
                      live_check(self.cat, self.frame), frame=self.frame)

    def test_old_new_inference(self):
        old = PrefixAgentD(self.cat, self.routes)
        a = self.action(1)
        b = self.action(1, old)
        np.testing.assert_array_equal(a["decision"]["actions"], b["decision"]["actions"])
        with self.assertRaises(RuntimeError):
            old.load_state_dict(self.model.state_dict())
        with torch.no_grad():
            self.model.stage_head[-1].weight.normal_(std=.1)
        for model in (self.model, old):
            buffer = io.BytesIO()
            torch.save(model.state_dict(), buffer)
            buffer.seek(0)
            deployed = Deployer(self.cat, buffer, 2, routes=self.routes)
            self.assertEqual(deployed.model.stage_rows, model.stage_rows)
            actual = deployed.act(self.obs, self.frame)
            np.testing.assert_array_equal(actual, self.action(2, model)["decision"]["layout"])

    def test_frozen_segment_and_boundary(self):
        cfg = dict(self.cfg, cost_scale=4)
        lanes = []
        for i in range(2):
            lane = Lane(i, 10+i, boundary=self.obs, frame=self.frame)
            lane.report = Report(7200*4, 4, 4, 0, 4*(1+i), 0, False)
            lane.steps = [dict(self.action(4*i+t), cost=(1+i)/4, arrivals=1, remaining=1-t/168,
                               policy_version=0, tail=False) for t in range(4)]
            lanes.append(lane)
        with torch.no_grad():
            self.model.critic[-1].bias.fill_(2.)
        sample_before = self.action(22)
        _, x, target, adv, stats = targets(self.model, lanes, cfg, [])
        self.assertFalse(x.requires_grad or target.requires_grad or adv.requires_grad)
        np.testing.assert_allclose(stats["boundary_values"], [2., 2.])
        self.assertGreater(adv[0].item(), 0)
        self.assertLess(adv[-1].item(), 0)
        for lane in lanes:
            lane.report = Report(168*7200, 4, 4, 0, 4., 0, True)
            lane.boundary = None
        terminal = targets(self.model, lanes, cfg, [])[-1]
        np.testing.assert_allclose(terminal["boundary_values"], [0., 0.])
        np.testing.assert_array_equal(sample_before["decision"]["actions"],
                                      self.action(22)["decision"]["actions"])
        h = [(i+1., 1) for i in range(42)]
        copy = deepcopy(self.model)
        stats = update_segment(self.model, optimizers(self.model, cfg), lanes, cfg, h, 1)
        self.assertEqual(len(h), 42)
        self.assertEqual(h[0], (2., 1))
        self.assertEqual(h[-1], (12., 8))
        self.assertEqual(stats["upstream_grad"], 0.)
        self.assertGreater(stats["stage_grad"], 0.)
        self.assertGreater(stats["critic_change"], 0.)
        torch.testing.assert_close(self.model.node[0].weight, copy.node[0].weight)
        with self.assertRaises(ValueError):
            update_segment(self.model, optimizers(self.model, cfg), lanes, cfg, h, 2)
