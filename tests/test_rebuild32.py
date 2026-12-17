"""REBUILD32 checks without advancing the simulation clock."""
from copy import deepcopy
from types import SimpleNamespace
import unittest

import numpy as np
import torch

from agents.deployment.inference import live_check, sample
from agents.deployment.joint import JointAgentD
from agents.deployment.observation import encode, resources
from training.environment import Environment, load_library, read_catalog, read_routes
from training.joint_update import accumulate, coefficients, make_batch
from training.rollout import JOINT_ROOT


class JointTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        torch.manual_seed(20261216)
        cls.dll = load_library(JOINT_ROOT / "engine.dll")
        cls.catalog = read_catalog(cls.dll)
        cls.routes = read_routes(cls.dll)
        cls.model = JointAgentD(cls.catalog, cls.routes)

    def test_routing(self):
        src, dst = self.catalog.links[:, :2].astype(int).T
        eye = np.eye(32)
        incidence = eye[src] - eye[dst]
        np.testing.assert_array_equal(self.routes @ incidence, eye[:, None] - eye[None, :])
        np.testing.assert_array_equal(self.routes[src, dst], np.eye(104))

    def test_frames_and_isolation(self):
        outputs = []
        for seed in (32090000, 32090001):
            with Environment(self.dll, seed, 4, occupancy=True) as env:
                obs, frame = env.observe(), env.resources()
            r = resources(frame)
            self.assertEqual(tuple(r.nodes[:, 1:].sum(0)), (672, 9216))
            z, a = self.model(encode(*obs), r, 1., 2.)
            alt, b = self.model(encode(*obs), r, .25, .7)
            torch.testing.assert_close(z, alt, atol=0, rtol=0)
            self.assertNotEqual(a.item(), b.item())
            self.assertEqual(z.shape, (22, 32))
            outputs.append(z)
            check = live_check(self.catalog, frame)
            s = sample(obs, self.model, np.random.default_rng(seed), check, frame=frame)
            check.validate(s["decision"]["layout"])
            self.assertIsNone(s["value"])
        self.assertFalse(torch.equal(*outputs))

    def test_coefficients_and_cross_product(self):
        def lane(n, d):
            report = SimpleNamespace(done=True, pending=0, arrived=n, delay=d)
            steps = [dict(cost=d/100, arrivals=n, tail=False, reference=None)]
            return SimpleNamespace(report=report, steps=steps)
        lanes = [lane(23, 31), lane(40, 28), lane(55, 106)]
        items, boot, _ = make_batch(self.model, lanes, None, 100, 1)
        self.assertEqual(boot, [0.]*3)
        for i, (s, ref, weight, target) in enumerate(items):
            n, d = s["arrivals"], s["cost"]*100
            self.assertAlmostEqual(ref, (165-d)/(118-n))
            self.assertAlmostEqual(weight*target, ((118-n)*d-(165-d)*n)/20000)
        with self.assertRaises(ValueError):
            coefficients([lane(0, 0), lane(7, 8)], None, 100)

    def test_boundary_and_block_gradient(self):
        with Environment(self.dll, 32090002, 4, occupancy=True) as env:
            obs, frame = env.observe(), env.resources()
        check = live_check(self.catalog, frame)
        rng = np.random.default_rng(1)
        actions = [dict(sample(obs, self.model, rng, check, .75, frame=frame, reference=1.),
                        tail=False, cost=.3, arrivals=15, remaining=.75) for _ in range(4)]
        lane = SimpleNamespace(report=SimpleNamespace(done=False, time=4*7200), boundary=obs,
                               steps=actions, frame=frame)
        batch, boot, _ = make_batch(self.model, [lane], 1., 100, 8)
        _, v = self.model(encode(*obs), resources(frame), .5, 1.)
        self.assertEqual(boot, [v.item()])
        self.assertAlmostEqual(batch[0][-1], v.item()+.6)
        split = deepcopy(self.model)
        self.model.zero_grad(set_to_none=True)
        accumulate(self.model, batch, .5, 4)
        accumulate(split, batch, .5, 1)
        for param, other in zip(self.model.parameters(), split.parameters()):
            self.assertIsNotNone(param.grad)
            torch.testing.assert_close(param.grad, other.grad, atol=2e-5, rtol=1e-5)
        for net in (split, self.model):
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1., error_if_nonfinite=True)
            torch.optim.Adam(net.parameters(), lr=.003).step()
        for param, other in zip(self.model.parameters(), split.parameters()):
            torch.testing.assert_close(param, other, atol=2e-5, rtol=1e-5)


if __name__ == "__main__":
    unittest.main()
