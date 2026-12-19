"""Offline REBUILD58 contracts. Zero physical periods."""
from itertools import product
import unittest

import numpy as np
import torch

from agents.deployment.global_graph import GlobalActor, PrefixCost, draw, replay, distribution
from agents.deployment.global_mask import END, GlobalMask
from agents.deployment.feasibility import Feasibility
from training.environment import Environment, load_library, read_catalog, read_routes
from training.global_update import feedback, robust, targets
from training.rebuild58 import ROOT, assess


class TestPolicy(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        torch.manual_seed(5)
        dll = load_library(ROOT/"engine.dll")
        cls.catalog = read_catalog(dll)
        cls.routes = read_routes(dll)
        with Environment(dll, 58000000, 168, occupancy=True) as env:
            cls.obs, cls.frame = env.observe(), env.resources()
        cls.check = GlobalMask(cls.catalog, cls.frame)

    def test_mask(self):
        # Exhaust every feasible prefix in a constrained small example.
        test = GlobalMask.__new__(GlobalMask)
        test.check = Feasibility([(3, 4), (4, 2)], [(1, 1), (2, 3), (3, 1)])
        test.capacity = np.array(test.check.capacities)
        test.needs = np.array(test.check.needs)
        test.kind = np.array(test.check.kind)
        matrices = np.array(list(product((0, 1), repeat=6))).reshape(-1, 3, 2)
        valid = [m for m in matrices if m.any(1).all() and (m.T @ test.needs <= test.capacity).all()]
        self.assertTrue(valid)
        for x in matrices:
            supersets = [m for m in valid if (m >= x).all()]
            if supersets:
                mask, stop = test(x)
                np.testing.assert_array_equal(mask, np.max(supersets, axis=0) > x)
                self.assertEqual(stop, bool(x.any(1).all()))

    def test_global(self):
        mask, stop = self.check(np.zeros((22, 32), np.uint8))
        self.assertEqual(mask.sum(), 584)
        self.assertFalse(stop)
        masks = torch.from_numpy(np.stack([mask, mask, mask & False]))
        lp = distribution(torch.zeros(3,22,32), torch.zeros(3), masks,
                          torch.tensor([False, True, True]))
        self.assertEqual(lp.shape, (3, 705))
        np.testing.assert_allclose(lp[0,:END].exp().reshape(22,32).sum(1), 1/22)
        np.testing.assert_allclose(lp[:,END].exp(), [0,1/23,1])
        actor = GlobalActor(self.catalog, self.routes)
        critic = PrefixCost(self.catalog, self.routes)
        path = draw(actor, self.catalog, self.obs, self.frame, np.random.default_rng(7))
        x, m, logs, err = replay(actor, self.catalog, self.obs, self.frame, path)
        self.assertLess(err, 2e-6)
        self.assertLessEqual(len(x), 223)
        values = critic(critic.prepare(self.obs, self.frame), x, m, 1.)
        self.assertEqual(values.shape, (len(x), 2))
        self.assertTrue(torch.isfinite(values).all())
        (-logs.sum()).backward()
        self.assertTrue(all(p.grad.isfinite().all() for p in actor.parameters()))
        with torch.no_grad():
            actor.score.weight.fill_(.1)
            actor.stop.weight.fill_(.1)
            second = draw(actor, self.catalog, self.obs, self.frame, np.random.default_rng(9))
            replay(actor, self.catalog, self.obs, self.frame, second)
        path["masks"][0,0] ^= 1
        with self.assertRaises(RuntimeError):
            replay(actor, self.catalog, self.obs, self.frame, path)

    def test_windows(self):
        for events in product(["normal","fail","end"], repeat=4):
            block = []
            seed, period = 0, 1
            for j, event in enumerate(events):
                if event == "end":
                    for r in reversed(block):
                        if r["seed"] != seed:
                            break
                        r["period"] += 168-period
                    period = 168
                block.append(dict(seed=seed, period=period, cost=2**j,
                                  failed=event=="fail", missing=event=="fail"))
                period += 1
                if event != "normal":
                    seed, period = seed+1, 1
            for j, r in enumerate(block):
                y = targets(block, j, 100)
                self.assertEqual(len(y), min(2,169-r["period"]))
                if events[j] == "normal":
                    self.assertEqual(y[-1], (r["cost"]+(2**(j+1) if j<3 else 100),
                                             j<3 and events[j+1]=="fail"))
                else:
                    self.assertEqual(y[-1], (r["cost"], r["failed"]))
        pred = torch.tensor([[3.],[300.]],requires_grad=True)
        adv, loss = feedback(pred, [(180,True)])
        self.assertEqual(adv.tolist(), [-177,0])
        loss.backward()
        self.assertEqual(pred.grad[1].item(), 0)
        self.assertFalse(adv.requires_grad)

    def test_robust(self):
        for v in [-8,-7,0,1000,-1000]:
            rows = torch.tensor([[1.]]*7+[[float(v)]])
            g, info = robust(rows)
            self.assertLessEqual(abs(g.item()), abs((7+v)/8)+1e-8)
            self.assertGreaterEqual(g.item()*(7+v),0)
        for n in range(9):
            rows = torch.randn(8,128)
            rows[n:] = 0
            rows[:min(2,n)] *= 1000
            out, info = robust(rows)
            projected = torch.tensor(info["weights"])*rows.norm(dim=1)
            if n>=4:
                self.assertLessEqual(float(projected.max()/projected.sum()),.250001)
            self.assertGreaterEqual(float(out @ rows.double().mean(0)),0)

    def test_incomplete(self):
        def frozen(d):
            return dict(history=[[] for _ in range(8)], results=[
                dict(seed=i,failed=False,report=dict(done=True,arrived=100,delay=d)) for i in range(8)])
        runs = {0:frozen(50),84:frozen(40),168:frozen(30)}
        self.assertTrue(assess(runs)["84-168"]["passed"])
        runs[0]["results"][0].update(failed=True,report=dict(done=False))
        self.assertIsNone(assess(runs)["0-168"]["passed"])


if __name__ == "__main__":
    unittest.main()
