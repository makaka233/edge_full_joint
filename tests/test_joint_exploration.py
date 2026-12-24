from unittest import TestCase
import numpy as np
import torch

from agents.deployment.actor import RoundAgentD
from agents.deployment.distribution import round_sample
from training.environment import Environment, load_library, read_catalog, read_routes
from training.learning import direct_return, round_update
from training.rollout import observe


class TestSharedExploration(TestCase):
    def test_mean_ranking_absorption(self):
        def score(d, risk=False, seconds=14400):
            return direct_return(dict(status="risk" if risk else "window", objective="absorbing_area",
                                      area=d*1000, arrivals=1000, seconds=seconds), 2)
        self.assertLess(score(.1)+score(10), 2*score(1))
        self.assertLess(score(.1, True, 1000), score(.1, True, 10000))
        self.assertLess(score(1, True), score(10000))

    def test_crossed_intercept_and_score(self):
        dll = load_library()
        with Environment(dll, 162800001, 168, occupancy=True) as env:
            s = observe(env)
            model = RoundAgentD(read_catalog(dll), read_routes(dll), 162900, joint=True)
            keys = [[162, 162800001, 0, i] for i in range(4)]
            actions, trace = round_sample(model, [s]*4, keys)
            data = trace["records"]
            for a in actions:
                env.validate_layout(a.action)
                self.assertTrue(np.all(a.action.sum(1) >= 1))
            shift = [d["shared_intercept"] for d in data]
            self.assertEqual(shift[0], shift[1])
            self.assertEqual(shift[2], shift[3])
            self.assertNotEqual(shift[0], shift[2])
            rows = [dict(seed=0, rep=i, status="window", objective="absorbing_area", area=1e8*(1+i),
                         arrivals=1000000) for i in range(4)]
            ts = [dict(state=s, seed=0, period=0, draw=i, policy=r) for i, r in enumerate(data)]
            opts = [torch.optim.Adam(net.parameters()) for net in (model.quantity, model.placement)]
            metrics = round_update(model, opts, rows, ts, 2)
            self.assertGreater(metrics["quantity_gradient"], 0)
            self.assertGreater(metrics["placement_gradient"], 0)
            self.assertGreater(model.quantity.population[-1].weight.grad.abs().sum().item(), 0)
            self.assertEqual(0, env.report().time)
