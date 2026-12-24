"""No simulation steps. Test real inference, training replay, and maximal continued paths."""
from unittest import TestCase
import numpy as np
import torch

from agents.deployment.actor import RoundAgentD
from agents.deployment.distribution import round_sample, round_path
from training.environment import Environment, load_library, read_catalog, read_routes
from training.rollout import observe
from training.learning import round_update


class TestRounds(TestCase):
    def setUp(self):
        self.dll = load_library()
        self.env = self.enterContext(Environment(self.dll, 161700001, 168, occupancy=True))
        self.state = observe(self.env)
        self.model = RoundAgentD(read_catalog(self.dll), read_routes(self.dll), 161999)
        self.keys = [[161, 161700001, 0, i] for i in range(4)]

    def test_replay_credit_and_inference(self):
        states = [self.state]*4
        acts, saved = round_sample(self.model.eval(), states, self.keys)
        obs, valid = self.env.observe()
        action = self.model.act(obs, valid, self.env.resources(), self.keys[0])
        np.testing.assert_array_equal(action.action, acts[0].action)
        matrix, lp, _, _, free, *_ = round_path(self.model.train(), states, self.keys)
        for i, act in enumerate(acts):
            self.env.validate_layout(act.action)
            np.testing.assert_array_equal(act.action, matrix[i].numpy())
            self.assertAlmostEqual(act.logp, float(lp[i].detach().sum()))
            self.assertFalse(act.action.flags.writeable)
            self.assertGreaterEqual(free[i].sum().item(), 22)
        rows = [dict(seed=161700001, rep=i, status="window", area=1+i, arrivals=10) for i in range(4)]
        ts = [dict(state=self.state, seed=161700001, period=0, draw=i, policy=r)
              for i,r in enumerate(saved["records"])]
        groups = (self.model.quantity, self.model.placement, self.model.baseline)
        opts = [torch.optim.Adam(n.parameters()) for n in groups]
        metrics = round_update(self.model, opts, rows, ts, 2)
        self.assertEqual(self.env.report().time, 0)
        for k in ("quantity", "placement", "baseline"):
            self.assertGreater(metrics[k+"_gradient"], 0.)
        for i,r in enumerate(rows):
            for bit,name in ((2,"quantity"),(1,"placement")):
                self.assertAlmostEqual(r["credit"][name], r["credit"]["reward"]-rows[i^bit]["credit"]["reward"])

    def test_boundary_paths_no_repair(self):
        # Diagnostic-only limiting distributions. Never used in a run.
        with torch.no_grad():
            head = self.model.quantity.hazard[-1]
            head.weight.zero_()
            for sign in (-1, 1):
                head.bias.fill_(1000*sign)
                actions, _ = round_sample(self.model, [self.state], self.keys[:1])
                a = actions[0].action
                self.env.validate_layout(a)
                if sign < 0:
                    self.assertEqual(a.sum(), 22)
                else:
                    need = self.model.need.numpy()
                    left = self.state.caps-a.T @ need
                    self.assertFalse(((a == 0) & (left >= need[:, None]).all(-1)).any())
        self.assertEqual(self.env.report().time, 0)
