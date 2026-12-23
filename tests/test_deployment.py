"""Current environment and cold-start policy contracts, without training on fixtures."""
import json
from unittest import TestCase

import numpy as np
import torch

from agents.deployment.actor import AgentD, State
from agents.deployment.distribution import adjacent_room, log_distribution, order_logp, sample
from training.deployment import CONFIG, fingerprint, setup
from training.deployment_feedback import NOMINAL
from training.environment import Environment
from training.learning import advantages, service_advantages, update_block
from training.rollout import assess, pairing


class TestDeployment(TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cfg = json.loads(CONFIG.read_bytes())
        cls.dll, cls.cat, cls.routes = setup(cls.cfg)

    def new(self, seed=101):
        return AgentD(self.cat, self.routes, seed)

    def test_no_checkpoint_dependency(self):
        a, b = self.new(), self.new(102)
        self.assertNotEqual(fingerprint(a), fingerprint(b))
        self.assertEqual(fingerprint(a), fingerprint(self.new()))
        self.assertFalse(torch.optim.Adam(a.parameters()).state)

    def test_adjacent_room_is_only_a_feature(self):
        model = self.new()
        prefix = np.zeros((2,22,32), np.uint8)
        prefix[0,1,2] = 1
        free = np.broadcast_to([40,640], (2,32,2)).copy()
        free[:,1,1] = 200
        x = adjacent_room(np.array([0,21]), prefix, free, model.need, model.linked.numpy())
        self.assertFalse(x[0,:,0].any())
        self.assertFalse(x[1,:,1].any())
        self.assertTrue(x[0,0,1])
        self.assertFalse(x[0,1,1] or x[0,2,1])

    def test_extreme_log_odds(self):
        logits = torch.tensor([[3000., -4000., 1e6]], requires_grad=True)
        p = log_distribution(logits, torch.tensor([[True, True, False]]))
        self.assertGreater(float(p[0, 1].detach().exp()), 0.)
        self.assertEqual(float(p[0, 2].detach().exp()), 0.)
        self.assertAlmostEqual(float(p.detach().exp().sum()), 1., places=12)
        p[0, 1].backward()
        self.assertTrue(torch.isfinite(logits.grad).all())

    def test_initial_observation_and_replay(self):
        model = self.new()
        for seed in (101, 102, 103):
            with Environment(self.dll, seed, 168, occupancy=True) as env:
                state = State.read(*env.observe(), env.resources())
                actions, tape = sample(model, [state]*8, [[seed, i] for i in range(8)], True)
                logp = tape.replay(model)
                np.testing.assert_allclose(logp.detach().numpy(), tape.old, atol=1e-5)
                np.testing.assert_allclose(np.bincount(tape.batch, weights=tape.old),
                                           [a.logp for a in actions])
                for act in actions:
                    env.validate_layout(act.action)
                    self.assertTrue(act.action.any(1).all())
                    self.assertLessEqual(act.logp, 0)
                np.testing.assert_array_equal(actions[0].action,
                                              model.act(*env.observe(), env.resources(), [seed, 0]).action)
                model.zero_grad()
                logp.sum().backward()
                for layer in (model.physical, model.chain, model.place, model.finish):
                    self.assertGreater(sum(float(p.grad.norm()) for p in layer.parameters()), 0.)

    def test_inputs_affect_distribution(self):
        model = self.new()
        with Environment(self.dll, 100, 168, occupancy=True) as env:
            a = np.zeros(13160)
            b = a.copy()
            b[:32] = 5
            frame = env.resources()
            states = [State.read(x, 24, frame) for x in (a, b)]
            w = model(states)[0]
            self.assertGreater(float((w[1]-w[0]).abs().max().detach()), 1.e-6)
            invalid = frame.copy()
            invalid[32:64] = 1
            with self.assertRaises(ValueError):
                sample(model, [State.read(a, 24, invalid)], [[1]])
            a[0] = np.nan
            with self.assertRaises(ValueError):
                State.read(a, 24, frame)

    def test_direction_and_temperature(self):
        net = self.new().eval()
        for u, v, w in [(0, 2, 15), (9, 18, 10), (7, 2, 2)]:
            for d, pair in enumerate([((u, v), (u, w)), ((v, u), (w, u))]):
                shared = self.routes[pair[0]] * self.routes[pair[1]]
                actual = float(net.common[d, u, v, w])
                self.assertAlmostEqual(actual, float(shared @ (1000/self.cat.links[:, 2])))
        with Environment(self.dll, 100, 168, occupancy=True) as env:
            state = State.read(*env.observe(), env.resources())
            _, record = sample(net, [state], [[1]], True)
            np.testing.assert_allclose(record.replay(net).detach().numpy(), record.old, atol=1.e-5)

    def test_service_credit(self):
        def row(x):
            return dict(steps=[dict(service_area=[x*NOMINAL]+[0]*7),
                               dict(service_area=[NOMINAL]*8)])
        signal = service_advantages([row(3), row(1)], 2, 2)
        self.assertEqual(signal[0, 0, 0], 1.)
        self.assertEqual(np.count_nonzero(signal), 2)

    def test_order_probability_and_live_update(self):
        import itertools
        permutations = np.array(list(itertools.permutations(range(3))))
        score = torch.tensor([1., .5, -1.]).expand(6, 3)
        self.assertAlmostEqual(float(order_logp(score, permutations).exp().sum()), 1.)
        with Environment(self.dll, 101, 168, occupancy=True) as env:
            frame = env.resources()
        model = self.new()
        opt = torch.optim.Adam(model.parameters())
        obs = np.zeros(13160)
        obs[:6144:8] = 1.
        state = State.read(obs, 24, frame)
        records = []
        for j in range(2):
            _, tape = sample(model, [state]*3, [[i,j] for i in range(3)], True)
            np.testing.assert_allclose(tape.replay_order(model).detach(), tape.order_lp)
            records.append(([0,1,2],tape))
        def steps(t):
            return [dict(report=dict(time=(i+1)*7200), risk=dict(reason=0, area=(i+1)*8*t),
                         service_area=[t]*8) for i in range(4)]
        keys = [(1,0), (1,1), (2,0), (2,1)]
        r = update_block(model, opt, [steps(100), steps(2), steps(1), []], keys, records, 2, 2)
        self.assertTrue(r["updated"])
        self.assertGreater(float(model.priority.weight.detach().abs().sum()), 0)

    def test_delay_is_linear_and_causal(self):
        def trajectory(a, b):
            return dict(seed=1, status="window", failed=False,
                        steps=[dict(risk=dict(area=x*NOMINAL)) for x in [a, a+b]])
        mode, a = advantages([trajectory(2, 1), trajectory(1, 1)], 2, 2)
        self.assertEqual(mode, "area")
        np.testing.assert_allclose(a, [[.5, 0], [-.5, 0]])
        _, b = advantages([trajectory(101, 1), trajectory(1, 1)], 2, 2)
        np.testing.assert_allclose(b, 100*a)
        mode, risk = advantages([trajectory(2, 1), dict(seed=1, status="risk", failed=True,
                                                        seconds=7200)], 2, 2)
        self.assertEqual(mode, "risk")
        self.assertTrue((risk[1] > 0).all())

    def test_missing_pairs_and_exogenous_mismatch(self):
        seeds = self.cfg["test_seeds"]
        def rows(d):
            return [dict(seed=s, status="settled", steps=[], area=d*10, arrivals=10, delay=d)
                    for s in seeds]
        a, b = rows(.4), rows(.35)
        self.assertEqual(assess(a, b, seeds)["verdict"], "passed")
        a[1]["status"] = "risk"
        self.assertEqual(assess(a, b, seeds)["verdict"], "incomplete_pairs")
        b[2]["status"] = "risk"
        self.assertEqual(assess(a, b, seeds)["verdict"], "failed")
        row = dict(stamp="a", fingerprint=1, report=dict(time=7200, arrived=20))
        with self.assertRaises(AssertionError):
            pairing([(1, [row]), (1, [dict(row, fingerprint=2)])])
