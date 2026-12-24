"""Integrated direct policy checks; native validation only, never a step."""
from unittest import TestCase
from unittest.mock import patch

import numpy as np
import torch

from agents.deployment.actor import DirectAgentD, State
from agents.deployment.distribution import direct_path, direct_sample
from training.environment import Environment, load_library, read_catalog, read_routes
from training.learning import direct_credit, direct_return, direct_update


class TestDirectPolicy(TestCase):
    @classmethod
    def setUpClass(cls):
        cls.dll = load_library()
        cls.catalog, cls.routes = read_catalog(cls.dll), read_routes(cls.dll)
        cls.seed = 160410001
        with Environment(cls.dll, cls.seed, 168, occupancy=True) as env:
            obs, valid = env.observe()
            cls.frame = env.resources()
            cls.state = State.read(obs, valid, cls.frame)
            assert env.report().time == 0
        cls.keys = [[160, cls.seed, 0, draw] for draw in range(4)]

    def model(self):
        return DirectAgentD(self.catalog, self.routes, 16041, dim=24)

    def test_sample_replay_density_and_same_training_inference_law(self):
        model = self.model()
        states = [self.state]*4
        actions, saved = direct_sample(model.eval(), states, self.keys)
        matrix, qlp, plp, freedom, plan = direct_path(model.train(), states, self.keys)
        for i, (action, record) in enumerate(zip(actions, saved["records"], strict=True)):
            np.testing.assert_array_equal(action.action, matrix[i].numpy())
            self.assertEqual(record["emitted"], np.packbits(matrix[i].numpy()).tobytes().hex())
            self.assertEqual(record["plan"], np.packbits(plan[i].numpy()).tobytes().hex())
            self.assertAlmostEqual(record["quantity_lp"], float(qlp[i].detach()), places=10)
            self.assertAlmostEqual(record["placement_lp"], float(plp[i].detach()), places=10)
            self.assertAlmostEqual(action.logp, float((qlp[i]+plp[i]).detach()), places=10)
            self.assertFalse(action.action.flags.writeable)
            self.assertTrue(action.action.flags.c_contiguous)
            self.assertLessEqual(record["quantity_lp"], 0)
            self.assertLessEqual(record["placement_lp"], 0)
            self.assertEqual(record["free_placements"], int(freedom[i]))
        self.assertTrue(qlp.requires_grad)
        self.assertTrue(plp.requires_grad)

    def test_paired_quantity_equal_locations_differ_and_native_audit_is_readonly(self):
        model = self.model()
        actions, saved = direct_sample(model, [self.state]*4, self.keys)
        for left, right in ((0, 1), (2, 3)):
            self.assertEqual(saved["records"][left]["plan"], saved["records"][right]["plan"])
            np.testing.assert_array_equal(actions[left].action.sum(1), actions[right].action.sum(1))
            self.assertFalse(np.array_equal(actions[left].action, actions[right].action))
        with patch.object(Environment, "step", side_effect=AssertionError("native step prohibited")):
            with Environment(self.dll, self.seed, 168, occupancy=True) as env:
                before = env.report()
                for action in actions:
                    original = action.action.tobytes()
                    env.validate_layout(action.action)
                    self.assertEqual(action.action.tobytes(), original)
                    self.assertEqual(env.report(), before)
                    use = action.action.astype(np.int64).T @ model.need.numpy()
                    self.assertTrue((use <= self.state.caps).all())
                    self.assertTrue((action.action.sum(1) >= 1).all())
                self.assertEqual(env.report().time, 0)

    def test_parameter_sets_and_quantity_placement_gradients_are_disjoint(self):
        model = self.model()
        quantity = list(model.quantity.parameters())
        placement = list(model.placement.parameters())
        self.assertFalse({id(p) for p in quantity} & {id(p) for p in placement})
        _, qlp, plp, freedom, _ = direct_path(model, [self.state]*4, self.keys)
        self.assertGreater(int(freedom.sum()), 0)
        qlp.sum().backward(retain_graph=True)
        self.assertTrue(all(p.grad is None for p in placement))
        self.assertGreater(sum(float(p.grad.abs().sum()) for p in quantity if p.grad is not None), 0.)
        model.zero_grad(set_to_none=True)
        plp.sum().backward()
        self.assertTrue(all(p.grad is None for p in quantity))
        self.assertGreater(sum(float(p.grad.abs().sum()) for p in placement if p.grad is not None), 0.)

    @staticmethod
    def rows(records):
        return [dict(seed=160410001, rep=draw, status="window", seconds=14400., arrivals=100,
                     area=100*delay, steps=[dict(policy=record)])
                for draw, (delay, record) in enumerate(zip((.1, .2, 1., 2.), records, strict=True))]

    def test_credit_signs_actual_updates_and_failed_suffix_rejection(self):
        model = self.model()
        _, saved = direct_sample(model, [self.state]*4, self.keys)
        records = saved["records"]
        rows = self.rows(records)
        credit = direct_credit(rows, 2)
        self.assertTrue(all(credit[self.seed, draw][0] > 0 for draw in (0, 1)))
        self.assertTrue(all(credit[self.seed, draw][0] < 0 for draw in (2, 3)))
        self.assertEqual([credit[self.seed, draw][1] > 0 for draw in range(4)], [True, False, True, False])
        for left, right in ((0, 1), (2, 3)):
            self.assertAlmostEqual(credit[self.seed, left][1], -credit[self.seed, right][1])
        early = dict(status="risk", seconds=3600.)
        late = dict(status="risk", seconds=10800.)
        self.assertLess(direct_return(early, 2), direct_return(late, 2))
        self.assertLess(direct_return(late, 2), direct_return(rows[-1], 2))
        with self.assertRaises(ValueError):
            direct_return(dict(status="interrupted", arrivals=100), 2)
        transitions = [dict(state=self.state, policy=record, period=0, seed=self.seed, draw=draw)
                       for draw, record in enumerate(records)]
        before_q = [p.detach().clone() for p in model.quantity.parameters()]
        before_p = [p.detach().clone() for p in model.placement.parameters()]
        optimizers = [torch.optim.SGD(model.quantity.parameters(), lr=1e-5),
                      torch.optim.SGD(model.placement.parameters(), lr=1e-5)]
        result = direct_update(model, optimizers, rows, transitions, 2)
        self.assertGreater(result["quantity_gradient"], 0.)
        self.assertGreater(result["placement_gradient"], 0.)
        self.assertTrue(any(not torch.equal(old, new) for old, new in zip(before_q, model.quantity.parameters())))
        self.assertTrue(any(not torch.equal(old, new) for old, new in zip(before_p, model.placement.parameters())))
