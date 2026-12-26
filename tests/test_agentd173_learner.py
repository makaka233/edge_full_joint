"""Mechanism tests with synthetic periods only, never an evaluation protocol."""
from copy import deepcopy
from dataclasses import replace
from unittest import TestCase

import numpy as np
import torch

from agents.deployment.learner import (
    Learner, Period, Settings, actor_weight, exclusive_suffix, per_bit_kl,
)
from agents.deployment.legality import Legality
from agents.deployment.physics import N, R
from agents.deployment.policy import AgentD

if __package__:
    from .test_agentd173_policy import synthetic_obs
else:
    from test_agentd173_policy import synthetic_obs


class LearningTest(TestCase):
    @classmethod
    def setUpClass(cls):
        cls.addClassCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)

    def test_controls_off_by_default_and_exclusive_in_both_shapes(self):
        cfg = Settings()
        self.assertEqual(cfg.periods, 168)
        self.assertEqual(cfg.cost_control, 0.)
        self.assertEqual(cfg.physical_control, 0.)
        increments = torch.tensor([[1., 2.], [3., 4.], [5., 6.]])
        expected = torch.tensor([[8., 10.], [5., 6.], [0., 0.]])
        torch.testing.assert_close(exclusive_suffix(increments, 0.), expected)
        v = torch.tensor([2., 5., 7.])
        adv, target, tail = actor_weight(20., v, increments[:, 0], torch.ones(3), 4., 1.)
        torch.testing.assert_close(target, torch.tensor([8., 11., 16.]))
        torch.testing.assert_close(adv, target-v)
        self.assertEqual(tail.item(), 13.)

    def test_expected_gradient_with_dynamic_masks_and_future_cost(self):
        # x=0 forces y=1. The second period chooses z after seeing y. Compare
        # the exact derivative over all leaves to the weighted score function,
        # including inaccurate, sign-reversed and zero control predictions.
        theta = torch.tensor([-.4, .2, .6], dtype=torch.float64, requires_grad=True)
        for control in (0., 1., -3.):
            expected_cost = 0.
            estimate = torch.zeros_like(theta)
            for x, y in [(0, 1), (1, 0), (1, 1)]:
                for z in range(2):
                    p = theta[0].sigmoid()
                    q = theta[1].sigmoid() if x else theta.new_tensor(1.)
                    r = (theta[2] - 1.2*y).sigmoid()
                    prob = ((p if x else 1-p) * (q if y else 1-q)
                            * (r if z else 1-r))
                    late = 1.4 + 3.2*x*y*z + .3*z
                    cost = 1. - .2*x + late
                    expected_cost += prob*cost
                    with torch.no_grad():
                        a = torch.stack([x-p, y-q, z-r])
                        az, _, tail = actor_weight(late, a.new_tensor([1.+y]),
                                                   a.new_tensor([-2.+x]), a[2:], 0., control)
                        early, _, _ = actor_weight(cost, a.new_tensor([.3, 1.+x]),
                                                   a.new_tensor([8., .4-x]), a[:2], tail, control)
                        estimate += prob*a*torch.cat([early, az])
            exact, = torch.autograd.grad(expected_cost, theta)
            self.assertGreater(exact[0].item(), 0.)
            torch.testing.assert_close(estimate, exact, atol=1.e-12, rtol=1.e-12)

    def test_joint_kl_chain_rule(self):
        # Two free bits conditional on x=1, only one on x=0.
        p = torch.tensor([.43, .87], dtype=torch.float64)
        q = torch.tensor([.39, .92], dtype=torch.float64)
        mass = lambda a: torch.stack((1-a[0], a[0]*(1-a[1]), a[0]*a[1]))
        actual = (mass(p)*(mass(p).log()-mass(q).log())).sum()
        conditional = per_bit_kl(p.logit(), q.logit())
        torch.testing.assert_close(conditional[0]+p[0]*conditional[1], actual)
        self.assertGreater(actual.item(), 0.)
        torch.testing.assert_close(per_bit_kl(p.logit(), p.logit()), torch.zeros_like(p))

    def assert_same_state(self, before, after):
        if isinstance(before, dict):
            self.assertEqual(before.keys(), after.keys())
            for key in before:
                self.assert_same_state(before[key], after[key])
        elif isinstance(before, (list, tuple)):
            self.assertEqual(len(before), len(after))
            for a, b in zip(before, after):
                self.assert_same_state(a, b)
        elif torch.is_tensor(before):
            torch.testing.assert_close(before, after, atol=0., rtol=0.)
        else:
            self.assertEqual(before, after)

    def test_synthetic_update_and_rejection_restore_policy_and_moments(self):
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(173)
            model = AgentD()
        obs = synthetic_obs()
        rng = np.random.default_rng(173)
        legal = Legality(obs["stages"][:, -2:], obs["nodes"][:, -2:])
        action = model.sample(obs, legal, rng)
        row = Period(obs, action, rng.random(R), 20.)
        cfg = Settings(periods=1, request_scale=10., actor_lr=1.e-6, physics_lr=1.e-7)
        learner = Learner(model, cfg)
        events = []

        def report(tag, **data):
            events.append((tag, data))

        with self.assertRaises(ValueError):
            learner.update([], rng, report)
        order, bits, ids = action.unpack()
        stored = torch.from_numpy(action.logits)[ids]
        with torch.no_grad():
            v = model.replay(obs, action, values=True)[1].double()
        expected = (2. - v) * (bits[ids]-stored.sigmoid()) / N
        self.assertTrue(learner.update([row], rng, report))
        self.assertTrue(events[-1][1]["accepted"])
        self.assertGreater(events[-1][1]["physics_scale"], 0.)
        self.assertLess(events[-1][1]["surrogate"], 0.)
        self.assertLessEqual(events[-1][1]["kl"], cfg.kl)
        with torch.no_grad():
            updated = model.replay(obs, action).double()
            total = per_bit_kl(stored, updated).sum()
        self.assertAlmostEqual(events[-1][1]["kl"], float(total), places=10)
        gradient = model.actor.bias.grad[order]
        torch.testing.assert_close(gradient[ids], expected.float(), atol=1.e-8, rtol=1.e-6)
        self.assertEqual(gradient[action.masks != 3].count_nonzero().item(), 0)
        self.assertTrue(learner.actor_opt.state)
        self.assertTrue(learner.physics_opt.state)

        # Force all candidates to violate the step bound on a new rollout.
        # Baseline training is independent and may advance on a rejected step.
        learner.cfg = replace(cfg, max_delta=0.)
        row = replace(row, action=model.sample(obs, legal, rng))
        participants = [model.actor, model.physics, learner.actor_opt, learner.physics_opt]
        before = [deepcopy(obj.state_dict()) for obj in participants]
        events.clear()
        self.assertFalse(learner.update([row], rng, report))
        trials = [data for tag, data in events if tag == "candidate"]
        self.assertEqual(len(trials), cfg.checks)
        self.assertTrue(all(t["reason"] == "logit" for t in trials))
        self.assertEqual(trials[-1]["physics_scale"], 0.)
        for initial, obj in zip(before, participants):
            self.assert_same_state(initial, obj.state_dict())
