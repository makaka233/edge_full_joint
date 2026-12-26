"""Causality and distribution checks on synthetic inputs, without a simulator."""
from unittest import TestCase

import numpy as np
import torch

from agents.deployment.legality import Legality
from agents.deployment.physics import H, N, R, SPLITS
from agents.deployment.policy import AgentD, budget_features


def synthetic_obs():
    rng = np.random.default_rng(1773)
    lengths = (2, 3, 3, 3, 3, 3, 3, 2)
    needs = [(2, 4), (16, 18), (20, 22), (22, 24), (8, 232), (8, 296), (8, 328)]
    stages = [[s, j, length, 0.5, 4, 1]
              for s, length in enumerate(lengths) for j in range(length)]
    stages = np.column_stack((stages, [needs[i % len(needs)] for i in range(22)]))
    nodes = np.column_stack((rng.uniform(30, 80, 32), rng.integers(24, 36, 32),
                             np.tile([256, 384, 424, 640], 8)))
    links = np.column_stack((np.arange(104) % 32, (np.arange(104)+1) % 32,
                             rng.uniform(100, 1000, 104)))
    routes = np.zeros((32, 32, 104), np.float32)
    np.put_along_axis(routes, rng.integers(0, 104, (32, 32, 2)), 1, axis=2)
    return dict(history=rng.random((24, 32, 8), dtype=np.float32),
                valid=np.ones(24), previous=np.zeros((22, 32)),
                prior_feedback=rng.random(R), residual=rng.random(168), nodes=nodes,
                links=links, stages=stages, routes=routes, alpha=np.ones(8),
                beta=np.ones(8), t=0)


class PolicyTest(TestCase):
    @classmethod
    def setUpClass(cls):
        cls.addClassCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(173)
            cls.net = AgentD()
        cls.obs = synthetic_obs()
        cls.legal = Legality(cls.obs["stages"][:, -2:], cls.obs["nodes"][:, -2:])
        cls.action = cls.net.sample(cls.obs, cls.legal, np.random.default_rng(173))
        cls.order, cls.bits, cls.ids = cls.action.unpack()
        with torch.no_grad():
            cls.enc = cls.net.physics.encode(cls.obs, cls.order)

    def test_exact_action_and_distribution_replay(self):
        act = self.action
        self.assertEqual((N, R, H), (704, 3296, 4))
        self.assertEqual(self.enc.relations.shape, (N, H, R))
        self.assertEqual(act.masks.shape, (N,))
        self.assertEqual(set(act.masks), {1, 2, 3})
        self.assertTrue(act.layout.any(axis=1).all())
        used = act.layout.T @ self.obs["stages"][:, -2:]
        self.assertTrue((used <= self.obs["nodes"][:, -2:]).all())
        rng = np.random.default_rng(173)
        np.testing.assert_array_equal(self.legal.sample_order(rng), act.order)
        # Replay the same coins. Forced positions have no Bernoulli factor.
        coins = rng.logistic(size=N)
        choices = np.where(act.masks == 3, coins < act.logits, act.masks == 2)
        np.testing.assert_array_equal(choices, act.layout.ravel()[act.order])
        np.testing.assert_array_equal(act.logits[act.masks != 3], 0.)
        _, _, masks = self.legal.generate(None, lambda k, e, _: int(choices[k]), act.order)
        np.testing.assert_array_equal(masks, act.masks)
        logits, v, contrast, m, d = self.net.replay(self.obs, act, values=True)
        self.assertEqual(v.shape, self.ids.shape)
        self.assertEqual(contrast.shape, self.ids.shape)
        self.assertEqual(m.shape, (len(self.ids), R))
        self.assertEqual(d.shape, m.shape)
        self.assertTrue(torch.isfinite(v).all() and torch.isfinite(contrast).all())
        stored = torch.from_numpy(act.logits)[self.ids]
        torch.testing.assert_close(logits.double(), stored, atol=5e-5, rtol=1e-5)
        torch.testing.assert_close(logits.double().sigmoid(), stored.sigmoid(),
                                   atol=1e-5, rtol=1e-5)
        # The actor and critic both read the physical quantities, but their
        # gradients cannot update the frozen physical model or one another.
        actor = self.net.actor
        critic = self.net.critic
        phys = self.net.physics
        gv = torch.autograd.grad((v+contrast).sum(), (critic.weights, actor.gates, phys.wd),
                                 allow_unused=True)
        self.assertIsNone(gv[1])
        self.assertIsNone(gv[2])
        self.assertTrue((gv[0].abs().sum(dim=(0, 1)) > 0).all())
        gp = torch.autograd.grad(logits.sum(), (actor.bias, actor.gates, phys.wd, critic.weights),
                                 allow_unused=True)
        torch.testing.assert_close(gp[0][self.order], torch.tensor(act.masks == 3).float())
        self.assertTrue((gp[1].abs().sum(0) > 0).all())
        self.assertIsNone(gp[2])
        self.assertIsNone(gp[3])

    @torch.no_grad()
    def test_prefix_only_and_forced_choices_in_context(self):
        k = int(self.ids[len(self.ids)//2])
        selected = torch.tensor([0, k])
        data = self.net.physics.replay(self.enc, self.order, self.bits, selected)
        m, d, prefix = data
        self.assertTrue((prefix[0] == 0).all())
        torch.testing.assert_close(prefix[1, self.order[:k]], 2*self.bits[:k]-1)
        self.assertTrue((prefix[1, self.order[k:]] == 0).all())
        future = self.bits.clone()
        future[k:] = 1 - future[k:]
        altered = self.net.physics.replay(self.enc, self.order, future, selected)
        for before, after in zip(data, altered):
            torch.testing.assert_close(before, after, atol=0, rtol=0)
        self.assertTrue((self.action.masks[:k] != 3).any())
        budget = budget_features(self.enc, prefix, self.order[selected])
        used = prefix[1].clamp_min(0).view(22, 32).T @ self.enc.needs
        torch.testing.assert_close(budget[1, :64], (1-used/self.enc.caps).flatten())
        for readout in (m, d):
            for group in readout.split(SPLITS, dim=-1):
                self.assertTrue(torch.isfinite(group).all())
                self.assertGreater(group.abs().sum().item(), 0)

    def test_physics_backpropagates_to_earlier_rows_only(self):
        k = int(self.ids[len(self.ids)//2])
        relations = self.enc.relations.detach().requires_grad_()
        enc = self.enc._replace(relations=relations)
        m, d, _ = self.net.physics.replay(enc, self.order, self.bits, torch.tensor([k]))
        gradient, = torch.autograd.grad((m.square()+d.square()).sum(), relations)
        self.assertTrue((gradient[:k+1].abs().sum(dim=1) > 0).all())
        self.assertEqual(gradient[k+1:].count_nonzero().item(), 0)

    @torch.no_grad()
    def test_all_history_bins_are_available_to_attention(self):
        enc = self.net.physics.encoder
        captured = []
        hook = enc.history_key.register_forward_pre_hook(lambda _, args: captured.append(args[0]))
        try:
            before = enc(self.obs)[0]
            swapped = self.obs["history"].copy()
            swapped[[4, 17]] = swapped[[17, 4]]
            after = enc(dict(self.obs, history=swapped))[0]
        finally:
            hook.remove()
        torch.testing.assert_close(captured[0][:, :24],
                                   torch.tensor(self.obs["history"]).view(24, 256).T)
        self.assertGreater((before-after).abs().max().item(), 1.e-6)
