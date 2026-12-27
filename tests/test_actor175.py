"""Independent tests for legal sampling, conditional transfer and policy gradients."""
import unittest
from types import SimpleNamespace

import numpy as np
import torch

from agents.actor175 import (Actor, Choice, N, W, Policy, _prefixes, _score_loss,
                             divergence, loss, replay, sample)
from agents.physics174 import pack


def boundary():
    rng = np.random.default_rng(111)
    cat = np.repeat(np.arange(8), [2, 3, 3, 3, 3, 3, 3, 2])
    stages = np.ones((22, 8))
    stages[:, 0] = cat
    for kind in range(8):
        size = (cat == kind).sum()
        stages[cat == kind, 1] = np.arange(size)
        stages[cat == kind, 2] = size
    nodes = np.ones((32, 3))
    nodes[:, 0] = rng.uniform(5, 50, 32)
    # All but seven sites fit one stage, exposing nontrivial continuation masks.
    nodes[:7, 1:] = 2.
    obs = dict(history=rng.random((24, 32, 8)), valid=np.ones(24),
               stages=stages, nodes=nodes, previous=rng.integers(2, size=(22, 32)),
               links=np.c_[rng.integers(32, size=(104, 2)), rng.uniform(10, 100, 104)],
               routes=(rng.random((32, 32, 104)) < .03), alpha=rng.random(8),
               beta=rng.random(8), residual=rng.random(168), t=4)
    state = pack(obs, rng.random(3296))
    state["carry"] = torch.from_numpy(rng.random((22, 136, 4)).astype(np.float32))
    return obs, state


class ActorTests(unittest.TestCase):
    def setUp(self):
        threads = torch.get_num_threads()
        self.addCleanup(torch.set_num_threads, threads)
        self.addCleanup(torch.set_rng_state, torch.get_rng_state())
        torch.set_num_threads(1)
        torch.manual_seed(175)
        self.obs, self.state = boundary()
        self.rng = np.random.default_rng(175)
        self.policy = Policy()

    def assert_feasible(self, x):
        self.assertTrue((x.sum(1) >= 1).all())
        required = x.T @ self.obs["stages"][:, 6:]
        self.assertTrue((required <= self.obs["nodes"][:, 1:]).all())

    def test_continuations_share_only_selected_prefix_and_do_not_perturb_main(self):
        p = sample(self.policy, self.state, self.obs, self.rng)
        self.assert_feasible(p.x)
        p0 = sample(self.policy, self.state, self.obs, np.random.default_rng(175), controls=False)
        np.testing.assert_equal(p.x, p0.x)
        self.assertFalse(p0.controls)
        self.assertEqual([0, 1, 2, 3], [(k-1)//8 for k in p.controls])
        for cut, x in p.controls.items():
            self.assert_feasible(x)
            np.testing.assert_equal(x[:, p.order[:cut]], p.x[:, p.order[:cut]])
        paired = sample(self.policy, self.state, self.obs, self.rng, p, 17, False)
        self.assert_feasible(paired.x)
        np.testing.assert_equal(paired.order, p.order)
        np.testing.assert_equal(paired.ids[:17], p.ids[:17])
        self.assertEqual(replay(self.policy, p, self.obs), 0.)
        self.assertEqual(replay(self.policy, paired, self.obs), 0.)
        self.assertLess(max(divergence(self.policy, [p, paired])), 2.e-5)
        self.assertTrue(any((~c.valid).any() for c in p.steps))
        for c in p.steps:
            self.assertFalse(c.lp.exp()[~c.valid].count_nonzero())
            self.assertAlmostEqual(float(c.lp.exp().sum()), 1., places=12)
            self.assertAlmostEqual(float(c.lp.exp().dot(c.centered)), 0., places=10)
        p.x[0, 0] ^= 1
        with self.assertRaises(AssertionError):
            replay(self.policy, p, self.obs)

    def test_no_suffix_leak_and_full_vector_equals_fast_sum(self):
        p = sample(self.policy, self.state, self.obs, self.rng, controls=False)
        x, known, nodes = _prefixes(p)
        static = self.policy.prefix.encode(self.state)
        first = self.policy.prefix.decode(static, x, known, nodes)
        alt = self.policy.prefix.decode(static, x + (1 - known[:, None]), known, nodes)
        torch.testing.assert_close(first.features, alt.features, atol=0, rtol=0)
        for j, c in enumerate(p.steps):
            slow = (first.b[j] + c.rows @ first.u[j] + first.s[j] *
                    ((first.d[j] + c.rows @ first.v[j]).tanh() - first.d[j].tanh()))
            fast = first.costs(j, c.rows)
            ref = slow.sum(1)
            torch.testing.assert_close(fast - fast[0], ref - ref[0], atol=.0005, rtol=1.e-5)
        chosen = x[0, :, nodes].T
        self.assertEqual(first.realized(chosen).shape, (32, 137))

    def test_first_action_sees_future_cpu(self):
        p = sample(self.policy, self.state, self.obs, self.rng, controls=False)
        other = {k:v.clone() for k,v in self.state.items()}
        other["nodes"][p.order[-1], 0] *= 3.
        q = sample(self.policy, other, self.obs, np.random.default_rng(175), controls=False)
        ok = p.steps[0].valid
        self.assertGreater(float((p.steps[0].lp[ok]-q.steps[0].lp[ok]).abs().max()), 1.e-7)

    def test_supervision_gradient_and_gain_are_separate(self):
        p = sample(self.policy, self.state, self.obs, self.rng, controls=False)
        y = torch.randn(N, 6320)
        al, pl = loss(self.policy, p, 780., 310., y, 440., 9, raw_cost=500.)
        self.assertTrue(torch.isfinite(al + pl))
        # A common state-dependent shift changes neither gradient target.
        a2, p2 = loss(self.policy, p, 4580., 4110., y, 440., 9, raw_cost=500.)
        torch.testing.assert_close(al, a2, atol=0, rtol=0)
        torch.testing.assert_close(pl, p2, atol=0, rtol=0)
        al.backward(retain_graph=True)
        self.assertGreater(float(self.policy.prefix.site[0].weight.grad.norm()), 0.)
        self.assertGreater(float(self.policy.prefix.set_field.weight.grad.norm()), 0.)
        self.assertGreater(float(self.policy.actor.gain.weight.grad.norm()), 0.)
        self.policy.zero_grad(set_to_none=True)
        pl.backward()
        self.assertTrue(all(v.grad is None for v in self.policy.actor.parameters()))
        self.assertGreater(float(self.policy.prefix.events[-1].weight.grad.norm()), 0.)
        self.assertGreater(float(self.policy.prefix.set_field.weight.grad.norm()), 0.)
        self.assertTrue(all(torch.isfinite(v.grad).all() for v in self.policy.prefix.parameters()))
        with torch.no_grad():
            self.policy.prefix.set_field.weight.mul_(0.)
        self.assertGreater(divergence(self.policy, [p])[0], 1.e-6)

    def test_low_variant_does_not_observe_temporal_or_spatial_detail(self):
        low = Policy("L")
        changed = {k: v.clone() for k, v in self.state.items()}
        changed["h"] = self.state["h"].flip(2)
        changed["carry"].zero_()
        changed["routes"].zero_()
        changed["feedback"].zero_()
        for model, low_expected in ((low, True), (self.policy, False)):
            old, new = model.prefix.encode(self.state), model.prefix.encode(changed)
            self.assertEqual(torch.allclose(old, new, atol=1.e-6), low_expected)
            x = torch.randint(2, (1, 22, 32)).float()
            mask = torch.ones(1, 32)
            a = model.prefix.decode(old, x, mask, [2])
            b = model.prefix.decode(old, x.flip(2), mask, [2])
            self.assertEqual(torch.allclose(a.features, b.features), low_expected)

    def test_conditional_control_and_paired_score_against_exact_two_step_tree(self):
        actor = Actor().double()
        # All four subsets are legal in this small model except when a
        # previously uncovered identity must appear at the last site.
        rows = torch.tensor([[0., 0.], [1., 0.], [0., 1.], [1., 1.]], dtype=torch.double)
        cases = []
        for j in range(5):
            h = torch.randn(2, W, dtype=torch.double)
            signal = torch.randn(4, dtype=torch.double)
            ok = torch.tensor([not j or ((j-1) | a) == 3 for a in range(4)])
            lp = actor(h, rows, ok, signal)
            ctl = torch.randn(4, dtype=torch.double) * 10.
            cases.append((h, signal, ok, lp, ctl - lp.detach().exp().dot(ctl)))
        trajectories = []
        objective = 0.
        for i in range(4):
            for j in range(4):
                if (i | j) != 3:
                    continue
                mass = (cases[0][3][i] + cases[1+i][3][j]).exp()
                value = 2. * i + .5 * j - 7. * (i == 2 and j == 1)
                objective = objective + mass * value
                steps = []
                for k, a in ((0, i), (i+1, j)):
                    h, signal, valid, lp, ctrl = cases[k]
                    steps.append(Choice(rows, valid, a, h, lp.detach(), signal, ctrl))
                trajectories.append((i, mass.detach(), value, SimpleNamespace(steps=steps)))
        def scored(path, *args):
            def replay_tree(values, k, rows, valid):
                c = path.steps[k]
                return actor(c.feat, rows, valid, c.signal), None, None
            return _score_loss(SimpleNamespace(distribution=replay_tree), None, path, *args)
        parameters = tuple(actor.parameters())
        exact = torch.autograd.grad(objective, parameters)
        for paired in (False, True):
            result = 0.
            for i, p, y, a in trajectories:
                if not paired:
                    result = result + p * scored(a, y, 1., None, 2)
                    continue
                for j, q, z, b in trajectories:
                    if i != j:
                        continue
                    probability = p * q / cases[0][3][i].detach().exp()
                    result = result + .5 * probability * (
                        scored(a, y, 1., y-z, 1) +
                        scored(b, z, 1., z-y, 1))
            for g, ref in zip(torch.autograd.grad(result, parameters), exact):
                torch.testing.assert_close(g, ref, atol=2.e-12, rtol=2.e-12)


if __name__ == "__main__":
    unittest.main()
