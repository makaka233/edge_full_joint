"""Joint probability, support, independence and CPU checks without simulation."""
from pathlib import Path
from time import perf_counter
from types import SimpleNamespace
import unittest

import numpy as np
import torch

from agents.legal174 import Legal
from agents.proposal176 import N, S, Proposal, draw, kl, pressure, score
from training.learn175 import pack


def boundary():
    rng = np.random.default_rng(176)
    length = np.array([2, 3, 3, 3, 3, 3, 3, 2])
    stage = np.ones((S, 8))
    stage[:, 0] = np.repeat(np.arange(8), length)
    stage[:, 1] = np.concatenate([np.arange(n) for n in length])
    stage[:, 2] = np.repeat(length, length)
    stage[:, 3:6] = rng.uniform(.1, 2., (S, 3))
    nodes = np.ones((N, 3))
    nodes[:, 0] = rng.uniform(10., 30., N)
    nodes[:6, 1:] = 2.
    obs = dict(history=rng.random((24, N, 8)), valid=np.ones(24),
               stages=stage, nodes=nodes, previous=rng.integers(2, size=(S, N)),
               links=np.c_[rng.integers(N, size=(104, 2)), rng.uniform(100, 500, 104)],
               routes=rng.random((N, N, 104)) < .03,
               alpha=rng.random(8), beta=rng.random(8), carry=rng.random((S, 136, 4)),
               residual=rng.random(168), t=4)
    return obs, rng.random(3296)


class ProposalTests(unittest.TestCase):
    def setUp(self):
        self.addCleanup(torch.set_num_threads, torch.get_num_threads())
        self.addCleanup(torch.set_rng_state, torch.get_rng_state())
        torch.set_num_threads(1)
        torch.manual_seed(176)
        self.rng = np.random.default_rng(176)
        self.obs, self.old = boundary()

    def check_support(self, b, obs):
        size = len(b.x)
        self.assertEqual(b.ids.shape, (N, size))
        self.assertEqual(b.x.dtype, np.uint8)
        self.assertEqual(b.order.dtype, np.int64)
        self.assertEqual(b.logp.dtype, torch.float64)
        self.assertFalse(b.logp.requires_grad)
        self.assertTrue((b.x.sum(2) >= 1).all())
        used = b.x.transpose(0, 2, 1) @ obs["stages"][:, 6:8]
        self.assertTrue((used <= obs["nodes"][:, 1:3]).all())
        legal = Legal(obs["nodes"], obs["stages"], b.order)
        seen = [0] * size
        logp = torch.zeros(size, dtype=torch.float64)
        for k, step in enumerate(b.steps):
            self.assertTrue(torch.equal(step.valid, step.lp.isfinite()))
            torch.testing.assert_close(step.lp.exp().sum(1), torch.ones_like(logp))
            for i in range(size):
                masks, rows, valid = legal.candidates(k, seen[i])
                np.testing.assert_array_equal(valid, step.valid[i])
                idx = b.ids[k, i]
                self.assertTrue(valid[idx])
                np.testing.assert_array_equal(rows[idx], b.x[i, :, b.order[k]])
                seen[i] |= int(masks[idx])
                logp[i] += step.lp[i, idx]
        self.assertTrue(any(not st.valid.all() for st in b.steps))
        torch.testing.assert_close(logp, b.logp, atol=2.e-12, rtol=0.)

    def test_teacher_forcing_independence_and_gradients(self):
        for variant in ("F", "L"):
            model = Proposal(variant)
            state = pack(self.obs, self.old, variant)
            bundle = draw(model, state, self.obs, self.rng)
            self.check_support(bundle, self.obs)
            forced = SimpleNamespace(order=bundle.order, ids=bundle.ids[:, ::-1])
            clone = draw(model, state, self.obs, None, forced=forced)
            np.testing.assert_array_equal(clone.x, bundle.x[::-1])
            torch.testing.assert_close(clone.logp, bundle.logp.flip(0), atol=1.e-6, rtol=0.)
            self.assertEqual(kl(model, bundle), 0.)
            lp = score(model, bundle)
            self.assertTrue(lp.requires_grad)
            torch.testing.assert_close(lp, bundle.logp, atol=0., rtol=0.)
            lp.mean().backward()
            # A scalar additive-field bias changes each logit by the cardinality
            # of its candidate set. This gives an exact independent score check.
            expected = sum((step.lp.exp() @ step.rows.double().sum(1)).mean()
                           for step in bundle.steps)
            analytic = float(bundle.x.sum((1, 2)).mean() - expected.item())
            self.assertAlmostEqual(float(model.field.bias.grad[0]), analytic, delta=2.e-5)
            for name, p in model.named_parameters():
                self.assertIsNotNone(p.grad, name)
                self.assertTrue(p.grad.isfinite().all(), name)
                self.assertTrue(p.grad.abs().sum() > 0, name)
            with torch.no_grad():
                model.field.bias[0].add_(.2)
            updated = draw(model, state, self.obs, None, forced=bundle)
            exact = sum(float((old.lp[old.valid].exp() *
                               (old.lp[old.valid] - new.lp[old.valid])).sum())
                        for old, new in zip(bundle.steps, updated.steps))
            self.assertGreater(exact, 0.)
            self.assertAlmostEqual(kl(model, bundle), exact, places=10)
            self.assertTrue(np.array_equal(updated.x, bundle.x))
            invalid = next((k, i, j) for k, st in enumerate(bundle.steps)
                           for i, j in torch.nonzero(~st.valid).tolist())
            k, i, j = invalid
            bad = SimpleNamespace(order=bundle.order, ids=bundle.ids.copy())
            bad.ids[k, i] = j
            with self.assertRaises(ValueError):
                draw(model, state, self.obs, None, forced=bad)

    def test_joint_pressure_vanishes_after_additional_replica(self):
        placed = torch.zeros(2, S, N)
        placed[:, :2, 0] = 1.
        placed[1, 0, 1] = 1.
        load = torch.full((S, N), .6)
        carry = torch.zeros(N)
        carry[0] = .1
        features, first, total = pressure(placed, placed.sum(2, keepdim=True), load, carry, 2)
        torch.testing.assert_close(total[:, 0], torch.tensor([1.3, .7]))
        torch.testing.assert_close(features[:, 1, 1], total[:, 0])
        self.assertTrue((first[:, :2] == 0.).all())
        self.assertTrue((first[:, 2:] == .6).all())

    def test_low_cannot_read_full_state(self):
        model = Proposal("L")
        state = pack(self.obs, self.old, "L")
        reference = draw(model, state, self.obs, self.rng, size=3)
        for key in ("carry", "feedback", "stages", "alpha", "beta", "residual",
                    "links", "routes", "previous"):
            state[key] = torch.ones_like(state[key])
        forced = draw(model, state, self.obs, None, size=3, forced=reference)
        torch.testing.assert_close(forced.logp, reference.logp, atol=0., rtol=0.)

    def test_real_catalog_and_timing_when_available(self):
        path = Path(__file__).resolve().parents[1] / "runs/results/REBUILD175/F_175001_a"
        file = next(path.glob("trace_*_0002.npz"), None)
        if file is None:
            self.skipTest("real REBUILD175 observation not available")
        from research.REBUILD175.pressure import path_incidence
        with np.load(file, allow_pickle=False) as data:
            obs = {k:data[k][0] for k in ("valid", "previous", "residual", "nodes",
                                         "stages", "links", "alpha", "t", "carry")}
            obs.update(history=data["h"][0].transpose(2, 0, 1),
                       beta=data["demand_beta"][0], routes=path_incidence())
            state = pack(obs, data["feedback"][0], "F")
        model = Proposal()
        times = []
        for _ in range(3):
            start = perf_counter()
            b = draw(model, state, obs, self.rng)
            times.append(perf_counter() - start)
        print("REBUILD176 single-thread B=16 draw seconds", times, flush=True)
        self.check_support(b, obs)
        clone = draw(model, state, obs, None, forced=b)
        torch.testing.assert_close(b.logp, clone.logp, atol=0., rtol=0.)
        np.testing.assert_array_equal(b.x, clone.x)
        torch.testing.assert_close(b.logp, score(model, b), atol=0., rtol=0.)
        self.assertEqual(kl(model, b), 0.)


if __name__ == "__main__":
    unittest.main()
