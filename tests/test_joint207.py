"""Small exhaustive physical examples, independent of any previous run."""
import itertools
import unittest
from unittest.mock import patch

import numpy as np
import torch

from agents.joint207 import Policy, _coverable


def _observation():
    return dict(
        ram=np.array([3., 1.]), ssd=np.array([2., 2.]), cpu=np.array([.8, .6]),
        r=np.array([1., 3.]), s=np.array([1., 2.]), biz=np.array([0, 0]),
        offset=np.array([0, 2]), inputs=np.array([.22]), data=np.array([3., 0.]),
        work=np.array([[.05, .1], [.1, .2]]), open=2,
        backlog=np.array([1., 0.]), traffic=np.array([.3, .7]),
        nominal_bw=np.array([120., 120.]), bw=np.array([99., 80.]),
        rates=np.array([[.1], [.3]]), sizes=np.ones((2, 1)), forecast=np.array([[.2], [.4]]),
        region=np.arange(2), prev=None, pinned=np.zeros((2, 2), bool),
        routes=np.array([[[0, 0], [1, 0]], [[0, 1], [0, 0]]]), prop=np.zeros((2, 2)),
    )


class TestJointPolicy(unittest.TestCase):
    def setUp(self):
        state, threads = torch.get_rng_state(), torch.get_num_threads()
        self.addCleanup(torch.set_rng_state, state)
        self.addCleanup(torch.set_num_threads, threads)
        torch.set_num_threads(1)
        torch.manual_seed(207)
        self.p = Policy()
        self.o = _observation()

    def test_cover_boolean_matches_exhaustive_assignment(self):
        rng = np.random.default_rng(7)
        for _ in range(100):
            need = rng.integers(1, 5, size=(4, 2)).astype(float)
            room = rng.integers(1, 7, size=(3, 2)).astype(float)
            expected = any((np.eye(3)[list(ids)].T @ need <= room).all()
                           for ids in itertools.product(range(3), repeat=4))
            self.assertEqual(_coverable(need, room), expected)

    def test_rejected_draw_is_counted(self):
        # With equal scores the first choice is a coin flip. Host zero
        # blocks the only site of the large row. Backtracking is observable
        # in the trace even though the final matrix is deterministic.
        for p in self.p.d.parameters():
            p.data.zero_()
        with patch("torch.randperm", side_effect=torch.arange), \
                patch("torch.multinomial", side_effect=[torch.tensor([j]) for j in (0, 1, 0)]):
            x, logp = self.p.deploy(self.o)
        np.testing.assert_array_equal(x, [[0, 1], [1, 0]])
        self.assertAlmostEqual(logp.item(), -np.log(2.))

    def test_all_matrices_with_and_without_pins(self):
        o = self.o
        o["ram"][:] = 4.
        o["ssd"][:] = 3.
        for pinned in (False, True):
            o["pinned"][1, 1] = pinned
            o["ssd"][1] = 2. if pinned else 3.
            expected = set()
            for bits in itertools.product((False, True), repeat=4):
                x = np.array(bits).reshape(2, 2)
                union = x | o["pinned"]
                if (x.any(1).all() and (o["r"] @ union <= o["ram"]).all()
                        and (o["s"] @ union <= o["ssd"]).all()):
                    expected.add(bits)
            observed = set()
            with torch.no_grad():
                for _ in range(250):
                    x, logp = self.p.deploy(o)
                    self.assertEqual(x.dtype, bool)
                    self.assertTrue(torch.isfinite(logp))
                    observed.add(tuple(x.ravel()))
            self.assertEqual(observed, expected)

    def test_impossible_is_not_repaired(self):
        self.o["ram"][:] = 2.
        with self.assertRaisesRegex(ValueError, "no complete deployment"):
            self.p.deploy(self.o)

    def test_variable_size_and_cross_period_references(self):
        rng = np.random.default_rng(207)
        for n in (32, 35):
            length = np.array([2, 3, 4, 2, 4, 3, 3, 3])
            b, k = len(length), length.sum()
            off = np.r_[0, length.cumsum()]
            data = rng.uniform(.1, 8., k)
            data[off[1:] - 1] = 0.
            src, dst = np.where(~np.eye(n, dtype=bool))
            routes = np.zeros((n, n, 2*n), np.int32)
            routes[src, dst, src] = routes[src, dst, dst+n] = 1
            o = dict(ram=rng.uniform(4., 16., n), ssd=rng.uniform(10., 40., n),
                     cpu=rng.uniform(.5, 1., n), r=rng.uniform(.1, 2., k),
                     s=rng.uniform(.1, 5., k), biz=np.repeat(np.arange(b), length),
                     offset=off, inputs=rng.random(b), data=data, open=5,
                     work=rng.random((k, n)), backlog=rng.random(n),
                     traffic=rng.random(2*n), nominal_bw=np.full(2*n, 120.),
                     bw=rng.uniform(60., 110., 2*n), rates=rng.random((n, b)),
                     sizes=rng.random((n, b)), forecast=rng.random((n, b)),
                     region=np.arange(n) % 4, routes=routes, prop=np.zeros((n, n)),
                     prev=None, pinned=np.zeros((k, n), bool))
            with torch.no_grad():
                o["prev"], _ = self.p.deploy(o)
            o["pinned"] = o["prev"] & (rng.random((k, n)) < .4)
            x, lp = self.p.deploy(o)
            self.assertTrue(x.any(1).all() and torch.isfinite(lp))
            occupied = x | o["pinned"]
            self.assertTrue((o["r"] @ occupied <= o["ram"] + 1e-9).all())
            self.assertTrue((o["s"] @ occupied <= o["ssd"] + 1e-9).all())
            lp.backward()

    def test_score_gradients_and_dispatch_replay(self):
        o = self.o
        o["ram"][:] = 4.
        o["ssd"][:] = 3.
        o["prev"], d = self.p.deploy(o)
        trigger, t = self.p.trigger(o)
        self.assertIsInstance(trigger, bool)
        nodes = np.array([8, 5, 4], np.int32)
        features = np.arange(30, dtype=float).reshape(3, 10) / 100.
        node, s = self.p.dispatch(0, nodes, features)
        self.assertIn(node, nodes)
        replay = self.p.dispatch_logits(np.stack([features] * 2)).double().log_softmax(-1)
        self.assertAlmostEqual(replay[0, nodes == node].item(), s.item(), places=6)
        for lp, module in ((d, self.p.d), (s, self.p.s), (t, self.p.t)):
            self.p.zero_grad(set_to_none=True)
            self.assertEqual(lp.ndim, 0)
            lp.backward()
            norm = sum(p.grad.abs().sum().item() for p in module.parameters())
            self.assertTrue(np.isfinite(norm) and norm > 0)
            self.assertTrue(all(p.grad is None for m in self.p.children() if m is not module
                                for p in m.parameters()))


if __name__ == "__main__":
    unittest.main()
