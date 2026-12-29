"""Synthetic ledger and routing checks only. No simulator, policy or optimizer."""
import unittest

import numpy as np
import torch

from agents.control188 import Control, _traffic, loss


def example():
    rng = np.random.default_rng(188101)
    n, e = 32, 104
    chain = []
    for u, depth in enumerate((2, 3, 3, 3, 3, 3, 3, 2)):
        sizes = [10., 6., 3., 0.]
        for j in range(depth):
            chain.append([u, j, depth, .08*(u+1), sizes[j],
                          sizes[j+1] if j+1 < depth else 0., 2., 4.])
    # Directed ring plus shortcuts. Route each pair clockwise.
    edges = [(a, (a+1+b) % n) for b in range(4) for a in range(n)][:e]
    links = np.array([[a, b, rng.uniform(2000., 9000.)] for a, b in edges])
    routes = np.zeros((n, n, e))
    for a in range(n):
        for b in range(n):
            routes[a, b, (a+np.arange((b-a) % n)) % n] = 1.
    x = np.stack([np.roll(np.eye(22, 32, dtype=np.uint8), k, axis=1)
                  for k in (0, 1, 7)])
    x[1, 4, [0, 6, 8]] = 1
    x[2, :, 3] = 1
    s = dict(stages=np.array(chain), nodes=np.column_stack((
                 rng.uniform(10., 16., n), np.full(n, 64.), np.full(n, 256.))),
             workers=np.full(n, 8), factor=np.repeat(rng.uniform(.7, 1.3, (22, 1)), n, 1),
             alpha=np.ones(8), beta=np.ones(8), links=links, routes=routes,
             contract=rng.choice([0., 30.], n), history=rng.random((24, n, 8)),
             valid=np.arange(24) >= 8, previous=x[0], carry=rng.random((22, 136, 4)))
    prev = dict(od=rng.integers(0, 100, (22, n, n)), boundary_dwell=rng.random(3024)*1.e4,
                served=rng.random((22, 136))*100., interference=rng.random((136, 22, 2))*1.e4)
    return s, prev, x


class TestControl188(unittest.TestCase):
    def setUp(self):
        self.addCleanup(torch.set_num_threads, torch.get_num_threads())
        self.addCleanup(torch.set_rng_state, torch.get_rng_state())
        torch.set_num_threads(1)
        torch.manual_seed(18802)
        self.s, self.prev, self.x = example()
        self.net = Control()

    def test_uniform_dispatch_and_hops(self):
        s = self.s
        pi = torch.tensor(self.x, dtype=torch.double)
        pi = pi/pi.sum(-1, keepdim=True)
        rates = torch.arange(8*32, dtype=torch.double).reshape(8, 32)
        st = torch.from_numpy(s["stages"])
        src, dest, hops = _traffic(rates, st[:, 0].long(), st[:, 1] == 0, pi,
                                   torch.from_numpy(s["routes"]).flatten(0, 1))
        for k, x in enumerate(self.x):
            for i, (u, j, *_) in enumerate(s["stages"]):
                if j == 0:
                    incoming = rates[int(u)].numpy()
                np.testing.assert_allclose(src[k, i].numpy(), incoming)
                by_hop, assigned = np.zeros(104), np.zeros(32)
                for a in np.flatnonzero(incoming):
                    for b in np.flatnonzero(x[i]):
                        amount = incoming[a]/x[i].sum()
                        assigned[b] += amount
                        by_hop += amount*s["routes"][a, b]
                np.testing.assert_allclose(dest[k, i].numpy(), assigned)
                np.testing.assert_allclose(hops[k, i].numpy(), by_hop)
                incoming = assigned

    def test_batch_and_initial_scale(self):
        full = self.net(self.s, self.prev, self.x)
        self.assertEqual(tuple(full.shape), (3, 3024))
        self.assertTrue(torch.isfinite(full).all() and (full >= 0.).all())
        self.assertLess(float(full.detach().expm1().sum(1).max()), 100.)
        for a, b in ((0, 704), (704, 2992)):
            self.assertFalse(torch.equal(full[0, a:b], full[1, a:b]))
        self.assertTrue(torch.equal(full[0, 2992:], full[1, 2992:]))
        single = torch.cat([self.net(self.s, self.prev, x[None]) for x in self.x])
        torch.testing.assert_close(single, full)
        torch.testing.assert_close(self.net(self.s, self.prev, self.x[::-1]), full.flip(0))
        for bad in (self.x[0], self.x[:0], self.x*0, self.x*2):
            with self.assertRaises(ValueError):
                self.net(self.s, None, bad)

    def test_permuting_nodes_links_and_ledger(self):
        # Relabeling hosts or directed edges also permutes exactly those
        # outputs. This catches interleaved CPU/edge and reversed OD layouts.
        s, prev = self.s, self.prev
        rng = np.random.default_rng(1988)
        n = rng.permutation(32)
        e = rng.permutation(104)
        both = np.r_[n, 32+e]
        out = self.net(s, prev, self.x)
        relabeled = dict(s, nodes=s["nodes"][n], workers=s["workers"][n], contract=s["contract"][n],
                         factor=s["factor"][:, n], routes=s["routes"][n][:, n][:, :, e],
                         history=s["history"][:, n], carry=s["carry"][:, both],
                         previous=s["previous"][:, n], links=s["links"][e].copy())
        relabeled["links"][:, :2] = np.argsort(n)[relabeled["links"][:, :2].astype(int)]
        ledger = dict(prev, od=prev["od"][:, n][:, :, n], served=prev["served"][:, both],
                      interference=prev["interference"][both], boundary_dwell=prev["boundary_dwell"].copy())
        ledger["boundary_dwell"][-32:] = prev["boundary_dwell"][-32:][n]
        got = self.net(relabeled, ledger, self.x[:, :, n])
        torch.testing.assert_close(got[:, :704].view(3,22,32), out[:, :704].view(3,22,32)[:, :, n])
        torch.testing.assert_close(got[:, 704:2992].view(3,22,104), out[:, 704:2992].view(3,22,104)[:, :, e])
        torch.testing.assert_close(got[:, -32:], out[:, -32:][:, n])

    def test_cold_history_and_detachment(self):
        s = dict(self.s, valid=np.zeros(24, dtype=bool), previous=np.zeros((22,32)))
        x = torch.tensor(self.x, dtype=torch.float32, requires_grad=True)
        pred = self.net(s, None, x)
        other = self.net(dict(s, history=self.s["history"]*1.e4), None, x)
        torch.testing.assert_close(pred, other, atol=0., rtol=0.)
        target = torch.zeros_like(pred)
        target[:, [0, 180, 704, 1270, 2991, 3023]] = 1.e5
        target.requires_grad_()
        self.net.loss(pred, target).backward()
        self.assertIsNone(x.grad)
        self.assertIsNone(target.grad)
        for name, p in self.net.named_parameters():
            self.assertIsNotNone(p.grad, name)
            self.assertTrue(torch.isfinite(p.grad).all(), name)

    def test_sparse_loss_and_all_coordinates(self):
        pred = torch.ones(3, 3024, dtype=torch.double, requires_grad=True)
        target = torch.zeros_like(pred)
        target[0, -1] = np.expm1(4.)
        target[2] = np.expm1(3.)
        result = loss(pred, target)
        self.assertAlmostEqual(float(result.detach()), (5.+1.+4.)/3.)
        result.backward()
        self.assertTrue((pred.grad[target == 0.] > 0.).all())
        self.assertTrue((pred.grad[target > 0.] < 0.).all())
        self.assertEqual(float(Control.loss(target.log1p(), target)), 0.)
        with self.assertRaises(ValueError):
            loss(pred, -target)
        with self.assertRaises(ValueError):
            loss(pred, target[:, :-1])


if __name__ == "__main__":
    unittest.main()
