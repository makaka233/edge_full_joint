"""REBUILD174 tensor invariants. No physical episodes or old deployment data."""
import unittest

import numpy as np
import torch

from agents.physics174 import Critic, Physical, WIDTH, pack, scales


def boundary():
    rng = np.random.default_rng(1220701)
    stages = np.ones((22, 8))
    stages[:, 0] = np.repeat(np.arange(8), [2, 3, 3, 3, 3, 3, 3, 2])
    stages[:, 1] = np.r_[0, 1, np.tile([0, 1, 2], 6), 0, 1]
    stages[:, 2] = np.where(np.isin(stages[:, 0], [0, 7]), 2, 3)
    o = dict(history=rng.random((24, 32, 8)), valid=np.ones(24, bool),
             nodes=rng.random((32, 3)), previous=rng.integers(0, 2, (22, 32)),
             stages=stages, alpha=np.ones(8), beta=np.ones(8), residual=rng.random(168),
             links=np.c_[rng.integers(32, size=(104, 2)), np.ones(104) * 2500],
             routes=rng.integers(2, size=(32, 32, 104)), t=6)
    return o, rng.random(3296)


def batch(p, n=1):
    return {k: v.unsqueeze(0).expand(n, *v.shape) for k, v in p.items()}


class PhysicalTests(unittest.TestCase):
    def setUp(self):
        self.threads = torch.get_num_threads()
        torch.set_num_threads(1)
        torch.manual_seed(10245)
        self.model = Physical()
        self.boundary = boundary()
        self.obs = batch(pack(*self.boundary))

    def tearDown(self):
        torch.set_num_threads(self.threads)

    def test_validity_and_ablations(self):
        o, f = self.boundary
        o['valid'][-1] = False
        a = pack(o, f)
        o['history'][-1] += 100
        self.assertTrue(torch.equal(pack(o, f)['h'], a['h']))
        short = pack(o, f, 'S')
        low = pack(o, f, 'L')
        o['history'][[1, 4]] = o['history'][[4, 1]]
        self.assertFalse(torch.equal(pack(o, f)['h'], a['h']))
        torch.testing.assert_close(pack(o, f, 'S')['h'], short['h'])
        torch.testing.assert_close(low['h'], pack(o, f + 15, 'L')['h'])
        self.assertEqual(float(low['feedback'].abs().sum()), 0.)
        self.assertEqual(int(low['h'].shape[-1]), 24)

    def test_prefix_and_dwell(self):
        model = self.model
        enc = model.encode(self.obs)
        x = torch.zeros(1, 22, 32)
        known = torch.zeros(1, 32)
        node = torch.tensor([10])
        known[:, 3] = 1
        x[0, 0, 3] = 1
        p, f = model.decode(enc, x, known, node)
        self.assertEqual(tuple(p.shape), (1, 6320))
        self.assertEqual(tuple(f.shape), (1, 22, WIDTH))
        norm = p / scales()
        self.assertTrue((p > -1e-6).all())
        self.assertTrue((p[0, :704].view(22, 32)[1:, 3] == 0).all())
        self.assertTrue((p[0, 3296:4000].view(22, 32)[1:, 3] > 0).all())
        torch.testing.assert_close(f[0, :, :32], norm[0, 3296:4000].view(22, 32))
        torch.testing.assert_close(f[0, :, 32:136], norm[0, 4000:6288].view(22, 104))
        x[0, 1, 30] = 1
        q, g = model.decode(enc, x, known, node)
        self.assertTrue(torch.equal(p, q))
        self.assertTrue(torch.equal(f, g))
        known[0, 30] = 1
        q, g = model.decode(enc, x, known, node)
        self.assertFalse(torch.equal(f, g))
        self.assertFalse(torch.equal(p[:, 704:2992], q[:, 704:2992]))
        self.assertFalse(torch.equal(g[:, 0, 32:136], f[:, 0, 32:136]))

    def test_j_only_hides_partial_layout(self):
        enc = self.model.encode(batch(pack(*self.boundary, variant="J")))
        x = torch.zeros(1, 22, 32)
        y = x.clone()
        y[0, 1, 2] = 1
        known = torch.zeros(1, 32)
        known[:, :4] = 1
        node = torch.tensor([5])
        self.assertTrue(torch.equal(self.model.decode(enc, x, known, node)[1],
                                    self.model.decode(enc, y, known, node)[1]))
        known.fill_(1)
        self.assertFalse(torch.equal(self.model.decode(enc, x, known, node)[0],
                                     self.model.decode(enc, y, known, node)[0]))

    def test_full_shared_backprop(self):
        model = self.model
        enc = model.encode(self.obs)
        dup = {k: v.index_select(0, torch.tensor([0, 0])) for k, v in enc.items()}
        x = torch.ones(2, 22, 32)
        known = torch.ones(2, 32)
        known[0, 4:] = 0
        p, f = model.decode(dup, x, known, torch.tensor([4, 0]))
        (p / scales()).square().mean().backward()
        for name, par in model.named_parameters():
            self.assertIsNotNone(par.grad, name)
            self.assertTrue(torch.isfinite(par.grad).all(), name)
        critic = Critic()
        values = critic(self.obs)
        self.assertEqual(tuple(values.shape), (1,))
        values.sum().backward()
        self.assertTrue(all(p.grad is not None for p in critic.parameters()))


if __name__ == '__main__':
    unittest.main()
