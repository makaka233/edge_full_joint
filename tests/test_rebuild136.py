import unittest

import numpy as np
import torch

from training.placement_credit import (paths, replay, validate_math, multiplier, alternatives, margin,
                                       distribution, schedule, NEED, unpack)


class PairCredit(unittest.TestCase):
    def setUp(self):
        self.b = np.eye(22,32,dtype=np.uint8)
        self.caps = np.tile([40,640],(32,1))
        self.s = np.random.default_rng(777).normal(size=(22,32))*.3

    def test_exclusion_weight(self):
        self.assertLess(validate_math(),1e-12)
        self.assertAlmostEqual(multiplier(dict(focus=[1,2,10,0,.2,.8])),40.)
        self.assertEqual(multiplier(dict(focus=None)),1.)

    def test_two_factor_choices(self):
        y = alternatives(self.b,self.caps,71)[0]
        np.testing.assert_array_equal(y.T@NEED,self.b.T@NEED)
        self.assertEqual((y!=self.b).sum(),4)
        self.assertAlmostEqual(margin(self.s.mean(0),self.b,y),0.)
        self.assertNotAlmostEqual(margin(self.s,self.b,y),0.)

    def test_counterfactual(self):
        a,b = paths(self.b,self.caps,self.s,634,0,True)
        t,j,n,k,p,mass = a["focus"]
        self.assertGreater(n,0)
        self.assertEqual(a["trace"][:t],b["trace"][:t])
        plan = schedule(634,0)[:5]
        u,v = plan[t][j]
        s = torch.from_numpy(self.s).requires_grad_()
        l1,e1 = replay(self.b,self.caps,s,plan,a)
        l2,e2 = replay(self.b,self.caps,s,plan,b)
        self.assertLess(max(e1,e2),1e-9)
        grad = torch.autograd.grad(l1-l2,s)[0].numpy()
        expected = unpack(a["trace"][t]).astype(int)-unpack(b["trace"][t])
        np.testing.assert_allclose(grad,expected,atol=1e-10)
        self.assertEqual(np.where((expected!=0).any(0))[0].tolist(),[u,v])

    def test_no_free_pair(self):
        b = np.ones((22,32),np.uint8)
        a,y = paths(b,b.T@NEED,self.s,740,0,True)
        self.assertEqual(multiplier(a),0.)
        self.assertEqual(a["trace"],y["trace"])

    def test_normalizer(self):
        opts = np.asarray([[1,0],[0,1],[1,1]])
        p = distribution(opts,np.array([.5,.5]))
        self.assertAlmostEqual(p.sum(),1.)
        self.assertAlmostEqual(p[0],p[1])
        self.assertGreater(p[2],p[0])
