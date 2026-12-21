import unittest
import numpy as np
import torch

from training.placement_pairs import (choices,example,component,schedule,pair_space,NEED,
                                      log_probability,redirect,check,PAIRS)


class PairStudy(unittest.TestCase):
    def test_disjoint_cover(self):
        plan = schedule(5,2)
        self.assertEqual(sorted(sum(plan,[])),PAIRS)
        self.assertEqual(len(plan),31)
        self.assertEqual(plan,schedule(5,2))

    def test_normalization(self):
        self.assertEqual(example(),[8,4])

    def test_equal_columns(self):
        x = np.zeros((22,2),np.uint8)
        x[0] = 1
        caps = x.T@NEED
        ids,opts,n = pair_space(x,caps,0,1)
        self.assertEqual((len(ids),opts.shape,n),(0,(1,0),1))
        s = torch.ones(22,2,dtype=torch.double,requires_grad=True)
        lp = log_probability(x,caps,0,1,x,s)
        self.assertEqual(lp.item(),0.)
        self.assertEqual(torch.autograd.grad(lp,s)[0].abs().sum().item(),0.)

    def test_hard_exchange(self):
        opts,n = choices((1,1),(16,18),(16,18))
        self.assertEqual(n,2)
        self.assertEqual(component(opts!=opts[0]),{0})
        self.assertEqual(component(np.array([[0,0],[0,1],[1,1]])),{0,2,3})

    def test_asymmetric_load(self):
        b = np.zeros((22,32),np.uint8)
        b[0,0] = b[9,1] = 1
        b[2,0] = 1
        b[1,0:2] = 1
        for i in range(22):
            if not b[i].any():
                b[i,i+2] = 1
        c = b.T@NEED
        ids,options,n = pair_space(b,c,0,1)
        self.assertEqual(n,2)
        for opt in options:
            x = b.copy()
            redirect(x,0,1,ids,opt)
            check(x,b,c)
            self.assertTrue(x[1,0] and x[1,1] and x[2,0])
