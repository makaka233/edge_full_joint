import unittest
import numpy as np
import torch
from training.placement_acceptance import (TRAIN,TEST,DEV,REJECTED,ORDER,Acceptance,
    objective,inputs,fork,paired)


class AcceptanceTests(unittest.TestCase):
    def test_split_and_fork(self):
        self.assertEqual(len(set(TRAIN+TEST+DEV)),912)
        self.assertEqual(set(map(fork,TRAIN)),set(range(32)))
        self.assertEqual(len(set(REJECTED)),7)
        self.assertTrue(all(ORDER[j][0]=="count" for _,_,j in REJECTED))

    def test_baseline(self):
        n = 4
        feat = torch.rand(n,22,12)
        base = torch.tensor([-12.,0.,.05,12.],dtype=torch.double)
        z = inputs(feat,np.array([0,1,2,3]),np.array([9,3,0,7]),3,base,
                   torch.rand(n,2,136),torch.rand(n,2,22,32),torch.ones(n,32),
                   torch.rand(n,22,2))
        self.assertEqual(z.shape,(n,20))
        p = Acceptance(12401)(z,base)
        torch.testing.assert_close(p,base.sigmoid(),rtol=0,atol=0)

    def test_branch_sign_and_unbiased_scale(self):
        # For either first sample the forced other path gives the same derivative.
        for accepted in (True,False):
            z = torch.tensor(1.4,dtype=torch.double,requires_grad=True)
            p = z.sigmoid().expand(2)
            gap = torch.tensor([.25,-.25],dtype=torch.double)*(1 if accepted else -1)
            actions = torch.tensor([accepted,not accepted])
            total = sum(objective(p,actions,torch.arange(2),7,torch.tensor([k]),gap)
                        for k in range(32))/32
            total.backward()
            self.assertAlmostEqual(z.grad.item(),-.25*p[0].item()*(1-p[0].item()))

    def test_whole_sign(self):
        z = torch.tensor(0.,dtype=torch.double,requires_grad=True)
        loss = objective(z.sigmoid().expand(2),torch.tensor([True,False]),torch.arange(2),
                         2,None,torch.tensor([.25,-.25]))
        loss.backward()
        self.assertAlmostEqual(z.grad.item(),-.125)

    def test_no_action(self):
        a = dict(rep=2,invert=-1,steps=[[1,0],[1,0]],layers=["a"])
        self.assertFalse(paired(a,dict(a,invert=0),0))
        with self.assertRaises(AssertionError):
            paired(a,dict(a,invert=0,layers=["b"]),0)
