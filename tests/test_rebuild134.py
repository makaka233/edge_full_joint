import unittest
from itertools import combinations
import numpy as np
import torch
from training.placement_location import locate, subset, probability, project, weights
from agents.deployment.hierarchy import NEED


class LocationStudy(unittest.TestCase):
    def test_subset_normalization_and_gradient(self):
        for k in (1,2,3):
            u = torch.tensor([[.4,.7,-1.,.9]],dtype=torch.double,requires_grad=True)
            mask = np.array([[1,0,1,1]],bool)
            z = []
            for part in combinations([0,2,3],k):
                x = np.zeros((1,4),np.uint8)
                x[0,list(part)] = 1
                z.append(probability(u,mask,x))
            mass = torch.stack(z).exp().sum()
            self.assertAlmostEqual(mass.item(),1.)
            torch.testing.assert_close(torch.autograd.grad(mass,u)[0],torch.zeros_like(u))

    def test_fixed_size(self):
        chosen,lp = subset(np.zeros(7),3,np.random.default_rng(12))
        self.assertEqual(int(chosen.sum()),3)
        self.assertAlmostEqual(lp,-np.log(35))

    def test_nontrivial_reservations(self):
        x = np.eye(22,32,dtype=np.uint8)
        caps = x.T@NEED
        caps[-2:] = [24,256]
        rng = np.random.default_rng(135)
        order = rng.permutation(22)
        u = rng.normal(size=(22,32))
        y,lp,m = locate(x,caps,order,u,rng)
        self.assertTrue((y.T@NEED<=caps).all())
        np.testing.assert_array_equal(y.sum(1),x.sum(1))
        mask = locate(x,caps,order,None,actual=y)[2]
        np.testing.assert_array_equal(mask,m)
        self.assertAlmostEqual(lp,float(probability(torch.from_numpy(u),mask,y)))
        self.assertTrue((m.sum(1)==1).any())

    def test_interaction_rank(self):
        rng = np.random.default_rng(135)
        raw,q = map(torch.from_numpy,(rng.normal(size=(22,32)),rng.normal(size=22)))
        for arm,rank in (("node",0),("rank",1),("full",21)):
            s = project(raw,q,arm)
            self.assertEqual(int(torch.linalg.matrix_rank(s-s.mean(0),atol=1e-9)),rank)
            torch.testing.assert_close(project(raw+q[:,None],q,arm),s)

    def test_two_baselines(self):
        rows = [dict(f=i==1,n=100,area=a) for i,a in enumerate([100,0,300,300])]
        np.testing.assert_allclose(weights(rows,"full"),[.5,-.5,0.,0.])
        np.testing.assert_allclose(weights(rows,"cross"),[.25,-.25,0.,0.])
