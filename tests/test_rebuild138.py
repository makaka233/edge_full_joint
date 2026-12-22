import unittest
from types import SimpleNamespace

import numpy as np
import torch

from training.placement_readout import pair_prob,position_scores
from training.placement_visibility import REPLAY,FRESH,stream
from report_rebuild138_physics import observability,contributions
from report_rebuild138_archive import forest
from report_rebuild138 import reference_effect,paired_actions


class VisibilityTests(unittest.TestCase):
    def test_reference_effect_is_separate_from_position(self):
        p = np.array([[[.7,.3],[.6,.6]]])
        t = SimpleNamespace(u=np.array([[.6,.9]]),full=np.array([[True,True]]),
                            bad=np.array([[[1,0],[0,0]]]),gap=np.array([[10.,-2.]]))
        a = SimpleNamespace(p=p,z=np.log(p/(1-p)),expected=p.mean(-1),draw=np.array([[1,0]]))
        self.assertEqual(reference_effect(a)[:4],[2,0,1,1])
        self.assertEqual(paired_actions(t,a),[1,1,1,50.])

    def test_separation(self):
        values = [stream(s,i) for s in REPLAY for i in range(4)]+FRESH
        self.assertEqual(len(set(values)),len(values))
        self.assertEqual([stream(s,0) for s in REPLAY],REPLAY)
        self.assertTrue(all(s not in REPLAY for s in FRESH))

    def test_fixed_vs_per_flow(self):
        # One pair per scene. The A-B gaps are +1, +1, +1 and -5.
        a = np.array([[[3.,2.],[3.,2.],[3.,2.],[3.,8.]]])
        result = observability(a,np.ones((1,4)))[0]
        self.assertEqual(result[1:6],[1,1,0,75.,0.])
        self.assertEqual([float(x) for x in result[6:]],[1.,.25,.75,-1.])

    def test_constancy_under_different_counts(self):
        a = np.array([[[4.,3.],[3.,2.],[3.,2.],[5.,2.]]])
        result = observability(a,np.array([[2.,2.,2.,4.]]))[0]
        self.assertEqual(result[2:6],[0,0,100.,100.])
        self.assertEqual([float(x) for x in result[6:]],[.9,.9,0.,.9])

    def test_additivity_of_residence(self):
        busy = np.zeros((2,136))
        busy[:,0] = [4.,2.]
        busy[:,32] = [1.,2.]
        stay = busy.copy()
        stay[0,0] += 3.
        stay[1,32] += 5.
        r = dict(busy=busy,residence=stay,radio=np.array([2.,2.]))
        np.testing.assert_array_equal(contributions(r,1,1000),[2.,3.,-1.,-5.,0.])

    def test_ranking_forest(self):
        self.assertFalse(forest([(1,2),(2,1)]))
        self.assertFalse(forest([(3,2),(2,4),(3,4)]))
        self.assertTrue(forest([(1,2),(2,3),(1,4),(5,6)]))

    def test_nonadditive_position_information(self):
        delta = torch.tensor([[-1.,1.],[1.,-1.]],dtype=torch.double)
        z = delta[:,:,None]
        self.assertTrue(torch.equal(z.mean(1),z.mean(0)))
        self.assertFalse(z.mean(1).any())
        s = position_scores(z,lambda v:v)
        self.assertGreater((s*delta).sum().item(),0.)

    def test_probability_symmetry(self):
        z = torch.tensor([-7.,-1.,0.,1.,7.],dtype=torch.double,requires_grad=True)
        torch.testing.assert_close(pair_prob(z)+pair_prob(-z),torch.ones_like(z))
        g, = torch.autograd.grad(pair_prob(z).sum(),z)
        self.assertAlmostEqual(g[2].item(),.25)


if __name__=="__main__":
    unittest.main()
