"""Synthetic tests of panel E. No historical rollout or parameter inputs."""
import unittest

import numpy as np
import torch

from agents.credit179 import features
from training.credit_study179 import (KINDS, Calibration, conditional_action, free_prefix, heldout_direction,
    historical_records, local_gradients, matched_model, query_index, stats)
from training.learn179 import Trial, vector
try:
    from tests.test_learn179 import fake_tracks, state
except ImportError:  # python -m unittest discover -s tests
    from test_learn179 import fake_tracks, state


class CreditStudyTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def test_exact_iid_pairs_share_future(self):
        # Include equal-choice pairs and a nonlinear suffix effect.
        theta = torch.tensor([.7,-.3,.1],dtype=torch.float64,requires_grad=True)
        prob = torch.softmax(theta,dim=0)
        costs = theta.new_tensor([[3.,7.,-1.],[-2.,4.,9.]])
        true, = torch.autograd.grad(prob@costs.mean(0),theta)
        prob = prob.detach()
        draws = torch.cartesian_prod(torch.arange(2),torch.arange(3),torch.arange(3))
        choices = draws[:,1:]
        weights = prob[choices].prod(1)*.5
        score = torch.eye(3,dtype=torch.float64)[choices]-prob
        y = costs[draws[:,0:1],choices] - 1.75
        gs = local_gradients(score,y,dict(G=0.,S=2.,P=-1.))
        for x in gs.values():
            torch.testing.assert_close(weights@x,true)
        self.assertTrue((gs['reference'][choices[:,0]==choices[:,1]]==0).all())

    def test_independence_and_unresolved_signal(self):
        a = torch.tensor([[3.,-1.],[-3.,1.],[1.,-.5],[-1.,.5]],dtype=torch.float64)
        b = a.roll(1,0)
        row = stats(a,b)
        products = [float(x@y) for i,x in enumerate(a) for j,y in enumerate(b) if i!=j]
        self.assertAlmostEqual(row['cross_dot'],np.mean(products))
        self.assertLess(row['signal_sq_unbiased'],0)
        self.assertIsNone(row['snr'])
        self.assertIsNone(stats(a*0,b)['independent_cosines'][0])

    def test_other_pairs_choose_lower_cost_even_when_inconsistent_with_severity(self):
        gradients = torch.tensor([[1.],[-1.]])
        scores = torch.tensor([[[1.],[0.]],[[1.],[0.]]])
        costs = torch.tensor([[1.,2.],[3.,2.]])
        severe = np.array([[True,False],[False,False]])
        row = heldout_direction(gradients,scores,costs,severe)
        self.assertEqual(row['all']['favor'],2)
        self.assertEqual(row['asymmetric_severe']['favor'],1)

    def test_prefix_clamp_is_causal(self):
        p = Trial(179089,'P')
        s = state()
        for kind in KINDS:
            for seed in range(48):
                origin = p.net.draw(s,seed)
                path = p.net.replay(s,None,origin)
                k = free_prefix(path,kind)
                if k is not None:
                    break
            self.assertIsNotNone(k)
            data = features(path,2,2)
            q = query_index(kind,k,len(origin['actions'])-1)
            support = torch.isfinite(path[kind][k]).nonzero().flatten()
            for v in (int(support[0]),int(support[-1])):
                alt = conditional_action(p.net,s,None,origin,kind,k,v,207)
                other = p.net.replay(s,None,alt)
                q2 = query_index(kind,k,len(alt['actions'])-1)
                data2 = features(other,2,2)
                torch.testing.assert_close(path[kind][k],other[kind][k],atol=1.e-10,rtol=0)
                torch.testing.assert_close(data.query[q],data2.query[q2])
                torch.testing.assert_close(p.credit.totals(data)[q],p.credit.totals(data2)[q2])

    def test_shadow_history_and_kl_match_without_actor_mutation(self):
        p, s = Trial(179093,'P'), Trial(179093,'S')
        before, shadow_before = vector(p.net), vector(s.credit)
        tracks = fake_tracks(p)
        for i,row in enumerate(tracks):
            row[0]['y']['boundary_pending'] = 20000 if i==0 else 12
        calibration = Calibration()
        _,error = historical_records(p,s,tracks,0,calibration)
        self.assertLess(error,1.e-7)
        report = calibration.report()['severe_future']['gaussian']
        self.assertEqual(report['P']['deployments'],1)
        self.assertEqual(report['P'],report['S'])
        est = p.estimate(tracks)
        model, info = matched_model(p,est)
        self.assertTrue(info['matched'])
        self.assertLessEqual(info['kl'],info['target'])
        self.assertTrue(torch.equal(vector(p.net),before))
        self.assertTrue(torch.equal(vector(s.credit),shadow_before))
        self.assertFalse(torch.equal(vector(model),before))


if __name__ == '__main__':
    unittest.main()
