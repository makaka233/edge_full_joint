import unittest
import numpy as np
import torch

from agents.policy178 import Policy,SIGMA
from training.run178 import returns
from training.flow178 import World,engine


class TestPolicy(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        torch.manual_seed(178071)
        with World(engine(),178071,2) as env:
            cls.s=env.observe()

    def test_stochastic_path_density_and_replay(self):
        policy=Policy()
        a=policy.draw(self.s,31)
        b=policy.draw(self.s,31,sign=-1)
        np.testing.assert_allclose(a['dz'],-b['dz'],atol=1.e-9)
        self.assertTrue(np.all(a['x'].sum(1)>0))
        self.assertEqual(a['actions'][-1],704)
        self.assertEqual(len(a['actions']),a['x'].sum()+1)
        self.assertTrue((a['logp']<1e-8).all())
        np.testing.assert_array_equal(policy.draw(self.s,300,record=a)['logp'],a['logp'])
        # Validate both the full latent density and the categorical score
        # analytically accumulated in Policy.draw, holding the realized path fixed.
        p=policy.score(self.s,None,a)
        p.backward()
        for parameter,idx in [(policy.base,(3,)),(policy.individual,(0,9)),
                              (policy.job[-1].weight,(0,0)),(policy.position[-1].weight,(0,4))]:
            eps=.003
            scores=[]
            with torch.no_grad():
                start=float(parameter[idx])
                for sign in (1,-1):
                    parameter[idx]=start+eps*sign
                    r=policy.draw(self.s,31,record=a)
                    scores.append(r['logz']+r['logp'].sum())
                parameter[idx]=start
            self.assertAlmostEqual(float(parameter.grad[idx]),(scores[0]-scores[1])/(2*eps),delta=.002)

    def test_undiscounted_trajectory_excludes_both_correlated_members(self):
        costs=np.array([[10.,1.],[20.,2.],[30.,3.],[40.,4.]])
        tr=[[dict(y=dict(dwell=np.array([v]),cost=v)) for v in row] for row in costs]
        g,adv=returns(tr)
        np.testing.assert_allclose(g[:,:,0],[[11.,1.],[22.,2.],[33.,3.],[44.,4.]])
        np.testing.assert_allclose(adv[0,:,0]*1e8,[-27.5,-2.5])

    def test_no_external_choice_or_fixed_count(self):
        p=Policy()
        paths=[p.draw(self.s,i) for i in range(6)]
        self.assertGreater(len({a['x'].sum() for a in paths}),1)
        for a in paths:
            x=a['x']
            self.assertTrue(np.all((x.T@self.s['stages'][:,6:])<=self.s['nodes'][:,1:]))
            np.testing.assert_array_equal(np.sort(a['actions'][:-1]),np.flatnonzero(x))
