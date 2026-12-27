import itertools
import unittest

import numpy as np
import torch

from agents.actor177 import Actor177
from training.learn177 import coefficients
from training.bridge177 import Stream, build


class TestCredit(unittest.TestCase):
    def test_fork_expectation_matches_true_gradient(self):
        # Exact enumeration of a nonlinear, 2-step, 2-choice problem.
        # The intentionally wrong model may even reverse the true ordering.
        theta = np.array([.7,.2,.8])
        choices = []
        for i,j in itertools.product([0,1],repeat=2):
            p,q = theta[0],theta[1+i]
            prob = (p if i else 1-p)*(q if j else 1-q)
            z = np.zeros((2,3))
            z[0,0], z[1,1+i] = i-p, j-q
            choices.append((i,j,prob,z,3.*i-j-8*i*j,11*j-4*i+2*i*j))
        target = sum(p*z.sum(0)*g for _,_,p,z,g,_ in choices)
        for k in [0,1]:
            actual = np.zeros(3)
            for real,root,branch in itertools.product(choices,repeat=3):
                if k and root[0]!=branch[0]:
                    continue
                p = real[2]*root[2]*branch[2]
                if k:
                    p /= (theta[0] if branch[0] else 1-theta[0])
                weights = coefficients(real[4]-.71,[t[5] for t in (real,root,branch)],[k],-.43)
                z = np.stack([t[3] for t in (real,root,branch)])
                actual += p*(weights[:,:2,None]*z).sum((0,1))
            np.testing.assert_allclose(actual,target,atol=1e-12,rtol=0)

    def test_replay_and_shared_prefix(self):
        torch.set_num_threads(2)
        torch.manual_seed(177077)
        actor = Actor177()
        with Stream(build(),177077,2) as e:
            s = e.observe()
        with torch.no_grad():
            a = actor.path(s,410)
            b = actor.path(s,410,record=a)
            np.testing.assert_array_equal(a['lp'],b['lp'])
            self.assertTrue(np.all(a['x'].sum(-1)>=1))
            for j,k in enumerate(a['forks'],1):
                np.testing.assert_array_equal(a['ids'][j,:k],a['ids'][j+4,:k])
                np.testing.assert_array_equal(a['lp'][j,:k],a['lp'][j+4,:k])
            self.assertTrue(np.all(a['x'].transpose(0,2,1)@s['stages'][:,6:8]<=s['nodes'][:,1:]))
            self.assertTrue(torch.isfinite(a['lp']).all())
