import itertools
import unittest

import numpy as np
import torch

from training.placement_joint import TRAIN, TEST, draws, log_action, proposal
from training.placement_pairs import pair_space


class JointTests(unittest.TestCase):
    def test_exclusion_uniform_and_noop(self):
        x = np.zeros((22,32),np.uint8)
        x[:,2] = 1
        x[0,0] = x[1,1] = x[2,0] = 1
        caps = np.full((32,2),100000)
        ids,opts,n = pair_space(x,caps,0,1)
        self.assertEqual(n,8)
        found = []
        for i in range(n-1):
            count,y = proposal(x,caps,(0,1),(i+.5)/(n-1))
            self.assertEqual(count,n)
            self.assertFalse(np.array_equal(x,y))
            found.append(tuple(y[ids,0]))
        self.assertEqual(set(found)|{tuple(x[ids,0])},set(map(tuple,opts)))
        count,y = proposal(x,caps,(3,4),.5)
        self.assertEqual(count,1)
        self.assertTrue(np.array_equal(x,y))

    def test_path_derivative(self):
        # Two decisions. Second probability depends on the outcome of the first.
        z = torch.tensor([.1,.7,-.4],requires_grad=True,dtype=torch.double)
        r = torch.tensor([.2,.9,0.,.8],dtype=z.dtype)
        p = z.sigmoid()
        paths = []
        for a,b in itertools.product(range(2),repeat=2):
            paths.append(log_action(p[[0,1+a]],torch.tensor([bool(a),bool(b)])).sum())
        lp = torch.stack(paths)
        prob = lp.exp()
        self.assertAlmostEqual(float(prob.sum().detach()),1.)
        g, = torch.autograd.grad((prob*r).sum(),z,retain_graph=True)
        estimate = sum(prob[i].detach()*prob[j].detach()*(r[i]-r[j])*(lp[i]-lp[j])/2
                       for i,j in itertools.product(range(4),repeat=2))
        h, = torch.autograd.grad(estimate,z)
        torch.testing.assert_close(g,h,rtol=0,atol=1e-14)

    def test_controls(self):
        self.assertEqual(len(set(TRAIN+TEST)),448)
        a,u = draws(TRAIN[0],0)
        b,v = draws(TRAIN[0],1)
        self.assertFalse(np.array_equal(u,v))
        self.assertNotEqual(a,b)
        self.assertEqual(len(set(a)),80)
        for i in range(0,80,16):
            self.assertEqual(sorted(sum(a[i:i+16],())),list(range(32)))
        self.assertEqual(draws(TRAIN[0],0)[0],a)
        np.testing.assert_array_equal(draws(TRAIN[0],0)[1],u)


if __name__=="__main__":
    unittest.main()
