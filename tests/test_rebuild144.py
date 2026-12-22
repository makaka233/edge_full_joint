import itertools
import unittest
import numpy as np
from training.placement_direct import (options,NEED,TRAIN,DEV,TEST,probabilities,choose,
                                        direction,trust_step,RADIUS,policy_input,DIM)


class DirectTests(unittest.TestCase):
    def test_full_support(self):
        x = np.zeros((22,32),np.uint8)
        x[:,2] = 1
        x[:3,0] = 1
        x[2:6,1] = 1
        x[0,2] = 0
        caps = x.T@NEED+np.array([13,16])
        feasible = lambda v: (v.T@NEED<=caps).all() and v.any(1).all()
        for a in (0,1,2):
            vals = options(x,caps,a)
            expected = {x.tobytes()}
            for i in range(22):
                y = x.copy()
                y[i,a] ^= 1
                if feasible(y):
                    expected.add(y.tobytes())
            self.assertEqual({v.tobytes() for v in vals},expected)
            self.assertEqual(len(vals),len(expected))
        expected = set()
        idx = np.flatnonzero(x[:,0]+x[:,1]==1)
        for bits in itertools.product((0,1),repeat=len(idx)):
            y = x.copy()
            y[idx,0] = bits
            y[idx,1] = 1-y[idx,0]
            if feasible(y):
                expected.add(y.tobytes())
        vals = options(x,caps,(0,1))
        self.assertEqual(len(vals),len(expected))
        self.assertEqual({v.tobytes() for v in vals},expected)
        np.testing.assert_array_equal(options(x,caps,(3,4)),x[None])

    def test_segment_and_direction(self):
        rng = np.random.default_rng(44)
        starts = np.array([0,4,7])
        ids = np.array([0,1,0])
        base,phi = policy_input(rng.normal(size=(12,31)),starts,True)
        self.assertEqual(phi.shape,(12,DIM))
        np.testing.assert_array_equal(phi[starts],0.)
        p = probabilities(base,starts)
        picked = choose(p,starts,[.2,.3,.6])
        adv = np.array([1.,-1.])
        g,d = direction(phi,starts,p,picked,ids,adv)
        self.assertGreater(g@d,0)
        def objective(t):
            return adv[ids]@np.log(probabilities(base+phi@(t*d),starts)[picked])/len(adv)
        self.assertAlmostEqual(g@d,(objective(1e-6)-objective(-1e-6))/2e-6,places=6)
        delta = phi@d*100
        factor,kl = trust_step(starts,p,delta,len(adv))
        self.assertLess(factor,1)
        self.assertLessEqual(kl,RADIUS)
        new = probabilities(base+factor*delta,starts)
        self.assertAlmostEqual(kl,p@np.log(p/new)/len(adv))

    def test_scope(self):
        self.assertEqual(len(set(TRAIN+DEV+TEST)),528)
        self.assertEqual(29+96*64+8*128+16+128*12,8749)
