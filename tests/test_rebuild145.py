import unittest

import numpy as np

from training import placement_headroom as h


class HeadroomTests(unittest.TestCase):
    def test_equal_start(self):
        rng = np.random.default_rng(145)
        phi = rng.normal(size=(40,32))
        phi[0] = 0
        w = rng.normal(size=32)
        new = h.extended(phi)
        self.assertEqual(new.shape,(40,96))
        np.testing.assert_array_equal(new[0],0.)
        np.testing.assert_allclose(new@np.pad(w,(0,64)),phi@w,rtol=1e-12,atol=1e-12)

    def test_gradient_decomposition(self):
        rng = np.random.default_rng(8)
        ids = np.array([0,1,3,4,6,7,1])
        starts = np.arange(0,14,2)
        phi = h.extended(rng.normal(size=(14,32)))
        logit = rng.normal(size=14)
        p = h.direct.probabilities(logit,starts)
        tape = [(ids,np.full(7,2),logit,phi,np.arange(7)%2,p)]
        rows = [dict(f=False,n=100,area=30+i) for i in range(8)]
        per = h.gradients(tape,rows)
        r = np.array([h.joint.reward(row) for row in rows])
        adv = (r-r.reshape(2,4).mean(1).repeat(4))*4/3
        g,_ = h.direct.direction(phi,starts,p,starts+np.arange(7)%2,ids,adv)
        np.testing.assert_allclose(g,per.mean(0),atol=1e-12)

    def test_budget(self):
        self.assertEqual(len(set(h.TRAIN+h.TEST)),256)
        self.assertEqual(2*2*48,192)
        self.assertEqual(16+192*16+64*(4+2*(16+2+3+4+1+3)),7056)
        self.assertEqual(len(h.ORDER),112)
