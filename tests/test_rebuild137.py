import unittest
from types import SimpleNamespace as NS

import numpy as np
import torch

from training.placement_terminal import alternatives, choices, validate_pair
from report_rebuild137 import pool, by_scene, rank, mix, leave_rank


class TerminalChoice(unittest.TestCase):
    def test_exchange_integrity(self):
        b = np.eye(22,32,dtype=np.uint8)
        caps = np.tile([40,640],(32,1))
        xs = alternatives(b,caps,137)
        self.assertEqual(len(set(x.tobytes() for x in xs)),4)
        for x in xs:
            delta = validate_pair(b,x,caps)
            np.testing.assert_array_equal(-delta,validate_pair(x,b,caps))
            self.assertEqual(np.abs(delta).sum(),4)
            self.assertEqual((delta*np.arange(32)).sum(),0)
        bad = xs[0].copy()
        bad[0,:] = 0
        with self.assertRaises(AssertionError):
            validate_pair(b,bad,caps)

    def test_exact_gradient_and_reversal(self):
        scores = torch.tensor([-.8,.3,2.0],dtype=torch.double,requires_grad=True)
        delta = torch.tensor([-.1,.09,0.],dtype=torch.double)
        p = scores.sigmoid()
        for signal in (delta,delta.sign()):
            gain = (p-.5)*signal
            torch.testing.assert_close(gain,((-scores).sigmoid()-.5)*(-signal))
            g, = torch.autograd.grad(gain.sum(),scores,retain_graph=True)
            torch.testing.assert_close(g,signal*p*(1-p))

    def test_pair_directions(self):
        r,u = choices(137791001)
        self.assertTrue(((u>=0)&(u<1)).all())
        np.testing.assert_array_equal(u,choices(137791001)[1])
        per_epoch = np.stack([r^(e%2) for e in range(4)])
        np.testing.assert_array_equal(per_epoch.sum(0),[2]*4)

    def setUp(self):
        ms = np.array([[[100,200],[300,200]],[[200,100],[800,900]]],float)
        n = np.array([[[2,2],[3,3]],[[10,10],[7,7]]])
        self.t = NS(n=n,area=ms*n,done=n,delay=ms*n,gap=ms[...,0]-ms[...,1])
        self.mask = np.ones((2,2),bool)

    def test_weighted_difference(self):
        p = np.where(self.t.gap>0,.8,.3)
        d = by_scene(self.t,p,.5,self.mask)
        self.assertAlmostEqual(d.gain,(9*20+13*30)/22)
        self.assertEqual(d.wins,"2/0/0")
        self.assertAlmostEqual(d.gain,pool(self.t,.5,self.mask)[1]-pool(self.t,p,self.mask)[1])
        np.testing.assert_array_equal(mix(self.t.n,0.),self.t.n[...,0])
        self.assertAlmostEqual(d.lo,(10*30+7*20)/17)
        self.assertAlmostEqual(d.hi,(2*20+3*30)/5)

    def test_orientation_and_ties(self):
        z = np.sign(self.t.gap)[...,None]*np.array([1.,1.])
        p = np.where(z>0,.7,.3)
        r = NS(z=z,p=p,expected=p.mean(-1))
        out = rank(self.t,r,self.mask)
        self.assertEqual(out[:7],[4,2,4,4,0,4,100.])
        np.testing.assert_allclose(leave_rank(self.t,r,self.mask),[100,100,70,70])
        r.z[:] = 0.
        r.p[:] = .5
        self.assertEqual(rank(self.t,r,self.mask)[4:10],[8,0,0,0,50,50])


if __name__=="__main__":
    unittest.main()
