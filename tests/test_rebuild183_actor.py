"""REBUILD183 raw observations, joint score, nonanticipation and legal actions."""
import unittest

import numpy as np
import torch

from agents.policy183 import Actor, Reach
from training.flow183 import engine, World


class PolicyTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        torch.manual_seed(183070)
        cls.dll = engine()

    def test_paths(self):
        for kind in ['graph','pair','blind']:
            net = Actor(kind)
            with World(self.dll, 183083, 3) as w:
                prev = None
                for t in range(3):
                    s = w.observe()
                    a = net.draw(s, 105+t, prev)
                    hidden = {k:v for k,v in s.items() if k!='factor'}
                    twin = net.draw(hidden, 105+t, prev)
                    for k in ['x','logp','actions']:
                        np.testing.assert_array_equal(a[k],twin[k])
                    l = net.score(s, prev, a)
                    np.testing.assert_allclose(l.detach().numpy(),a['logp'],rtol=0,atol=1.e-9)
                    x = np.zeros_like(a['x'])
                    mask = Reach(s['stages'],s['nodes'])
                    for k,i in enumerate(a['actions'][:-1]):
                        self.assertTrue(mask.allowed(x).flat[i])
                        x.flat[i]=1
                    self.assertTrue(x.any(1).all())
                    np.testing.assert_array_equal(x,a['x'])
                    prev = w.step(x)
                self.assertEqual(prev['arrived'],prev['completed'])

    def test_derivatives(self):
        net = Actor('graph')
        with World(self.dll,183085,2) as w:
            s = w.observe()
            y = w.step(net.draw(s,135)['x'])
            s = w.observe()
            a = net.draw(s,137,y)
            net.score(s,y,a).sum().backward()
            # Differentiate the actual sequential sampler on a held trajectory.
            for name,p in net.named_parameters():
                self.assertIsNotNone(p.grad,name)
                idx = np.unravel_index(int(p.grad.abs().argmax()),tuple(p.shape))
                v = float(p.detach()[idx])
                val = []
                with torch.no_grad():
                    for delta in [0.001,-0.001]:
                        p[idx] = v+delta
                        val.append(float(net.draw(s,137,y,record=a)['logp'].sum()))
                    p[idx] = v
                fd = (val[0]-val[1])/.002
                g = float(p.grad[idx])
                self.assertAlmostEqual(fd,g,delta=.001+abs(g)*.002,msg=name)

    def test_variation(self):
        with World(self.dll,183087,1) as w:
            s=w.observe()
            net=Actor('graph')
            samples=[net.draw(s,95,sign=sign,categorical_seed=k) for sign,k in
                     [(1,10),(-1,10),(1,11),(-1,12)]]
            self.assertEqual(len({a['x'].tobytes() for a in samples}),4)
            self.assertTrue(all(np.isfinite(a['logp']).all() for a in samples))


if __name__=='__main__':
    unittest.main()
