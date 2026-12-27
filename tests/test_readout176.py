"""Policy tests use synthetic values only. No deployment acceptance from them."""
import unittest
import torch
from agents.rank176 import ResourceReadout,Select
from agents.loads176 import WIDTH
from training.learn176 import ExposureValue


class ReadoutTests(unittest.TestCase):
    def setUp(self):
        self.addCleanup(torch.set_rng_state,torch.get_rng_state())
        self.addCleanup(torch.set_num_threads,torch.get_num_threads())
        torch.manual_seed(17612)
        torch.set_num_threads(1)

    def test_remaining_horizon(self):
        model=ExposureValue()
        model.calibrate(torch.tensor([.2,13.,.7,23.]))
        state={k:torch.rand(2,*s) for k,s in dict(carry=(22,136,4),residual=(168,),
               h=(32,8,24),nodes=(32,3),links=(104,3),previous=(22,32),feedback=(3296,)).items()}
        state["t"]=torch.tensor([0.,167.])
        immediate,future=model.parts(state)
        self.assertEqual(float(future[1].detach()),0.)
        self.assertGreater(float(future[0].detach()),0.)
        value=model(state)
        torch.testing.assert_close(value[1],immediate[1])
        value[1].backward()
        self.assertEqual(float(model.body[-1].weight.grad[1].norm()),0.)

    def test_slices_and_overflow(self):
        m=ResourceReadout(WIDTH)
        y=torch.tensor([0.,.4,50.,2.e5,2.e8,1.e10,2.e10],dtype=torch.float64)
        levels=m.edges.double()
        width=torch.diff(levels,prepend=levels.new_zeros(1))
        parts=((y[:,None]-levels+width)/width).clamp(0.,1.)
        torch.testing.assert_close(parts@width+(y-levels[-1]).relu(),y)
        grid=torch.rand(2,22,136)*500.
        grid[0,2,0]=1.e8
        x=torch.rand(2,136,WIDTH)
        target=torch.rand(2,136)*1.e6
        target[1,15]=2.e10
        obj=m.objective(x,grid,target)
        obj.backward()
        self.assertTrue(torch.isfinite(obj))
        self.assertTrue(all(torch.isfinite(p.grad).all() for p in m.parameters()))

    def test_resource_and_selector_are_row_separable(self):
        m=ResourceReadout(WIDTH)
        select=Select()
        feats=torch.rand(4,136,WIDTH)
        grid=torch.rand(4,22,136)*1.e3
        x=torch.randint(2,(4,22,32)).float()
        pending=torch.rand(4,136)
        def scores():
            cost=m(feats,grid)[0]
            return select(x,cost,pending,torch.ones(4),torch.zeros(4))
        a=scores()
        feats[2].mul_(2.)
        x[2].zero_()
        grid[2].mul_(1.e4)
        b=scores()
        torch.testing.assert_close(a[[0,1,3]],b[[0,1,3]],rtol=0,atol=0)
        self.assertLess(float(b[2].detach()),float(a[2].detach()))


if __name__=="__main__":
    unittest.main()
