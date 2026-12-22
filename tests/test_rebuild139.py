import unittest
from types import SimpleNamespace as NS

import numpy as np
import torch
from training.placement_flow_net import FlowNet, probability, losses
from training.placement_flow_fit import batch
from training.placement_flow import TRAIN,TEST,prev


class FlowTests(unittest.TestCase):
    def test_split(self):
        self.assertEqual(len(set(TRAIN+TEST)),864)
        self.assertTrue(all(prev.stream(s,i) not in TEST for s in prev.REPLAY for i in range(4)))

    def test_direction_and_gradient(self):
        s = torch.tensor([[4.,4.],[2.,1.],[1.,2.]],requires_grad=True)
        _,p = probability(s)
        torch.testing.assert_close(p[1]+p[2],torch.ones_like(p[1]))
        g, = torch.autograd.grad(p.sum(),s)
        self.assertEqual(g[0].tolist(),[-.25,.25])

    def test_masks_conservation_aggregation_and_gradients(self):
        stages = [(j,k) for j in range(8) for k in range(2+(0<j<7))]
        links = np.zeros((104,3))
        links[:,2] = 1000
        path = np.zeros((32,32,104))
        path[:,:,0] = 1
        net = FlowNet(NS(stages=np.array(stages),links=links),path,12401)
        x = torch.zeros(1,2,22,32,dtype=torch.bool)
        x[:,:,:,0] = True
        x[:,1,0,1] = True
        x[:,1,3:5,2] = True
        cpu = torch.full((1,32),20.)
        work = torch.ones(1,22,2)
        work[:,:,1] = .1
        pred = batch(net,x,cpu,work)
        score,rate,load,frac,extra = pred
        self.assertFalse(score.any())
        self.assertFalse(rate[~x].any())
        torch.testing.assert_close(rate.sum(-1),torch.full_like(rate[:,:,:,0],.48*32))
        torch.testing.assert_close(load[:,:,:32],rate.sum(2)/20)
        torch.testing.assert_close(load[:,:,32],torch.full_like(load[:,:,32],.48*32*22*.01))
        self.assertFalse(load[:,:,33:].any())
        self.assertTrue(((frac>=0)&(frac<=1)&(extra>=0)).all())
        y = [torch.zeros_like(v) for v in pred]
        y[0][0,1] = 1
        sum(losses(pred,y)).backward()
        for p in net.parameters():
            self.assertTrue(torch.isfinite(p.grad).all())
        for layer in [net.edge,net.attn,net.head]:
            self.assertGreater(float(layer.weight.grad.abs().sum()),0)


if __name__=="__main__":
    unittest.main()
