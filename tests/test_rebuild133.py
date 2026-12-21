import unittest
from types import SimpleNamespace
import numpy as np
import torch
from training.placement_dimension import projection, chain_order
if __package__:
    from .report_rebuild133 import changed, votes
    from .test_rebuild132 import item
else:
    from report_rebuild133 import changed, votes
    from test_rebuild132 import item


class Dimension(unittest.TestCase):
    def setUp(self):
        self.mask = torch.ones(22,32,dtype=torch.bool)
        self.r = torch.arange(22,dtype=torch.double)[:,None]-10.5
        self.c = torch.arange(32,dtype=torch.double)[None,:]-15.5

    def test_sum_and_product(self):
        y = self.r+self.c
        x = torch.stack((y+self.r*self.c,y))
        add,log = projection(x,self.mask,2,"add")
        rank,_ = projection(x,self.mask,2,"rank1")
        torch.testing.assert_close(add,torch.stack((y,y)))
        torch.testing.assert_close(rank,x)
        self.assertAlmostEqual(log[3],log[4],places=7)

    def test_masked_children(self):
        a = self.mask
        a[:10,:8] = False
        b = (self.r+self.c).expand(2,22,32).clone()
        b[:,~a] = -1e4
        z,log = projection(b,a,8,"add")
        self.assertLess(log[3],1e-13)
        torch.testing.assert_close(z[:,:,::4],b.reshape(2,22,8,4).mean(3))
        self.assertEqual(log[1],22*8-10*2)

    def test_first_layer_rank(self):
        x = torch.from_numpy(np.random.default_rng(3).normal(size=(2,22,32)))
        z,_ = projection(x,self.mask,32,"rank1")
        torch.testing.assert_close(z[:,:,::16],x.reshape(2,22,2,16).mean(3))
        original,_ = projection(x,self.mask,32,"E")
        self.assertIs(x,original)

    def test_dependency_rewire(self):
        sizes = [2]+[3]*6+[2]
        g = SimpleNamespace(tag=torch.arange(8).repeat_interleave(torch.tensor(sizes)),
                            first=torch.tensor([j==0 for k in sizes for j in range(k)]),
                            last=torch.tensor([j==k-1 for k in sizes for j in range(k)]))
        p = chain_order(g)
        np.testing.assert_array_equal(p[np.argsort(p)],np.arange(22))
        self.assertFalse((g.tag[p][:-1][~g.last[:-1]]==g.tag[p][1:][~g.last[:-1]]).any())

    def test_scene_aggregation(self):
        i = 133791001
        pairs = [(item(i,2),item(i,1)),(item(i,2),item(i,4)),(item(i+1,1),item(i+1,1))]
        self.assertEqual(votes(pairs),"0/1/1")
        x,y = item(i,1),item(i,1)
        x["steps"][0]["packed"] = "40"+"ff"*87
        y["steps"][0]["packed"] = "80"+"ff"*87
        self.assertEqual(changed([x],[y]),[1,0,2.,0.,2])
