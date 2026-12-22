import unittest
import numpy as np
import torch
from training.placement_proposal import Proposal,features,support,draw,TRAIN,DEV,TEST,q,NEED


class ProposalTests(unittest.TestCase):
    def test_masks_and_draw(self):
        rng = np.random.default_rng(142)
        x = np.zeros((8,22,32),np.uint8)
        x[:,:,0] = 1
        x[:,[2,4],1] = 1
        nodes = np.arange(8)
        caps = x.transpose(0,2,1)@NEED+rng.integers(0,60,(8,32,2))
        caps[2,2] = 0
        here,valid = support(x,nodes,caps)
        self.assertFalse(valid[2].any())
        for i in nodes:
            for a in range(22):
                y = x[i].copy()
                y[a,i] ^= 1
                self.assertEqual(valid[i,a],y.any(1).all() and (y.T@NEED<=caps[i]).all())
                self.assertEqual(here[i,a],x[i,a,i])
            ids = np.flatnonzero(valid[i])
            if len(ids):
                p = valid[i:i+1]/len(ids)
                for j,a in enumerate(ids):
                    u = (j+.5)/len(ids)
                    self.assertEqual(draw(p,np.array([u]))[0],a)
                    self.assertEqual(abs(q.toggle(x[i],caps[i],i,u)[2]),a+1)

    def test_probabilities_and_gradient(self):
        net = Proposal(12401,False)
        z = torch.zeros(2,22,12)
        z[:,0,0] = 1
        mask = torch.zeros(2,22,dtype=torch.bool)
        mask[0,:2] = True
        mask[1,5] = True
        lp = net(z,mask)
        self.assertEqual(lp[0,0].exp().item(),.5)
        self.assertEqual(lp[1,5].item(),0.)
        self.assertEqual(lp.exp()[~mask].sum().item(),0.)
        loss = -(lp[0,0]-lp[0,1])
        loss.backward()
        self.assertGreater(net.net[-1].weight.grad.norm(),0)
        self.assertTrue(all(torch.isfinite(p.grad).all() for p in net.parameters()))

    def test_count_input(self):
        x = np.zeros((2,22,32),np.uint8)
        x[:,:,0] = 1
        x[1,:,1] = 1
        host = np.array([0,1])
        here = x[np.arange(2),:,host]
        z = features(Proposal(12401,False),None,x,host,here,torch.ones(2,32),None,{})
        self.assertFalse(z[:,:,2:].any())
        self.assertTrue((z[:,:,1]==-1).all())
        self.assertTrue((z[0,:,0]<z[1,:,0]).all())

    def test_split(self):
        self.assertEqual(len(set(TRAIN+DEV+TEST)),912)
        self.assertFalse(set(TRAIN+DEV+TEST)&set(q.TRAIN+q.DEV+q.TEST))
