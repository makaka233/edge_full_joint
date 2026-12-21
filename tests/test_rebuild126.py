"""REBUILD126 offline checks. No environment, network training, or model inference."""
import unittest
from types import SimpleNamespace

import numpy as np
import torch

from training.learning_audit import Probe, permute, norm_by_group, TEST
from agents.deployment.adaptive import Coverage
from agents.deployment.hierarchy import CAP
from training.graph_attention import state


def example():
    obs = np.random.default_rng(126).random(13160)
    frame = np.arange(157,dtype=float)+1
    frame[32:96]=np.array([cap for cap,n in CAP.items() for _ in range(n)]).T.flatten()
    old = np.zeros((22,32))
    old[np.arange(22),np.arange(22)] = 1
    obs[6144:6848] = old.ravel()
    return obs,frame


class Audit(unittest.TestCase):
    def test_permutation(self):
        obs,frame = example()
        old,resources = obs.copy(),frame.copy()
        shifted,view = permute(obs,frame)
        np.testing.assert_array_equal(obs,old)
        np.testing.assert_array_equal(frame,resources)
        np.testing.assert_array_equal(shifted[6144:7016],old[6144:7016])
        np.testing.assert_array_equal(view[32:],resources[32:])
        self.assertFalse(np.array_equal(view[:32],resources[:32]))
        for x,y in zip(permute(shifted,view),(obs,frame)):
            np.testing.assert_array_equal(x,y)
        a,b = state(obs,8,frame,1),state(shifted,8,view,1)
        torch.testing.assert_close(a[0].roll(16,1),b[0])
        torch.testing.assert_close(a[2][:,0].roll(16),b[2][:,0])
        torch.testing.assert_close(a[2][:,1:],b[2][:,1:])
        for i in [1,3,4,5]:
            torch.testing.assert_close(a[i],b[i])
        agent = Coverage(torch.nn.Identity())
        # Sufficient capacities to isolate the history feature of the keep decision.
        caps = np.full((32,2),1000)
        self.assertIsNotNone(agent.keep_logit(a,caps))
        torch.testing.assert_close(agent.keep_logit(a,caps),agent.keep_logit(b,caps))

    def test_probe(self):
        obs,frame=example()
        for label in ("init","last","best","scramble","fresh","fresh_scramble"):
            mock=SimpleNamespace(cfg={},act=lambda x,k,f,*args:(x,f))
            agent=Probe(mock,label)
            self.assertEqual(mock.mode,"fresh" if label.startswith("fresh") else "policy")
            for j in range(2):
                x,f=agent.act(obs,j*8,frame,j,None)
                changed=label=="scramble" or (j==1 and label=="fresh_scramble")
                self.assertEqual(not np.array_equal(x,obs),changed)
                self.assertEqual(not np.array_equal(f,frame),changed)

    def test_groups(self):
        model=torch.nn.Module()
        model.graph=torch.nn.Module()
        for name in ("history","compete","gate"):
            setattr(model.graph,name,torch.nn.Linear(1,1,bias=False))
        model.a=torch.nn.Parameter(torch.ones(1))
        before={name:p.detach().clone() for name,p in model.named_parameters()}
        for p in model.parameters():
            p.grad=torch.ones_like(p)
        self.assertEqual(list(norm_by_group(model,before,False).values()),[[0,0]]*4)
        self.assertEqual(list(norm_by_group(model,before,True).values()),[[1,0]]*4)

    def test_seeds(self):
        self.assertEqual(len(set(TEST)),24)
        self.assertTrue(set(TEST).isdisjoint(range(126790001,126790509)))
