"""Tests for the separate end-of-generation decision in 178B."""
import unittest

import numpy as np
import torch

from agents.policy178 import Policy
from training.flow178 import World,engine


class TestRoute(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        torch.manual_seed(178085)
        with World(engine(),178085,2) as env:
            cls.obs=env.observe()

    def test_job_translation_leaves_all_choices_and_stop_unchanged(self):
        net=Policy(route=True)
        net.anneal.fill_(72)
        a=net.draw(self.obs,142)
        with torch.no_grad():
            net.job[-1].bias.add_(3.)
        b=net.draw(self.obs,142)
        np.testing.assert_array_equal(a['actions'],b['actions'])
        np.testing.assert_allclose(a['logp'],b['logp'],atol=2.e-6)
        self.assertAlmostEqual(float(a['dj'].sum()),0.,places=9)

    def test_log_density_derivatives_at_warm_and_final_temperature(self):
        net=Policy(route=True)
        for step in (0,48,96):
            net.anneal.fill_(step)
            a=net.draw(self.obs,73+step)
            replay=net.draw(self.obs,1,record=a)
            np.testing.assert_array_equal(a['logp'],replay['logp'])
            net.zero_grad(set_to_none=True)
            net.score(self.obs,None,a).backward()
            cell=np.unravel_index(np.argmax(np.abs(a['ds'])),a['ds'].shape)
            for p,index in [(net.base,(16,)),(net.base,(22,)),(net.individual,cell),
                            (net.job[-1].weight,(0,4))]:
                ref=float(p.grad[index])
                values=[]
                with torch.no_grad():
                    v=float(p[index])
                    for eps in (.001,-.001):
                        p[index]=v+eps
                        b=net.draw(self.obs,1,record=a)
                        values.append(b['logz']+b['logp'].sum())
                    p[index]=v
                self.assertAlmostEqual(ref,(values[0]-values[1])/.002,delta=.005)
