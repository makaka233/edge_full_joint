"""REBUILD176 resource features. Synthetic tensor checks, no simulation."""
import unittest

import numpy as np
import torch

from agents.loads176 import E, N, S, R, PERIOD, FIRST, WIDTH, SUMMARY, features


def fixture():
    torch.manual_seed(923)
    b = 2
    stage = torch.ones(b, S, 8)
    for service, (start, end) in enumerate(zip(FIRST, FIRST[1:] + (22,))):
        stage[:,start:end,0] = service
        stage[:,start:end,1] = torch.arange(end-start)
        stage[:,start:end,2] = end-start
    stage[...,4] = 20.
    # Directed ring; all other links are outside all routes.
    source = torch.arange(N)[None,:,None]
    paths = torch.zeros(E,N,N,dtype=torch.uint8)
    paths[:N] = (torch.arange(N)[:,None,None]-source) % N < (torch.arange(N)-source) % N
    inputs = dict(stages=stage, nodes=torch.full((b,N,3),20.),
                  links=torch.full((b,E,3),2000.), routes=paths.flatten(1).repeat(b,1,1),
                  h=torch.zeros(b,N,8,24),valid=torch.ones(b,24),
                  carry=torch.zeros(b,S,R,4), feedback=torch.zeros(b,3296))
    x = torch.zeros(b,S,N)
    x[:,:,1] = 1.
    x[:,0,2] = 1.
    x[:,1,1] = 0.
    x[:,1,3:5] = 1.
    return inputs, x, torch.zeros(b,6320)


def summary(z, key):
    return z[...,132+SUMMARY.index(key)]


class LoadFeaturesTest(unittest.TestCase):
    def setUp(self):
        self.addCleanup(torch.set_num_threads,torch.get_num_threads())
        torch.set_num_threads(1)
        self.s, self.x, self.y = fixture()

    def test_source_and_stage_intersections(self):
        s,x,y = self.s,self.x,self.y
        s['h'][:,0,0] = 7.
        s['h'][:,1,0] = 3.
        s['h'][:,5,1] = 4.
        out = features(s,x,y)
        self.assertEqual(tuple(out.shape), (2,R,WIDTH))
        self.assertEqual(WIDTH,160)
        self.assertEqual(float(out[0,:N,:2].sum()),0.)
        # For arrivals at 0 the two candidate hosts 1,2 share hop 0.
        # For arrivals at 1 local execution is possible, so nothing is forced.
        self.assertAlmostEqual(float(out[0,N,0]),.07)
        self.assertAlmostEqual(float(out[0,N:,0].sum()),.07)
        # Every path from {1,2} to {3,4} crosses hop 2 and only that hop.
        self.assertAlmostEqual(float(out[0,N+2,1]),.10)
        self.assertAlmostEqual(float(out[0,N:,1].sum()),.10)
        self.assertAlmostEqual(float(out[0,N+2,110+1]),1.)
        self.assertAlmostEqual(float(out[0,N+1,110+1]),.5)
        # Service 1 has three co-located singleton stages.
        torch.testing.assert_close(out[0,1,2:5], torch.full((3,),.2))
        self.assertAlmostEqual(float(summary(out,'joint_same_service')[0,1]),.12)
        self.assertAlmostEqual(float(summary(out,'joint_other_service')[0,1]),0.)
        torch.testing.assert_close(summary(out,'recent_forced_std'),torch.zeros(2,R))

    def test_nominal_matches_explicit_host_enumeration(self):
        s,x,y = self.s,self.x,self.y
        s['h'].uniform_(0.,1.)
        s['nodes'][...,0].uniform_(14.,40.)
        s['stages'][...,3].uniform_(.2,1.)
        s['links'][...,2].uniform_(1500.,5000.)
        x = torch.maximum(x,(torch.rand_like(x)<.12).float())
        z = features(s,x,y)
        for k in range(2):
            paths = s['routes'][k].numpy().reshape(E,N,N).astype(float)
            cap = s['nodes'][k,:,0].numpy()
            bw = s['links'][k,:,2].numpy()
            stage = s['stages'][k].numpy()
            hosts = [np.flatnonzero(row) for row in x[k].numpy()]
            nominal = np.zeros((S,R))
            elapsed = (paths/bw[:,None,None]).sum(0)
            for i in range(S):
                if stage[i,1] == 0:
                    incoming = s['h'][k,:,int(stage[i,0]),:8].mean(1).numpy()
                else:
                    incoming = assigned
                assigned = np.zeros(N)
                def base(j,origin,host):
                    return elapsed[origin,host]*stage[j,4] + stage[j,3]/cap[host]
                for a,rate in enumerate(incoming):
                    def cost(h):
                        future = 0.
                        if stage[i,1]+1 < stage[i,2]:
                            future = min(base(i+1,h,g) for g in hosts[i+1])
                        return base(i,a,h)+.45*future
                    j = min(hosts[i],key=cost)
                    assigned[j] += rate
                    nominal[i,j] += rate*stage[i,3]/cap[j]
                    nominal[i,N:] += rate*paths[:,a,j]*stage[i,4]/bw
            np.testing.assert_allclose(nominal.T,z[k,:,22:44].numpy(),rtol=1.e-5,atol=1.e-6)

    def test_model_units_and_cold_start(self):
        s,x,y = self.s,self.x,self.y
        s['valid'].zero_()
        s['h'].fill_(100.)
        s['carry'][:,2,[1,N],1] = PERIOD*.2
        s['carry'][:,2,[1,N],3] = PERIOD*.3
        y[:,2*N+1] = PERIOD*5
        y[:,704+2*E] = PERIOD*1000.
        y[:,3296+2*N+1] = PERIOD*10.
        y[:,4000+2*E] = PERIOD*11.
        z = features(s,x,y)
        self.assertTrue(torch.equal(z[:,N:,:1],torch.zeros(2,E,1)))
        self.assertAlmostEqual(float(z[0,1,2]),.25)
        self.assertAlmostEqual(float(z[0,1,22+2]),.25)
        self.assertAlmostEqual(float(z[0,1,44+2]),.25)
        self.assertAlmostEqual(float(z[0,N,44+2]),.5)
        self.assertAlmostEqual(float(summary(z,'model_with_carry')[0,1]),.75)
        self.assertAlmostEqual(float(summary(z,'model_with_carry')[0,N]),.7)
        self.assertAlmostEqual(float(summary(z,'model_mean_population')[0,1]),10.)
        self.assertAlmostEqual(float(summary(z,'model_mean_population')[0,N]),11.)
        self.assertEqual(float(summary(z,'recent_valid_fraction').sum()),0.)
        self.assertEqual(float(summary(features(s,x,torch.zeros_like(y)),'forced').sum()),0.)

    def test_partial_history_no_mutation_and_finite_gradients(self):
        s,x,y = self.s,self.x,self.y
        s['valid'][0].zero_()
        s['valid'][1,2:] = 0.
        s['h'][1,0,1,0] = 20.
        old = x.clone()
        y.uniform_(0.,100.)
        x.requires_grad_()
        y.requires_grad_()
        z = features(s,x,y)
        self.assertAlmostEqual(float(summary(z,'recent_valid_fraction')[1,1].detach()),.25)
        self.assertAlmostEqual(float(summary(z,'recent_forced_std')[1,1].detach()),1.5)
        torch.testing.assert_close(old,x)
        self.assertTrue(z.isfinite().all())
        z.mean().backward()
        self.assertTrue(x.grad.isfinite().all() and y.grad.isfinite().all())
        self.assertGreater(y.grad.abs().sum().item(),0.)


if __name__ == '__main__':
    unittest.main()
