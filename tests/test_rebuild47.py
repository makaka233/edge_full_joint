"""No simulated ticks. Test the archived contract on synthetic paths."""
import io
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
import torch

from agents.deployment.branch import BranchAgentD, BranchPredictor, joint_log_probs
from agents.deployment.inference import Deployer, sample, live_check
from agents.deployment.prefix import PrefixAgentD
from agents.deployment.observation import encode, Resources, resources
from training.branch_report import split_direction
from training.branch_update import (score_terms, replay, segment_returns,
                                    validate_path, update_branch)
from training.environment import Catalog, Environment, load_library, read_catalog, read_routes
from training.paired import fixed47, map_layout, CAPACITY47, PREVIOUS
from training.prefix_run import validate_seeds
from training.trajectory import Lane

ROOT = Path("runs/results/REBUILD47")
OLD = Path("tests/fixtures/rebuild41")


class BranchTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        cls.cfg = json.loads(Path("configs/rebuild47.json").read_text())
        cls.dll = load_library(ROOT/"engine.dll")
        cls.cat, cls.routes = read_catalog(cls.dll), read_routes(cls.dll)
        with Environment(cls.dll, 47, 168, occupancy=True) as env:
            cls.frame, cls.obs = env.resources(), env.observe()

    def setUp(self):
        torch.manual_seed(470000)
        self.model = BranchAgentD(self.cat, self.routes)

    def draw(self, model, seed=7):
        return sample(self.obs, model, np.random.default_rng(seed),
                      live_check(self.cat, self.frame), frame=self.frame)

    def test_capacity_and_snapshot(self):
        self.assertEqual(self.dll.rebuild47_capacity_version(), 47)
        self.assertEqual(validate_seeds(self.cfg, 4), 7120)
        other = load_library(OLD/"engine.dll")
        self.assertFalse(hasattr(other, "rebuild47_capacity_version"))
        with tempfile.TemporaryDirectory(dir=ROOT) as tmp, \
             Environment(other, 47, 168, occupancy=True) as old, \
             Environment(self.dll, 47, 168, occupancy=True) as new:
            a, b = old.resources(), new.resources()
            np.testing.assert_array_equal(a[:32], b[:32])
            np.testing.assert_array_equal(a[96:], b[96:])
            for (count, r, s), prev in zip(CAPACITY47, PREVIOUS):
                take = (b[32:64] == r) & (b[64:96] == s)
                self.assertEqual(int(take.sum()), count)
                self.assertTrue((a[32:96].reshape(2,32).T[take] == prev).all())
            x = np.fromfile(OLD/"R0.bin", np.uint8).reshape(22,32)
            np.testing.assert_array_equal(fixed47(x, self.cat, b),
                                          map_layout(x, self.cat, a[32:64], a[64:96]))
            self.assertEqual(fixed47(x, self.cat, b, extend=True).sum(), 83)
            f = Path(tmp)/"new.state"
            new.save(f)
            new.restore(f)
            with self.assertRaises(RuntimeError):
                old.restore(f)

    def test_distribution(self):
        mask = torch.zeros(5,23,dtype=torch.bool)
        mask[:4,22] = True
        mask[1:4,:2] = True
        mask[3,:22] = True
        mask[4,4] = True
        e = torch.zeros(5,22,dtype=torch.double)
        e[1,0] = np.log(4.)
        lp = joint_log_probs(torch.zeros(22,dtype=torch.double), e, mask)
        np.testing.assert_allclose(lp.exp()[:,22], [1,2/7,.5,.5,0])
        self.assertEqual(lp[4,4], 0)
        self.assertTrue(torch.isneginf(lp[~mask]).all())

    def test_exact_correction(self):
        logits = torch.tensor([[4.,1.,2.]], dtype=torch.double).log().requires_grad_()
        f = torch.tensor([[1.,0.,-1.]],dtype=torch.double,requires_grad=True)
        lp = logits.log_softmax(1)
        res, add, err, _ = score_terms(lp, torch.tensor([1]), f, 2., 1)
        (res+add).backward(retain_graph=True)
        np.testing.assert_allclose(logits.grad, np.array([[-36,82,-46]])/49)
        self.assertIsNone(f.grad)
        err.backward()
        np.testing.assert_allclose(f.grad, [[0,-4,0]])
        for guess in (f, torch.ones_like(f), torch.zeros_like(f)):
            actual = expected = 0
            for k,y in enumerate([2., -3., 7.]):
                r,c,_,plain = score_terms(lp, torch.tensor([k]), guess, y, 3)
                probability = lp[0,k].detach().exp()
                actual += probability*(r+c)
                expected += probability*plain
            torch.testing.assert_close(torch.autograd.grad(actual,logits,retain_graph=True)[0],
                                       torch.autograd.grad(expected,logits,retain_graph=True)[0])

    def test_actual_prefix_and_inference(self):
        a = self.draw(self.model)
        old = PrefixAgentD(self.cat, self.routes, stage_rows=True)
        np.testing.assert_array_equal(a["decision"]["actions"],self.draw(old)["decision"]["actions"])
        with torch.no_grad():
            self.model.placement[-1].weight.normal_(std=.05)
            self.model.adjustment[-1].weight.normal_(std=.05)
        b = self.draw(self.model)
        d = b["decision"]
        validate_path(d, live_check(self.cat,self.frame))
        lp,inputs,_,ctx = replay(self.model,b)
        np.testing.assert_allclose(lp.detach(), d["log_probs"], atol=2e-6, rtol=0)
        pred = BranchPredictor()
        pred(*inputs,9.,4,1.).sum().backward()
        self.assertTrue(all(p.grad is None for p in self.model.parameters()))
        buf = io.BytesIO()
        torch.save(self.model.state_dict(),buf)
        buf.seek(0)
        policy = Deployer(self.cat,buf,7,routes=self.routes)
        np.testing.assert_array_equal(policy.act(self.obs,self.frame),d["layout"])
        with self.assertRaises(RuntimeError):
            old.load_state_dict(self.model.state_dict())
        d["mask"][0,0] ^= True
        with self.assertRaises(ValueError):
            validate_path(d, live_check(self.cat,self.frame))

    def test_time_isolation_and_synthetic_update(self):
        lanes = [Lane(i,i+10) for i in range(8)]
        for i,lane in enumerate(lanes):
            step = self.draw(self.model,seed=100+i)
            lane.steps = [dict(step, cost=(i+t+1)/168, arrivals=880200,
                               policy_version=0, remaining=1-t/168, tail=False) for t in range(4)]
        blocks = [l.steps for l in lanes]
        rho = segment_returns(blocks,[])[2]
        blocks[0][3]["cost"] += .01
        self.assertEqual(segment_returns(blocks,[])[2][0],rho[0])
        _,_,ref,r,y = segment_returns(blocks,[(70.,10)])
        np.testing.assert_allclose(ref,7.)
        np.testing.assert_allclose(y[:,3],r[:,3])
        np.testing.assert_allclose(y[:,0],r.sum(1),atol=1e-10)
        pred = BranchPredictor()
        opts = (torch.optim.Adam(self.model.parameters()),torch.optim.Adam(pred.parameters()))
        stats = update_branch(self.model,pred,opts,lanes,self.cfg,[],1,self.cat)
        self.assertGreater(stats["actor_change"],0)
        self.assertGreater(stats["predictor_change"],0)
        self.assertAlmostEqual(stats["correction_term"],0)
        self.assertAlmostEqual(stats["plain_lane_variance"],stats["corrected_lane_variance"])
        self.assertEqual(stats["graph_grad"],0)

    def test_time_projection(self):
        scores = np.zeros((8,168))
        scores[:,3] = 1
        n = np.ones_like(scores)
        a = n.copy()
        a[0,3] -= .5   # Favorable current cost, outweighed by the next segment.
        a[0,4] += 200.
        result = split_direction(scores,a,n)
        self.assertLess(result["outside"]["lanes"][0],0)
        self.assertGreater(result["within"]["lanes"][0],0)
        self.assertAlmostEqual(result["full"]["lanes"][0],
                               result["within"]["lanes"][0]+result["outside"]["lanes"][0],28)

    @torch.no_grad()
    def test_relabel_nodes_and_whole_chains(self):
        # Reindex complete chains, keeping physical stage identities and edge directions.
        nodes = np.roll(np.arange(32),5)
        stages = np.roll(np.arange(22),2)
        inv = np.argsort(nodes)
        links = self.cat.links.copy()
        links[:,:2] = inv[links[:,:2].astype(int)]
        cat = Catalog(self.cat.nodes[nodes],links,self.cat.stages[stages])
        other = BranchAgentD(cat,self.routes[nodes][:,nodes])
        for p in (self.model.beta, self.model.placement[-1].weight,
                  self.model.adjustment[-1].weight,self.model.demand[-1].weight):
            p.normal_(std=.1)
        for dest, src in zip(other.parameters(),self.model.parameters(),strict=True):
            dest.copy_(src)
        other.beta.copy_(self.model.beta[stages])
        other.node[0].weight[:,131:153].copy_(self.model.node[0].weight[:,131+stages])
        o = encode(*self.obs)
        o = o._replace(old=torch.randint(0,2,(32,22)).float(),history=torch.rand_like(o.history))
        q = o._replace(old=o.old[nodes][:,stages],work=o.work[nodes],history=o.history[nodes])
        f = resources(self.frame)
        new = Resources(f.nodes[nodes],f.work[stages],f.payload[stages])
        order = np.arange(32)
        ctx = self.model.prepare(o,f,order)
        alt = other.prepare(q,new,inv[order])
        x = torch.zeros(1,22,32)
        x[0,3,0] = 1.
        mask = torch.ones(1,23,dtype=torch.bool)
        mask[0,6] = False
        perm = np.r_[stages,22]
        one = self.model.readout(ctx,torch.tensor([1]),x,mask)
        two = other.readout(alt,torch.tensor([inv[1]]),x[:,stages][:,:,nodes],mask[:,perm])
        torch.testing.assert_close(one[:,perm],two,atol=1e-6,rtol=0)
