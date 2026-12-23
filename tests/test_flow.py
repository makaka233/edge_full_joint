"""Graph-policy contracts. No simulation step or optimizer step is permitted."""
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
import hashlib
import json
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch

import numpy as np
import torch

from agents.deployment.actor import AgentD
from agents.deployment.distribution import generate,Action
from training.deployment import CONFIG,setup,fingerprint
from training.learning import Learner
from training.environment import Environment,Report
from training.rollout import Streams,advance,observe


class GraphContracts(TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cfg = json.loads(CONFIG.read_bytes())
        cls.devices = setup(cls.cfg)

    def setUp(self):
        self.stack = ExitStack()
        self.addCleanup(self.stack.close)
        self.stack.enter_context(patch.object(Environment,"step",side_effect=AssertionError("physical step")))
        self.model = AgentD(*self.devices[1:],self.cfg["seeds"][0])
        self.pool = self.stack.enter_context(ThreadPoolExecutor(max_workers=8))

    def test_actor_and_engine_boundary_byte_identity(self):
        env = self.stack.enter_context(Environment(self.devices[0],148200001,168,occupancy=True))
        action = generate(self.model,[observe(env)],[[151]])[0][0]
        calls = []
        # Fake boundary with an immediate terminal report, no environment advancement.
        stub = SimpleNamespace(resource_times=env.resource_times, validate_layout=env.validate_layout,
            step=lambda a: calls.append(a.tobytes()) or False,
            report=lambda:Report(3600.,2,1,1,1.,2.,False),
            risk=lambda:dict(area=3.,pending=1,reason=2,high=3600.),
            audit=lambda:dict(marks=2,counts=[2],delay=[1.],fingerprint=12))
        outcome = advance(stub,action,0,(0,0.))
        self.assertEqual(calls,[action.original])
        self.assertEqual(outcome["action_sha256"],hashlib.sha256(action.original).hexdigest())
        with self.assertRaises(ArithmeticError):
            advance(stub,Action(action.action,b"modified"),0,(0,0.))
        self.assertEqual(len(calls),1)
        self.assertEqual(env.report().time,0.)

    def test_equal_requirement_stage_order_has_no_priority(self):
        # Swapping identities and their features must permute the graph, not
        # give the lower row number exclusive access to shared resources.
        torch.manual_seed(173)
        features = torch.randn(2,22,32,32)
        env = self.stack.enter_context(Environment(self.devices[0],148200001,168,occupancy=True))
        caps = torch.tensor(observe(env).caps).expand(2,-1,-1)
        perm = torch.arange(22)
        perm[0],perm[9] = 9,0
        self.assertTrue(torch.equal(self.model.policy.need[0],self.model.policy.need[9]))
        with torch.no_grad():
            x = self.model.policy(features,caps,None)
            y = self.model.policy(features[:,perm],caps,None)
        torch.testing.assert_close(y.available,x.available[:,perm])
        torch.testing.assert_close(y.matrix,x.matrix[:,perm])

    def test_actor_never_submits_illegal_draws_to_real_validator(self):
        envs = [self.stack.enter_context(Environment(self.devices[0],s,168,occupancy=True))
                for s in self.cfg["development_seeds"]]
        states = [observe(e) for e in envs]
        with torch.no_grad():
            for seed in self.cfg["seeds"]:
                m = AgentD(*self.devices[1:],seed).eval()
                actions,d = generate(m,states,[[seed,j] for j in range(8)])
                for i,(e,a) in enumerate(zip(envs,actions)):
                    self.assertEqual(a.original,d.matrix[i].numpy().tobytes())
                    e.validate_layout(a.action)
                    self.assertEqual(e.report().time,0)

    def test_no_own_action_leakage(self):
        # Inspect the inputs to the baselines, before their zero-initialized readouts.
        m = self.model
        x = torch.randn(1,22,32,32)
        domain = torch.ones(1,22,32,dtype=torch.bool)
        matrix = torch.zeros(1,22,32)
        matrix[:,:,0] = 1
        inputs = []
        handles = [net.register_forward_pre_hook(lambda mod,args: inputs.append(args[0].detach().clone()))
                   for net in (m.baseline,m.given_count)]
        try:
            m.baselines(x,matrix,domain)
            matrix[0,3,0:2] = torch.tensor([0.,1.])
            m.baselines(x,matrix,domain)
            matrix[0,3,2] = 1
            m.baselines(x,matrix,domain)
        finally:
            for h in handles:
                h.remove()
        torch.testing.assert_close(inputs[0][:,3],inputs[4][:,3])
        torch.testing.assert_close(inputs[1][:,3],inputs[3][:,3])
        self.assertFalse(torch.equal(inputs[1][:,3],inputs[5][:,3]))
        self.assertFalse(torch.equal(inputs[0][:,4],inputs[2][:,4]))

    def test_actor_graph_has_gradient_for_number_position_and_cross_stage_context(self):
        env = self.stack.enter_context(Environment(self.devices[0],148200002,168,occupancy=True))
        d = self.model([observe(env)]*4,[[88,i] for i in range(4)])
        (d.latent+d.quantity.sum(1)+d.location.sum(1)).mean().backward()
        for mod in (self.model.policy.count,self.model.policy.query,self.model.policy.location,
                    self.model.cross,self.model.routing.physical,self.model.chain):
            norm = sum(p.grad.norm().item() for p in mod.parameters() if p.grad is not None)
            self.assertTrue(0 < norm < float("inf"))

    def test_cross_batch_credit_and_engine_stop(self):
        seed = self.cfg["seeds"][0]
        net = self.model
        learner = Learner(net,self.cfg,seed)
        first = fingerprint(net)
        streams = self.stack.enter_context(Streams(self.devices[0],self.pool,self.cfg,lambda n:None))
        # The first lane stops on the last step. Its replacement must not inherit credit.
        def simulated(env,action,t,before):
            stop = t==3 and env is streams.lanes[0][0]
            return dict(report=dict(arrived=before[0]+100,pending=2,done=False,time=7200.),
                        risk=dict(area=before[1]+(t+1)*500,reason=2 if stop else 0),
                        action_sha256=hashlib.sha256(action.action.tobytes()).hexdigest())
        with patch("training.rollout.advance",side_effect=simulated),patch.object(learner.opt,"step") as blocked:
            records=[streams.collect(net) for _ in range(4)]
            a = learner.update(records,streams.states(),False)
            self.assertEqual(a["risk"],1)
            self.assertNotIn(0,learner.pending)
            self.assertEqual(len(learner.pending),7)
            records=[streams.collect(net) for _ in range(3)]
            b = learner.update(records,streams.states(),True)
            self.assertEqual(b["cross_batch"],7)
            self.assertEqual(b["processed_total"],56)
            self.assertFalse(learner.pending)
            self.assertEqual(blocked.call_count,2)
            self.assertFalse(learner.opt.state)
        self.assertEqual(fingerprint(net),first)
        self.assertTrue(all(env.report().time==0 for env,_,_,_ in streams.lanes))
        json.dumps(b,allow_nan=False)

    def test_pending_count_is_not_a_gradient_gate(self):
        from training.learning import objective
        def run(pending, stop, probability):
            def decision():
                values = torch.zeros(1,45,2)
                values[...,1] = torch.logit(torch.tensor(probability))
                return SimpleNamespace(values=values,shared=torch.zeros(1,136),
                    quantity=torch.zeros(1,22),location=torch.zeros(1,22),latent=torch.zeros(1,requires_grad=True))
            pair = [decision(),decision()]
            rows = [[dict(reward=0.,terminal=False,risk=False,pending_before=0,shared=[0.]*136)],
                    [dict(reward=-float(stop),terminal=True,risk=stop,pending_before=pending,shared=[0.]*136)]]
            loss,adv,_ = objective(pair,rows,torch.tensor([[1e8,0.]]),self.cfg)
            loss.backward()
            return tuple(d.latent.grad.item() for d in pair)
        a = run(73349,True,.25)
        self.assertEqual(a,run(73350,True,.25))
        self.assertGreater(a[0],0.)
        self.assertGreater(a[1],0.)
        self.assertLess(run(100000,False,.25)[1],0.)
        self.assertLess(run(100000,True,.95)[1],a[1])

    def test_failure_decomposition_and_termination(self):
        from training.learning import returns
        # Each column has a different true endpoint. The third ends at a batch cut.
        r = torch.tensor([[-.2,-.3,-.1],[-1.,-.3,-.1],[-.1,-.4,-.2]])
        f = torch.tensor([[0.,0.,0.],[1.,0.,0.],[0.,0.,0.]])
        done = torch.tensor([[False,False,False],[True,False,False],[False,True,False]])
        p = torch.full_like(r,.25)
        v = torch.full_like(r,-.1)
        last_p = torch.tensor([.1,.9,.7])
        last_v = torch.tensor([-1.,-.3,-.2])
        for trace in (0., .98, 1.):
            prob = returns(f,done,p,last_p,trace)
            other = returns(r+f,done,v,last_v,trace)
            direct = returns(r,done,v-p,last_v-last_p,trace)
            torch.testing.assert_close(other-prob,direct)
            self.assertEqual(prob[1,0],1.)
            self.assertEqual(prob[2,1],0.)
            self.assertAlmostEqual(float(prob[2,2]),.7)
        self.assertAlmostEqual(float(direct[0,0]),-1.2,places=6)

    def test_later_drain_does_not_erase_backlog_onset(self):
        from training.flow_checks import boundary_summary
        pair = [dict(pending_before=0,pending=80000,risk=False,delta=40000.,arrivals=81000),
                dict(pending_before=80000,pending=30,risk=False,delta=80000.,arrivals=10)]
        result = boundary_summary(pair)
        self.assertEqual(result["started_below"]["ended_high_without_stop"],1)
        self.assertEqual(result["started_high"]["ended_below_without_stop"],1)
        self.assertEqual(sum(x["observed_seconds"] for x in result.values()),120000.)

    def test_actual_protocol_and_overlapping_seeds(self):
        from training.deployment import validate_protocol
        validate_protocol(self.cfg)
        for group in ("test_seeds","development_seeds","probe_seeds"):
            overlap = dict(self.cfg,train_start=self.cfg[group][0]-5)
            with self.assertRaisesRegex(ValueError,"seed separation"):
                validate_protocol(overlap)

    def test_clock_cannot_change_generated_graph(self):
        env = self.stack.enter_context(Environment(self.devices[0],148200002,168,occupancy=True))
        obs = [observe(env)]
        a = self.model(obs,[[15201]],torch.zeros(1,4))
        b = self.model(obs,[[15201]],torch.ones(1,4))
        for name in ("matrix","available","quantity","location","latent"):
            torch.testing.assert_close(getattr(a,name),getattr(b,name),rtol=0,atol=0)

    def test_tail_attributed_to_last_graph(self):
        streams = self.stack.enter_context(Streams(self.devices[0],self.pool,self.cfg,lambda n:None))
        streams.lanes = [(e,s,167,(0,0.)) for e,s,_,_ in streams.lanes]
        def simulated(env,action,t,before):
            return dict(report=dict(arrived=3,pending=int(t==167),done=t==168,time=7200.),
                        risk=dict(area=4. if t==167 else 5.,reason=0),
                        action_sha256=hashlib.sha256(action.action.tobytes()).hexdigest())
        with patch("training.rollout.advance",side_effect=simulated):
            _,rows = streams.collect(self.model)
        self.assertTrue(all(r["settled"] and r["delta"]==5. for r in rows))

    def test_audit_rebuilds_episode_from_steps_and_rejects_changed_rewards(self):
        from pathlib import Path
        from training.flow_checks import audit
        from training.deployment import planned_calls
        from training.learning import feedback
        from training.rollout import assess, summarize, screen
        self.assertEqual(planned_calls(self.cfg), 22704)
        ids = self.cfg["probe_seeds"]
        def row(seed, rep=0, stop=False):
            r = dict(arrived=10, completed=10, pending=0, delay=6., age=0.,
                     time=3600 if stop else 7200, done=False)
            f = dict(reason=2 if stop else 0, pending=0, area=6., time=r["time"])
            m = np.eye(22,32,dtype=np.uint8)
            return summarize(seed, rep, [dict(report=r, risk=f, stamp="a", fingerprint=1,
                packed=np.packbits(m).tobytes().hex(),copies=[1]*22,
                action_sha256=hashlib.sha256(m.tobytes()).hexdigest())],
                             168 if stop else 1)
        held = [row(s, stop=True) for s in self.cfg["test_seeds"]]
        dev = [row(s) for s in self.cfg["development_seeds"]]
        draws = [row(s, rep) for rep in range(8) for s in ids]
        cfg = dict(self.cfg, seeds=[1], updates=16, lanes=1, horizon=1, checkpoints=[16])
        totals = assess(held, held, cfg["test_seeds"])
        meta = dict(config=cfg, version=dict(commit="test"), calls=1, state="done", planned_max=22704,
                    assessment={"1": totals}, decoder_comparison={"1": dict(first=dict(before=[8]*8, after=[8]*8, initial_rate=1., final_rate=1.))},
                    evidence={"1": dict(training=[dict(reward=-2., observed_s=.6)])})
        costs = feedback(6., 6., 1, True)
        grid = np.eye(22,32,dtype=np.uint8)
        item = dict(pending_before=0,pending=0,predicted_risk=.3,settled=False,delta=6., seed=10, period=1, risk=True, reason=2, arrivals=10, terminal=True,
                    reward=-2., costs=costs, packed=np.packbits(grid).tobytes().hex(), copies=[1]*22, available=[1]*22,
                    action_sha256=hashlib.sha256(grid.tobytes()).hexdigest())
        def record(p):
            if "holdout" in p.name:
                data = dict(rows=held)
            elif "dev" in p.name:
                data = dict(rows=dev, metrics=screen(dev))
            elif "first-draws" in p.name:
                data = dict(initial=draws, final=draws)
            else:
                k = int(p.stem[-4:])
                n = 4-int(k%8 == 0)
                data = dict(metrics=dict(processed_total=4*k-k//8), transitions=[[item]]*n)
            return json.dumps(data).encode()
        with patch.object(Path, "read_bytes", record):
            result = audit(Path("."), meta)
            self.assertEqual(result["seeds"]["1"]["verdict"]["verdict"], "failed")
            from training.flow_checks import curves
            self.assertEqual(result["conclusion"], "unmet_or_incomplete")
            self.assertIn("no_improvement_in_sampled_success", result["seeds"]["1"]["concerns"])
            self.assertEqual(curves(result).count("<svg"), 6)
            item["pending_before"] = 1
            with self.assertRaisesRegex(ValueError, "backlog discontinuity"):
                audit(Path("."), meta)
            item["pending_before"] = 0
            item["reward"] = 0.
            with self.assertRaisesRegex(ValueError, "reward"):
                audit(Path("."), meta)
