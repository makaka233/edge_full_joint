"""Flow policy contracts: fresh initialization, zero physical time, no optimizer steps."""
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from dataclasses import replace
import json
from unittest import TestCase
from unittest.mock import patch

import numpy as np
import torch

from agents.deployment.actor import AgentD
from agents.deployment.distribution import sample
from training.deployment import CONFIG, FLOW_CONFIG, setup, sha, fingerprint, optimizer_for
from training.environment import Environment
from training.flow_checks import observer, check_observer, compare_reference, REFERENCE, verify_observer
from training.learning import update
from training.rollout import observe, traffic_rates, Streams, rollout


class FlowContracts(TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cfg = json.loads(CONFIG.read_bytes()) | json.loads(FLOW_CONFIG.read_bytes())
        cls.devices = setup(cls.cfg)
        cls.audit = observer(cls.cfg, cls.devices, sha)

    def setUp(self):
        self.stack = ExitStack()
        self.addCleanup(self.stack.close)
        self.stack.enter_context(patch.object(Environment, "step", side_effect=AssertionError("physical step")))
        self.model = AgentD(*self.devices[1:], self.cfg["seeds"][0], flow=True)
        self.pool = self.stack.enter_context(ThreadPoolExecutor(max_workers=8))

    def states(self, n):
        return [observe(self.stack.enter_context(Environment(self.devices[0], s, 168, occupancy=True)))
                for s in self.cfg["development_seeds"][:n]]

    def test_empty_observer_and_initial_policy(self):
        check = check_observer(self.cfg, self.devices, self.audit, AgentD)
        self.assertEqual(check["matched_initial_actions"], 16)
        self.assertEqual(check["simulation_seconds"], 0)

    def test_flow_conservation_and_directed_routes(self):
        states = self.states(2)
        actions, d = sample(self.model, states, [[11], [12]])
        matrix = torch.tensor(np.stack([a.action for a in actions]), dtype=torch.bool)
        traffic = self.model.traffic
        x, _ = self.model(states)
        inp = traffic.prepare(states, x)
        sources, hosts, routing, loads, shared = traffic.project(inp, matrix, False)
        self.assertTrue(torch.isfinite(loads).all())
        self.assertEqual(hosts[~matrix].abs().sum(), 0)
        torch.testing.assert_close(hosts, d.forecast.dispatch)
        torch.testing.assert_close(hosts.sum(2), sources.sum(2))
        torch.testing.assert_close(sources[:, ~traffic.first], hosts[:, ~traffic.last])
        torch.testing.assert_close(sources[:, traffic.first], inp.access[:, traffic.first])
        self.assertTrue(((shared >= 0) & (shared <= 1)).all())
        direct = torch.tensor(self.devices[2], dtype=torch.float32)
        torch.testing.assert_close(d.forecast.entries,
                                   torch.einsum("bsi,bsij,ijl->bsl", sources, routing, direct))

    def test_cross_service_feedback_and_off_switch(self):
        states = self.states(2)
        x, _ = self.model(states)
        inp = self.model.traffic.prepare(states, x)
        prefix = torch.zeros((2, 22, 32), dtype=torch.bool)
        # Synthetic change in another business only. Check representation, not performance.
        f = self.model.traffic.features(inp, prefix)[:,0]
        prefix[:, 2, 1] = True
        changed = self.model.traffic.features(inp, prefix)[:,0]
        self.assertFalse(torch.allclose(f, changed))
        self.assertFalse(f.requires_grad)
        draw = [[17], [19]]
        actions, d = sample(self.model, states, draw)
        self.assertIsNotNone(d.forecast)
        self.model.flow_enabled = False
        baseline, ref = sample(self.model, states, draw)
        self.assertIsNone(ref.forecast)
        torch.testing.assert_close(d.logp, ref.logp)
        for a, b in zip(actions, baseline):
            np.testing.assert_array_equal(a.action, b.action)

    def test_counter_difference_and_invalid_counters(self):
        before = (7200., np.ones((22, 32)), np.ones((22, 104)), np.ones(136))
        after = (7202., before[1]+4, before[2]+2, before[3]+1)
        for a, expected in zip(traffic_rates(before, after), (2., 1., .5)):
            np.testing.assert_allclose(a, expected)
        with self.assertRaises(ArithmeticError):
            traffic_rates(before, (7202., before[1], before[2], before[3]+3))
        with self.assertRaises(ArithmeticError):
            traffic_rates(before, before)

    def test_full_batch_backward_without_update(self):
        states = self.states(8)
        initial = fingerprint(self.model)
        opt = optimizer_for(self.model, self.cfg)
        calls = []
        streams = self.stack.enter_context(Streams(self.audit, self.pool, self.cfg, calls.append))
        # Fabricated counters, including zero hop entries and different arrival rates.
        def fabricated(env, action, period, before):
            env.test_dispatch = action.action.astype(float)*(period+1)
            return dict(report=dict(arrived=before[0]+900, pending=0, done=False),
                        risk=dict(high=0., reason=0, area=before[1]+5000*(period+1)))
        def counts(env):
            x = getattr(env, "test_dispatch", None)
            if x is None:
                return 0., np.zeros((22, 32)), np.zeros((22, 104)), np.zeros(136)
            del env.test_dispatch
            return 1., x, np.zeros((22, 104)), np.full(136, .15)
        with (patch("training.rollout.advance", side_effect=fabricated),
              patch.object(Environment, "traffic_totals", counts),
              patch.object(streams, "states", return_value=states),
              patch.object(opt, "step", return_value=None) as blocked):
            batch = [streams.collect(self.model) for _ in range(4)]
            from training.learning import Eligibility
            trace = Eligibility(self.model)
            result = update(self.model, opt, batch, states, self.cfg, eligibility=trace,
                            next_clock=streams.clocks)
            self.assertEqual(len(trace.traces),8)
            self.assertTrue(all(g is None or torch.isfinite(g).all()
                                for _,_,_,grads in trace.traces.values() for g in grads))
        blocked.assert_called_once()
        self.assertEqual(calls, [8]*4)
        self.assertEqual(initial, fingerprint(self.model))
        self.assertFalse(opt.state)
        for key in ("control", "traffic", "anchor", "quantity", "location", "network", "chain"):
            self.assertGreater(result["grad_by_head"][key], 0)
        self.assertTrue(torch.isfinite(self.model.control.joint[-1].weight.grad).all())
        for block in (slice(0, 1), slice(1, 2), slice(2, 24)):
            self.assertGreater(self.model.control.joint[-1].weight.grad[block].norm(), 0)
        self.assertGreater(self.model.traffic.demand[0].weight.grad.norm(), 0)
        self.assertGreater(self.model.traffic.routing[0].weight.grad.norm(), 0)
        self.assertGreater(self.model.traffic.contention[0].weight.grad.norm(), 0)
        self.assertIn("value_target", batch[-1][1][0])
        json.dumps(result, allow_nan=False)

    def test_eval_diagnostics_synthetic(self):
        def stub(env, action, period, before):
            return dict(report=dict(time=7200., arrived=100, completed=100, pending=0,
                                    age=0., delay=50., done=False),
                        risk=dict(area=50., reason=0, time=7200., pending=0),
                        fingerprint=1, packed=np.packbits(action.action).tobytes().hex())
        with patch("training.rollout.advance", side_effect=stub):
            rows = rollout(self.devices[0], self.pool, self.model.eval(),
                           self.cfg["probe_seeds"][:2], 1, 15004, lambda n: None)
        self.assertTrue(all("shared_mae" in r["steps"][0] for r in rows))

    def test_reference_inputs(self):
        ref = json.loads(REFERENCE.read_bytes())["stopped"]
        for seed in self.cfg["seeds"]:
            rows = []
            for s, old in ref[str(seed)].items():
                step = dict(stamp=old["input"], report=dict(time=7200), fingerprint=int(old["first"]))
                rows.append(dict(seed=int(s), status="risk", seconds=old["seconds"], steps=[step], delay=None))
            self.assertEqual(compare_reference(seed, rows)["later"], 0)
            rows[0]["steps"][0]["fingerprint"] += 1
            with self.assertRaises(ArithmeticError):
                compare_reference(seed, rows)

    def test_single_action_matches_batch_with_history(self):
        model = self.model.eval()
        state = self.states(1)[0]
        matrix = sample(model, [state], [[1]])[0][0].action
        state = replace(state, previous=matrix.astype(np.float32), valid=8)
        state.history[:8] = np.random.default_rng(950).uniform(size=(8, 32, 8, 2))
        with torch.no_grad():
            x, _ = sample(model, [state]*4, [[2, j] for j in range(4)])
            single, _ = sample(model, [state], [[2, 1]])
        np.testing.assert_array_equal(x[1].action, single[0].action)
        self.assertAlmostEqual(x[1].logp, single[0].logp, places=4)

    def test_observer_replay_guard_synthetic(self):
        # Exercise the server gate without physical transitions.
        from training.rollout import stamp
        seed = self.cfg["development_seeds"][0]
        with Environment(self.audit, seed, 168, occupancy=True) as env:
            digest = stamp(*env.observe(), env.resources())
            action = sample(self.model.eval(), [observe(env)], [[341]])[0][0].action
        ref = dict(stamp=digest, lp=0., packed=np.packbits(action).tobytes().hex(),
                   report=dict(arrived=5), risk=dict(area=100., reason=0), fingerprint=1,
                   links=dict(busy=1.), cpu=dict(busy=2.))
        rows = [dict(seed=seed, steps=[ref])]
        after = (7200., action.astype(float), np.ones((22, 104)), np.ones(136))
        before = (0., np.zeros((22, 32)), np.zeros((22, 104)), np.zeros(136))
        with (patch.object(Environment, "traffic_totals", side_effect=[before, after, before]),
              patch("training.flow_checks.advance", side_effect=[ref, dict(ref, fingerprint=2)])):
            self.assertEqual(verify_observer(self.audit, rows, lambda n: None), 1)
            with self.assertRaises(ArithmeticError):
                verify_observer(self.audit, rows, lambda n: None)


    def test_composition_measure(self):
        from agents.deployment.distribution import local_sets
        b,_,mask,log_size = local_sets(((1,1),(1,1),(1,1)),3,3)
        for marker in (0,3):
            valid = mask[marker]
            count = b[valid].sum(1)
            for k in count.unique():
                self.assertAlmostEqual(float((-log_size[marker,valid][count==k]).exp().sum()),1.,places=6)

    def test_support_count_and_action_have_no_post_edit(self):
        states = self.states(8)
        m = self.model.eval()
        keys = [[1103,i] for i in range(8)]
        with torch.no_grad():
            actions,d = sample(m,states,keys)
            m.location_flow = False
            _,off = sample(m,states,keys)
        self.assertTrue(torch.equal(d.domain,off.domain))
        self.assertTrue(torch.equal(d.matrix.sum(2),off.matrix.sum(2)))
        self.assertTrue(torch.equal(d.matrix,off.matrix))  # zero initial control output
        self.assertFalse((d.matrix & ~d.domain).any())
        for i,a in enumerate(actions):
            self.assertFalse(a.action.flags.writeable)
            self.assertEqual(a.action.tobytes(),d.matrix[i].byte().numpy().tobytes())

    def test_conditional_baseline_excludes_its_own_location(self):
        pool = torch.randn(1,22,24)
        matrix = torch.zeros(1,22,32,dtype=torch.bool)
        matrix[:,:,0] = True
        a = self.model.baselines(pool,matrix)
        matrix[:,7,:2] = torch.tensor([False,True])
        b = self.model.baselines(pool,matrix)
        matrix[:,7,2] = True
        c = self.model.baselines(pool,matrix)
        torch.testing.assert_close(a[:,7],b[:,7])
        torch.testing.assert_close(a[:,7,0],c[:,7,0])
        self.assertFalse(torch.equal(a[:,7,1],c[:,7,1]))
        self.assertFalse(torch.equal(a[:,6],b[:,6]))

    def test_real_score_traces_without_optimizer_step(self):
        from training.learning import Eligibility
        states = self.states(2)
        m = self.model
        initial = fingerprint(m)
        opt = optimizer_for(m,self.cfg)
        trace = Eligibility(m)
        def fake(t,stop):
            _,d = sample(m,states,[[9,t,i] for i in range(2)])
            d.targets = [(np.zeros((22,32)),np.zeros((22,104)),np.zeros(136)) for _ in states]
            return d,[dict(seed=i,period=t,risk=bool(stop and i==0),settled=False,
                           terminal=bool(stop and i==0),copies=d.matrix[i].sum(1).tolist(), support=d.available[i].tolist(),
                           reward=-1. if stop and i==0 else -.001,arrivals=100,delta=100.)
                      for i in range(2)]
        with patch.object(opt,"step") as blocked:
            update(m,opt,[fake(1,False)],states,self.cfg,eligibility=trace)
            self.assertEqual(len(trace.traces),2)
            batch=[fake(2,True)]
            update(m,opt,batch,states,self.cfg,eligibility=trace)
            self.assertIn('previous_advantage_delta',batch[0][1][0])
            self.assertEqual(set(trace.traces),{1})
            self.assertEqual(blocked.call_count,2)
        self.assertEqual(initial,fingerprint(m))

    def test_delayed_credit_matches_unbroken_gae(self):
        from types import SimpleNamespace
        from training.learning import Eligibility,advantages
        m = torch.nn.Linear(6,1,bias=False)
        p = m.weight
        def simulate(reset):
            trace = Eligibility(m)
            t = torch.tensor([[False],[reset],[False],[False],[False],[True]])
            r = torch.tensor([[-.1],[-.2],[-.1],[-.2],[-.2],[-1.]])
            v = torch.tensor([[-.5],[-.4],[-.1],[-.2],[-.05],[-.6]])
            all_adv = advantages(r,v,t,torch.zeros(1),1.,.95)
            m.zero_grad()
            for start in (0,2,4):
                end = start+2
                steps = [[dict(seed=int(reset and j>=2),period=j+1,terminal=bool(t[j]))]
                         for j in range(start,end)]
                boot = v[end] if end<6 else torch.tensor([100.])
                adv = advantages(r[start:end],v[start:end],t[start:end],boot,1.,.95)
                decisions = [SimpleNamespace(value=v[j],logp=p[:,j]) for j in range(start,end)]
                changes,_ = trace.accumulate(decisions,steps,adv,boot,.95,end==6)
                (-(adv.flatten()*p[0,start:end]).mean()).backward()
                trace.apply(changes)
            torch.testing.assert_close(p.grad,-all_adv.T/2)
            self.assertFalse(trace.traces)
        simulate(False)
        simulate(True)

    def test_budget_and_episode_return(self):
        from training.learning import AREA_LIMIT,reward
        from training.deployment import planned_calls,validate_protocol
        validate_protocol(self.cfg)
        self.assertEqual(planned_calls(self.cfg),22792)
        self.assertAlmostEqual(reward(.31*AREA_LIMIT,False)+reward(.33*AREA_LIMIT,True),-1.64)
        self.assertAlmostEqual(reward(500.,False)+reward(300.,False),reward(800.,False))
        with self.assertRaises(ValueError):
            validate_protocol(dict(self.cfg,max_calls=22791))


    def test_no_critic_clock_in_actor(self):
        states = self.states(2)
        keys = [[93],[94]]
        with torch.no_grad():
            _,a = sample(self.model,states,keys,torch.zeros(2,4))
            _,b = sample(self.model,states,keys,torch.ones(2,4))
        torch.testing.assert_close(a.matrix,b.matrix,atol=0,rtol=0)
        torch.testing.assert_close(a.logp,b.logp,atol=0,rtol=0)
        self.assertFalse(torch.equal(a.value,b.value))

    def test_offline_audit_and_position_control(self):
        import hashlib
        from pathlib import Path
        from training.flow_checks import audit,compare_samples
        from training.rollout import assess,summarize,screen
        from training.learning import reward
        cfg = dict(self.cfg,seeds=[1],lanes=1,checkpoints=[])
        bits = np.eye(22,32,dtype=np.uint8)
        code = np.packbits(bits).tobytes().hex()

        def entry(scene,rep=0,hold=False):
            t = dict(report=dict(arrived=100,completed=100,pending=0,age=0.,time=3600.,
                                 delay=100.,done=False),risk=dict(time=3600.,pending=0,area=100.,reason=2),
                     copies=[1]*22,domain=code,support=[1]*22,packed=code,stamp='s',fingerprint=9)
            return summarize(scene,rep,[t],168 if hold else 1)

        hold = [entry(i,hold=True) for i in cfg["test_seeds"]]
        arms = {k:[entry(s,j) for j in range(8) for s in cfg["probe_seeds"]]
                for k in ("initial","final","no_location_flow")}
        item = dict(seed=1,period=1,delta=100.,reward=reward(100.,True),terminal=True,risk=True,
                    reason=2,settled=False,packed=code,sha256=hashlib.sha256(bits.tobytes()).hexdigest(),
                    copies=[1]*22,support=[1]*22,tail_calls=0,arrivals=100)
        def read(p):
            if "-train-" in p.name:
                u = int(p.stem[-4:])
                return json.dumps(dict(transitions=[[item]]*(4-int(u%8==0)))).encode()
            if "probes" in p.name:
                return json.dumps(dict(arms=arms)).encode()
            rows = hold if "holdout" in p.name else [
                entry(s) for s in cfg["development_seeds" if "dev" in p.name else "probe_seeds"]]
            return json.dumps(dict(rows=rows,metrics=screen(rows))).encode()

        status = dict(config=cfg,state="done",observer_checks={"1":4},calls=992+4+40+184,
                      planned_max=22792,version=dict(commit="mock"),
                      assessment={"1":assess(hold,hold,cfg["test_seeds"])},
                      sampling={"1":compare_samples(arms,cfg["probe_seeds"])})
        with patch.object(Path,"read_bytes",read):
            report = audit(Path("."),status)
            self.assertEqual(report["conclusion"],"unmet_or_incomplete")
            self.assertEqual(len(report["results"]["1"]["windows"]),16)
            item["reward"] = 0
            with self.assertRaises(AssertionError):
                audit(Path("."),status)
        arms["no_location_flow"][0]["steps"][0]["copies"][1]=2
        with self.assertRaisesRegex(ValueError,"support or count"):
            compare_samples(arms,cfg["probe_seeds"])
