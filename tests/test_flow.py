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
        self.model = AgentD(*self.devices[1:], self.cfg["seeds"][0])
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

    def test_whole_layout_changes_predictions_and_replay_matches(self):
        states = self.states(2)
        x, _ = self.model(states)
        inp = self.model.traffic.prepare(states, x)
        prefix = torch.zeros((2, 22, 32), dtype=torch.bool)
        # Synthetic change in another business only. Check representation, not performance.
        f = self.model.traffic.features(inp, prefix)
        prefix[:, 2, 1] = True
        changed = self.model.traffic.features(inp, prefix)
        self.assertFalse(torch.allclose(f, changed))
        self.assertFalse(f.requires_grad)
        draw = [[17], [19]]
        actions, d = sample(self.model, states, draw)
        self.assertIsNotNone(d.forecast)
        baseline, ref = sample(self.model, states, replay=d.choices)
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
                        risk=dict(reason=0, area=before[1]+5000*(period+1)))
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
            result, pending = update(self.model, opt, batch, states, self.cfg)
            self.assertEqual(result["credited"], 24)
            self.assertIsNotNone(pending)
            batch = [streams.collect(self.model) for _ in range(3)]
            last, pending = update(self.model, opt, batch, states, self.cfg, pending, True)
            self.assertEqual(last["credited"], 32)
            self.assertEqual(last["deferred_weight"], 1)
            self.assertIsNone(pending)
        self.assertEqual(blocked.call_count, 2)
        self.assertEqual(calls, [8]*7)
        self.assertEqual(initial, fingerprint(self.model))
        self.assertFalse(opt.state)
        for key in ("interactions", "traffic", "cover", "quantity", "location", "network", "chain"):
            self.assertGreater(result["grad_by_head"][key], 0)
        self.assertGreater(self.model.traffic.demand[0].weight.grad.norm(), 0)
        self.assertGreater(self.model.traffic.routing[0].weight.grad.norm(), 0)
        self.assertGreater(self.model.traffic.contention[0].weight.grad.norm(), 0)
        self.assertIn("choices", batch[-1][1][0])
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

    def test_own_choice_excluded_from_peer_baseline(self):
        from torch import nn
        h = torch.zeros(1, 3, 24)
        counts = torch.ones(1, 3)
        events = torch.zeros(1, 3, 32)
        # Expose the exact inputs, without changing or training any weights.
        with patch.object(self.model, "prefix", nn.Identity()):
            a = self.model.baseline(h, 1, counts, counts, events)
            events[:, 1, 5] = 1.
            b = self.model.baseline(h, 1, counts, counts, events)
        torch.testing.assert_close(a[:, 1], b[:, 1])
        self.assertFalse(torch.equal(a[:, 0], b[:, 0]))

    def test_audit_rebuilds_episode_from_steps_and_rejects_changed_rewards(self):
        from pathlib import Path
        from training.flow_checks import audit
        from training.deployment import planned_calls
        from training.learning import feedback
        from training.rollout import assess, summarize, screen
        self.assertEqual(planned_calls(self.cfg), 22712)
        ids = self.cfg["probe_seeds"]
        def row(seed, rep=0, stop=False):
            r = dict(arrived=10, completed=10, pending=0, delay=6., age=0.,
                     time=3600 if stop else 7200, done=False)
            f = dict(reason=2 if stop else 0, pending=0, area=6., time=r["time"])
            return summarize(seed, rep, [dict(report=r, risk=f, stamp="a", fingerprint=1)],
                             168 if stop else 1)
        held = [row(s, stop=True) for s in self.cfg["test_seeds"]]
        dev = [row(s) for s in self.cfg["development_seeds"]]
        draws = [row(s, rep) for rep in range(8) for s in ids]
        cfg = dict(self.cfg, seeds=[1], updates=16, lanes=1, horizon=1, checkpoints=[16])
        totals = assess(held, held, cfg["test_seeds"])
        meta = dict(config=cfg, version=dict(commit="test"), calls=1, state="done", planned_max=22712,
                    assessment={"1": totals}, decoder_comparison={"1": dict(first=dict(before=[8]*8, after=[8]*8, initial_rate=1., final_rate=1.))},
                    evidence={"1": dict(training=[dict(reward=-2., observed_s=.6)])})
        costs = feedback(6., 6., 1, True)
        grid = np.eye(22,32,dtype=np.uint8)
        item = dict(delta=6., seed=10, period=1, risk=True, reason=2, arrivals=10, terminal=True,
                    reward=-2., costs=costs, packed=np.packbits(grid).tobytes().hex(), copies=[1]*22)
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
                data = dict(metrics=dict(credited_total=4*k-k//8-int(k<16)), transitions=[[item]]*n)
            return json.dumps(data).encode()
        with patch.object(Path, "read_bytes", record):
            result = audit(Path("."), meta)
            self.assertEqual(result["seeds"]["1"]["verdict"]["verdict"], "failed")
            from training.flow_checks import curves
            self.assertEqual(result["conclusion"], "unmet_or_incomplete")
            self.assertIn("no_improvement_in_sampled_success", result["seeds"]["1"]["concerns"])
            self.assertEqual(curves(result).count("<svg"), 6)
            item["reward"] = 0.
            with self.assertRaisesRegex(ValueError, "reward"):
                audit(Path("."), meta)
