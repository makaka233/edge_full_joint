"""Direct rollout boundary tests with mock environments, never a native step."""
import copy
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
from threading import Barrier, Event
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch

import numpy as np
import torch

from agents.deployment.distribution import Action
from training.deployment_feedback import population_accounting
from training.environment import Report
from training.rollout import direct_rollout, unpack


class FakeEnvironment:
    created = []
    mode = "ordinary"

    def __init__(self, dll, seed, periods, *, occupancy=False):
        assert periods == 168 and occupancy
        self.seed, self.period, self.closed, self.audits = seed, 0, False, 0
        self.current = Report(0., 0, 0, 0, 0., 0., False)
        self.seen = []
        self.created.append(self)

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.closed = True

    def report(self):
        return self.current

    def observe(self):
        return np.full(13160, float(self.period)), min(24, self.period*8)

    def resources(self):
        return np.full(157, float(self.seed))

    def audit(self):
        counts, delay = [0]*8, [0.]*8
        counts[self.seed % 8] = self.current.arrived
        delay[self.seed % 8] = self.current.delay
        return dict(counts=counts, delay=delay, marks=self.current.arrived, fingerprint=self.seed)

    def validate_layout(self, matrix):
        self.audits += 1
        if self.mode == "audit_mutates":
            matrix[0] = np.roll(matrix[0], 1)
        if not matrix.any(1).all():
            raise RuntimeError("native legality rejection")


def fake_observe(env):
    return SimpleNamespace(seed=env.seed, period=env.period, pending=env.current.pending)


def fake_advance(env, action, period, previous):
    assert not env.closed
    assert previous == (env.current.arrived, env.current.area)
    assert period == min(env.period, 168)
    before = env.current.area
    env.seen.append(action.action.tobytes())
    env.period += 1
    done = FakeEnvironment.mode == "settles" and env.period == 170
    risk = int(FakeEnvironment.mode == "risk" and env.seed == 1 and env.period == 1)*2
    arrived = min(env.period, 168)*100
    env.current = Report(env.period*7200., arrived, arrived if done else arrived-1,
                         0 if done else 1, float(env.period)+int(done), 0. if done else 1., done)
    step = dict(report=asdict(env.current), risk=dict(reason=risk, area=env.current.area,
                                                     pending=env.current.pending, time=env.current.time))
    if period < 168 and not risk and not done:
        area = [0.]*8
        area[env.seed % 8] = env.current.area-before
        step["service_area"] = area
    if FakeEnvironment.mode == "advance_mutates":
        action.action[0] = np.roll(action.action[0], 1)
    return step


class TestDirectRollout(TestCase):
    def setUp(self):
        FakeEnvironment.created, FakeEnvironment.mode = [], "ordinary"
        self.samples, self.progress, self.reserved, self.records = [], [], [], []
        self.model, self.illegal = object(), False
        patch("training.rollout.Environment", FakeEnvironment).start()
        patch("training.rollout.observe", fake_observe).start()
        patch("training.rollout.advance", fake_advance).start()
        patch("agents.deployment.distribution.direct_sample", self.sample, create=True).start()
        patch("training.rollout.sample", side_effect=AssertionError("legacy policy called")).start()
        self.addCleanup(patch.stopall)

    def sample(self, model, states, keys):
        assert model is self.model
        self.assertFalse(torch.is_grad_enabled())
        self.samples.append(([(s.seed, s.period, s.pending) for s in states], copy.deepcopy(keys)))
        actions, records = [], []
        for state, key in zip(states, keys, strict=True):
            matrix = np.zeros((22, 32), np.uint8)
            columns = [(i+state.period+key[-1]) % 32 for i in range(22)]
            matrix[np.arange(22), columns] = 1
            if self.illegal:
                matrix.fill(0)
            actions.append(Action(matrix, -3.))
            records.append(dict(quantity=dict(k=[1]*22), location=dict(hosts=columns), old_logp=-3.,
                                arbitrary_json=dict(draw=key[-1], flags=[True, None, "independent"])))
        self.records.extend(records)
        return actions, dict(records=records)

    def run_rollout(self, seeds=(1, 2), horizon=4, draw=0, workers=2):
        with ThreadPoolExecutor(max_workers=workers) as pool:
            return direct_rollout(None, pool, self.model, seeds, horizon, 160, self.reserved.append,
                                  draw=draw, progress=lambda rows:self.progress.append(copy.deepcopy(rows)))

    def test_persistent_queues_all_accounting_and_opaque_policy(self):
        rows, transitions = self.run_rollout(horizon=3)
        self.assertEqual([r["status"] for r in rows], ["window", "window"])
        self.assertEqual([r["calls"] for r in rows], [3, 3])
        self.assertEqual(self.reserved, [2, 2, 2])
        self.assertEqual(len(self.progress), 3)
        self.assertEqual(len(transitions), 6)
        self.assertEqual(self.samples[1][0], [(1, 1, 1), (2, 1, 1)])
        self.assertEqual([t["delta_area"] for t in transitions], [2., 2., 1., 1., 1., 1.])
        self.assertTrue(all(t["delta_arrivals"] == 100 for t in transitions))
        for row, env in zip(rows, FakeEnvironment.created, strict=True):
            self.assertTrue(env.closed)
            self.assertEqual(len(row["transition_indices"]), 3)
            for j, step in enumerate(row["steps"]):
                self.assertEqual(unpack(step["packed"]).tobytes(), env.seen[j])
                self.assertEqual(step["copies"], [1]*22)
                self.assertEqual(len(step["stamp"]), 64)
                self.assertEqual(sum(step["service_arrival_delta"]), 100)
                self.assertEqual(sum(step["service_completed_delay_delta"]), 1.)
                self.assertEqual(step["policy"]["quantity"]["k"], [1]*22)
                self.assertNotIn("tokens", step)
        accounting = population_accounting(rows)
        self.assertEqual(accounting["observed_arrivals"], 600)
        self.assertEqual(accounting["observed_residence_seconds"], 8.)
        self.assertIsNone(accounting["full_population_end_to_end_mean_s"])
        self.records[0]["quantity"]["k"][0] = 99
        self.assertEqual(rows[0]["steps"][0]["policy"]["quantity"]["k"][0], 1)
        self.assertEqual(transitions[0]["policy"]["quantity"]["k"][0], 1)
        self.assertTrue(all("reward" not in t and "return" not in t and "cost" not in t for t in transitions))

    def test_repeated_scene_with_distinct_draws_has_independent_environments(self):
        rows, transitions = self.run_rollout(seeds=[8, 8], horizon=2, draw=[4, 9])
        self.assertEqual(self.samples[0][1], [[160, 8, 0, 4], [160, 8, 0, 9]])
        self.assertEqual([r["draw"] for r in rows], [4, 9])
        self.assertEqual([t["draw"] for t in transitions], [4, 9, 4, 9])
        self.assertNotEqual(rows[0]["steps"][0]["packed"], rows[1]["steps"][0]["packed"])
        self.assertEqual(len(FakeEnvironment.created), 2)

    def test_risk_is_retained_and_stops_only_its_lane(self):
        FakeEnvironment.mode = "risk"
        rows, transitions = self.run_rollout(horizon=3)
        self.assertEqual([r["status"] for r in rows], ["risk", "window"])
        self.assertEqual([r["calls"] for r in rows], [1, 3])
        self.assertEqual(self.reserved, [2, 1, 1])
        self.assertIsNone(transitions[0]["service_area"])
        self.assertEqual(transitions[0]["service_arrival_delta"][1], 100)
        self.assertEqual(transitions[0]["reason"], 2)
        self.assertEqual(population_accounting(rows)["protected_stop_fraction"], .5)
        self.assertEqual(population_accounting(rows)["observed_arrivals"], 400)

    def test_sixteen_paired_lanes_keep_order_and_every_transition(self):
        seeds = [seed for seed in range(20, 28) for _ in range(2)]
        draws = [0, 1]*8
        rows, transitions = self.run_rollout(seeds=seeds, horizon=2, draw=draws, workers=16)
        self.assertEqual(len(rows), 16)
        self.assertEqual(len(FakeEnvironment.created), 16)
        self.assertEqual(len(transitions), 32)
        self.assertEqual(self.reserved, [16, 16])
        self.assertEqual([(r["seed"], r["draw"]) for r in rows], list(zip(seeds, draws)))
        for period in range(2):
            self.assertEqual(self.samples[period][1], [[160, s, period, d] for s, d in zip(seeds, draws)])
            self.assertEqual([(t["seed"], t["draw"]) for t in transitions[16*period:16*(period+1)]],
                             list(zip(seeds, draws)))

    def test_tail_holds_final_action_and_merges_observed_cost_without_resampling(self):
        FakeEnvironment.mode = "settles"
        rows, transitions = self.run_rollout(seeds=[1], horizon=168)
        row = rows[0]
        self.assertEqual((row["status"], row["calls"]), ("settled", 170))
        self.assertEqual(len(self.samples), 168)
        self.assertEqual(len(transitions), 168)
        self.assertEqual(len(self.progress), 170)
        self.assertEqual(len(set(FakeEnvironment.created[0].seen[-3:])), 1)
        self.assertTrue(all(not s["policy_called"] for s in row["steps"][-2:]))
        self.assertEqual(transitions[-1]["period"], 167)
        self.assertEqual(transitions[-1]["delta_area"], 3.)
        self.assertEqual(transitions[-1]["delta_arrivals"], 100)
        self.assertEqual(transitions[-1]["elapsed_seconds"], 3*7200.)
        self.assertEqual(transitions[-1]["seconds"], 170*7200.)
        self.assertIsNone(transitions[-1]["service_area"])
        self.assertEqual(sum(t["delta_area"] for t in transitions), row["area"])
        self.assertIsNotNone(population_accounting(rows)["full_population_end_to_end_mean_s"])

    def test_tail_budget_exhaustion_preserves_unknown_completion(self):
        rows, transitions = self.run_rollout(seeds=[1], horizon=168)
        self.assertEqual((rows[0]["status"], rows[0]["calls"]), ("interrupted", 171))
        self.assertEqual(len(transitions), 168)
        self.assertEqual(len(self.samples), 168)
        self.assertIsNone(rows[0]["delay"])
        self.assertFalse(transitions[-1]["terminal"])
        self.assertEqual(sum(t["delta_area"] for t in transitions), rows[0]["area"])
        self.assertIsNone(population_accounting(rows)["full_population_end_to_end_mean_s"])

    def test_illegal_action_stops_before_execution_without_retry(self):
        self.illegal = True
        with self.assertRaisesRegex(RuntimeError, "native legality"):
            self.run_rollout(horizon=1)
        self.assertEqual(len(self.samples), 1)
        self.assertFalse(self.reserved)
        self.assertTrue(all(not e.seen and e.closed for e in FakeEnvironment.created))

    def test_mutation_is_detected(self):
        for mode in ("audit_mutates", "advance_mutates"):
            with self.subTest(mode=mode):
                FakeEnvironment.mode = mode
                with self.assertRaisesRegex(ArithmeticError, "changed"):
                    self.run_rollout(horizon=1)
                self.assertTrue(all(e.closed for e in FakeEnvironment.created))

    def test_worker_failure_waits_and_keeps_successful_peer_evidence(self):
        barrier, peer_finished = Barrier(2, timeout=3.), Event()
        def worker(env, action, period, previous):
            self.assertTrue(all(e.audits == 1 for e in FakeEnvironment.created))
            barrier.wait()
            if env.seed == 1:
                raise RuntimeError("worker failed")
            Event().wait(.02)
            self.assertTrue(all(not e.closed for e in FakeEnvironment.created))
            step = fake_advance(env, action, period, previous)
            peer_finished.set()
            return step
        with patch("training.rollout.advance", worker):
            with self.assertRaisesRegex(RuntimeError, "worker failed") as caught:
                self.run_rollout(horizon=1)
        self.assertTrue(peer_finished.is_set())
        self.assertTrue(all(e.closed for e in FakeEnvironment.created))
        self.assertEqual(self.progress[-1][1]["calls"], 1)
        self.assertEqual(caught.exception.rollout_rows[1]["arrivals"], 100)

    def test_invalid_inputs_create_no_environment(self):
        for horizon in (0, 169, True, 1.5):
            with self.assertRaises(ValueError):
                self.run_rollout(horizon=horizon)
        for draw in (-1, True, [0], [0, -1], [0, True]):
            with self.assertRaises(ValueError):
                self.run_rollout(draw=draw)
        self.assertFalse(FakeEnvironment.created)
