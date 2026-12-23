"""Cold-start contracts. No simulation advance, weight load or optimizer step."""
import itertools
import json
from unittest import TestCase
from unittest.mock import patch
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import torch

from agents.deployment.actor import AgentD, State
from agents.deployment.distribution import count_log_probs, sample, sample_subset, subset_tables
from training.deployment import CONFIG, check_initial, fingerprint, setup
from training.environment import Environment
from training.deployment_feedback import NOMINAL
from training.learning import advantages, objective, reward
from training.rollout import Streams, assess, pairing, progress_between


class TestPopulationAccounting(TestCase):
    @staticmethod
    def row(status, arrived, completed, delay, age):
        pending = arrived-completed
        count = 168 if status == "settled" else 1
        steps = []
        for i in range(1, count+1):
            final = i == count
            n = arrived if final else 0
            c = completed if final else 0
            p = pending if final else 0
            d, g = (delay, age) if final else (0., 0.)
            report = dict(arrived=n, completed=c, pending=p, delay=d, age=g,
                          time=i*7200., done=final and status == "settled")
            risk = dict(time=i*7200., area=d+g, pending=p,
                        reason=2 if final and status == "risk" else 0)
            steps.append(dict(report=report, risk=risk))
        return dict(status=status, arrivals=arrived, pending=pending, area=delay+age,
                    steps=steps)

    def test_failure_and_unfinished_requests_remain_in_population(self):
        from training.deployment_feedback import population_accounting
        good = self.row("settled", 100, 100, 20., 0.)
        bad = self.row("risk", 100, 10, 30., 9000.)
        result = population_accounting([good, bad])
        self.assertEqual(result["observed_arrivals"], 200)
        self.assertEqual(result["pending"], 90)
        self.assertEqual(result["observed_residence_per_arrival_s"], 45.25)
        self.assertEqual(result["protected_stop_fraction"], .5)
        self.assertAlmostEqual(result["completed_requests_mean_s"], 50/110)
        self.assertIsNone(result["full_population_end_to_end_mean_s"])
        self.assertIsNone(result["request_delay_quantiles_s"])
        # Even zero unfinished requests at a short window is not two-week settlement.
        window = self.row("window", 100, 100, 20., 0.)
        self.assertIsNone(population_accounting([window])["full_population_end_to_end_mean_s"])

    def test_complete_request_weighting_and_conservation(self):
        from training.deployment_feedback import population_accounting
        small = self.row("settled", 10, 10, 10., 0.)
        large = self.row("settled", 100, 100, 20., 0.)
        result = population_accounting([small, large])
        self.assertAlmostEqual(result["full_population_end_to_end_mean_s"], 30/110)
        self.assertNotEqual(result["full_population_end_to_end_mean_s"], .6)
        large["steps"][-1]["report"]["age"] = 1.
        with self.assertRaisesRegex(ValueError, "inconsistent"):
            population_accounting([small, large])

    def test_short_or_risk_trajectory_cannot_claim_full_end_to_end_latency(self):
        from training.deployment_feedback import population_accounting
        short = self.row("window", 100, 100, 20., 0.)
        short["status"] = "settled"
        short["steps"][-1]["report"]["done"] = True
        with self.assertRaisesRegex(ValueError, "false settlement"):
            population_accounting([short])
        failed = self.row("risk", 100, 100, 20., 0.)
        failed["status"] = "settled"
        with self.assertRaisesRegex(ValueError, "outcome label"):
            population_accounting([failed])


class TestDeployment(TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cfg = json.loads(CONFIG.read_bytes())
        _, cls.cat, cls.routes = setup(cls.cfg)

    def new(self, seed=101):
        return AgentD(self.cat, self.routes, seed)

    def inputs(self, valid=0):
        frame = np.ones(157)
        frame[:32] = np.linspace(10, 30, 32)
        frame[32:64] = [24]*16 + [32]*16
        frame[64:96] = [256]*9 + [424]*23
        obs = np.zeros(13160)
        obs[:256] = np.linspace(.05, 1., 256)
        return obs, valid, frame

    def test_cold_start(self):
        a, b = self.new(), self.new(102)
        self.assertNotEqual(fingerprint(a), fingerprint(b))
        self.assertEqual(fingerprint(a), fingerprint(self.new()))
        self.assertFalse(torch.optim.Adam(a.parameters()).state)

    def test_count_direct_categories_and_tail_gradient(self):
        limit = torch.tensor([1,2,20,32])
        logits = torch.zeros(len(limit),32,requires_grad=True)
        logp = count_log_probs(logits,limit)
        for i,n in enumerate(limit.tolist()):
            torch.testing.assert_close(logp[i,:n].exp(),torch.ones(n,dtype=torch.double)/n)
            self.assertEqual(logp[i,n:].exp().sum(),0.)
        logp[-1,-1].backward()
        self.assertAlmostEqual(logits.grad[-1,-1].item(),31/32)
        with self.assertRaises(ValueError):
            count_log_probs(logits,torch.zeros_like(limit))

    def test_subset_likelihood_and_gradients(self):
        x = torch.tensor([[.4, .9, -.1, -.3, 1.]], dtype=torch.double, requires_grad=True)
        legal = torch.tensor([[True, False, True, True, True]])
        for k in range(5):
            scores, w, table = subset_tables(x, legal, k)
            choices = list(itertools.combinations([0, 2, 3, 4], k))
            exact = torch.stack([w[0, list(c)].prod() for c in choices]).sum()
            torch.testing.assert_close(table[0,-1,k], exact)
            chosen, lp = sample_subset(x, legal, torch.tensor([k]), torch.full_like(x, .4))
            self.assertEqual(chosen.sum(), k)
            self.assertFalse(chosen[0, 1])
            expected = (scores*chosen).sum() - exact.log()
            torch.testing.assert_close(lp[0], expected)
            torch.testing.assert_close(torch.autograd.grad(lp.sum(), x, retain_graph=True)[0],
                                       torch.autograd.grad(expected, x)[0])

    def test_subset_mixture_interactions(self):
        from agents.deployment.distribution import mixture_likelihood
        sets = torch.tensor([[int(j in pair) for j in range(4)]
                             for pair in itertools.combinations(range(4),2)],dtype=torch.bool)
        raw = torch.tensor([[3.,3.,-3.,-3.],[-3.,-3.,3.,3.]],requires_grad=True)
        gate = torch.tensor([.1,-.1],requires_grad=True)
        logp = mixture_likelihood(raw.expand(6,-1,-1),torch.ones_like(sets),
                                  torch.full((6,),2),sets,gate.expand(6,-1))
        expected = (sets.double()@(6*(raw.double()/6).tanh()).T).softmax(0)@gate.double().softmax(0)
        torch.testing.assert_close(logp.exp(),expected)
        self.assertGreater(float((logp[0]+logp[5]-logp[1]-logp[4]).detach()),1.)
        grad = torch.autograd.grad(logp[0],(raw,gate),retain_graph=True)
        ref = torch.autograd.grad(expected[0].log(),(raw,gate))
        for observed,want in zip(grad,ref):
            torch.testing.assert_close(observed,want)

    def test_subset_sampler_uniform_exact_grid(self):
        # Conditional probabilities for two of four equal weights divide 12.
        grid = torch.tensor(list(itertools.product(range(12), repeat=3))).double()/12 + 1./24
        draws = torch.cat([torch.zeros(len(grid),1), grid], 1)
        chosen, lp = sample_subset(torch.zeros_like(draws), torch.ones_like(draws).bool(),
                                   torch.full((len(grid),), 2), draws)
        _, counts = torch.unique(chosen, dim=0, return_counts=True)
        self.assertEqual(len(counts), 6)
        self.assertTrue((counts == len(grid)//6).all())
        np.testing.assert_allclose(lp.exp(), 1/6)

    def test_single_draw_and_constraints(self):
        model = self.new()
        obs, valid, frame = self.inputs()
        state = State.read(obs, valid, frame)
        actions, d = sample(model, [state]*8, [[23, i] for i in range(8)])
        self.assertTrue(torch.isfinite(d.logp).all())
        for a in actions:
            self.assertTrue(a.action.any(1).all())
            self.assertTrue((a.action.T @ model.need <= state.caps).all())
            self.assertLessEqual(a.logp, 0)
        single = model.eval().act(obs, valid, frame, [23, 0])
        np.testing.assert_array_equal(single.action, actions[0].action)
        self.assertAlmostEqual(single.logp, actions[0].logp, places=4)
        frame[32:64] = 1.
        with self.assertRaises(ValueError):
            model.act(obs, valid, frame, [23, 0])

    def test_observation_padding_and_order(self):
        obs, valid, frame = self.inputs(2)
        obs[256:512] = 2.
        a = State.read(obs, valid, frame)
        np.testing.assert_allclose(a.history[0, :, :, 0], np.log(3))
        obs[512:6144] = 5.
        b = State.read(obs, valid, frame)
        np.testing.assert_array_equal(a.history, b.history)
        self.assertEqual(State.read(obs, 0, frame).history.sum(), 0)

    def test_native_initial_observations_and_layouts(self):
        with patch.object(Environment, "step", side_effect=AssertionError("no stepping")):
            result = check_initial(self.cfg, setup(self.cfg))
        self.assertEqual(len(result.pop('raw')),2)
        self.assertEqual(result, dict(scenes=8, layouts=16, simulation_seconds=0))

    def test_missing_history_is_not_a_measurement(self):
        for valid in (0, 8, 16, 24):
            with self.subTest(valid=valid):
                obs, _, frame = self.inputs(valid)
                reference = State.read(obs, valid, frame)
                for offset in (0, 7016):
                    obs[offset+256*valid:offset+6144] = np.nan
                if valid == 0:
                    obs[6144:6848] = np.nan
                state = State.read(obs, valid, frame)
                np.testing.assert_array_equal(state.history, reference.history)
                np.testing.assert_array_equal(state.previous, reference.previous)
                self.assertEqual(state.valid, valid)

    def test_nonfinite_live_inputs_still_rejected(self):
        for valid in (0, 8, 16, 24):
            indices = [6848, 6911, 6912, 7015]
            if valid:
                indices.extend([0, valid*256-1, 6144, 6847, 7016, 7016+valid*256-1])
            for i in indices:
                with self.subTest(valid=valid, index=i):
                    obs, _, frame = self.inputs(valid)
                    obs[i] = np.nan
                    with self.assertRaises(ValueError):
                        State.read(obs, valid, frame)
        obs, _, frame = self.inputs(0)
        frame[112] = np.inf
        with self.assertRaises(ValueError):
            State.read(obs, 0, frame)

    def test_terminal_cuts_bootstrap(self):
        r = torch.tensor([[1., 0.], [2., 3.]])
        t = torch.tensor([[True, False], [False, True]])
        a = advantages(r, torch.zeros_like(r), t, torch.tensor([4., 5.]), .5, 1.)
        torch.testing.assert_close(a, torch.tensor([[1., 1.5], [4., 3.]]))
        self.assertEqual(reward(.5*NOMINAL,True),0.)
        self.assertGreater(reward(.2*NOMINAL, False), reward(NOMINAL, False))

    def test_actor_and_value_gradients_without_update(self):
        model = self.new()
        initial = fingerprint(model)
        state = State.read(*self.inputs(8))
        _, d = sample(model, [state]*4, [[19, i] for i in range(4)])
        r = torch.tensor([[.25, .5, .75, 0.]])
        loss, _, _ = objective([d], r, torch.ones_like(r).bool(), torch.zeros(4), self.cfg)
        loss.backward()
        for name in ("anchor", "location", "quantity", "critic", "temporal", "network", "chain"):
            norm = sum(p.grad.norm().item() for p in getattr(model, name).parameters())
            self.assertTrue(0 < norm < float("inf"), name)
        self.assertEqual(initial, fingerprint(model))

    def test_episode_boundary_preserves_other_lanes_and_charges_tail(self):
        # Fabricated reports only. Never instantiate or call a simulation DLL environment.
        model = self.new()
        state = State.read(*self.inputs(8))
        def reports(env, action, period, before):
            tail = period == 168
            return dict(report=dict(arrived=100, pending=0 if tail else 2, done=tail),
                        risk=dict(high=0., reason=int(env == "stopped"), area=110. if tail else 100.))
        calls = []
        with ThreadPoolExecutor(3) as pool:
            streams = Streams(None, pool, dict(self.cfg,lanes=3), calls.append)
            streams.lanes = [("stopped", 11, 0, (0, 0.)), ("live", 12, 2, (50, 50.)),
                             ("final", 13, 167, (70, 90.))]
            with (patch.object(streams, "states", return_value=[state]*3),
                  patch.object(streams, "reset") as reset,
                  patch("training.rollout.advance", side_effect=reports)):
                _, data = streams.collect(model)
            self.assertEqual([call.args[0] for call in reset.call_args_list], [0, 2])
            self.assertEqual(calls, [3, 1])
            self.assertEqual([v["delta"] for v in data], [100., 50., 20.])
            self.assertEqual(data[0]["reward"],reward(100,True))
            self.assertEqual(data[1]["reward"],reward(50,False))
            self.assertTrue(data[2]["settled"])
            self.assertEqual(streams.lanes[1], ("live", 12, 3, (100, 100.)))

    def test_development_diagnostics(self):
        def row(seed, ms, hosts, risk=False):
            x = np.zeros((22, 32), np.uint8)
            x[0, hosts] = 1
            step = dict(stamp="a", fingerprint=11, report=dict(time=1, arrived=5),
                        packed=np.packbits(x).tobytes().hex())
            return dict(seed=seed, steps=[step], sum_s=ms/1000,
                        status="risk" if risk else "window")
        a = [row(1, 600, [0, 1]), row(2, 1200, [2]), row(3, 300, [1])]
        b = [row(1, 350, [1, 4, 5]), row(2, 600, [1]), row(3, 100, [1], True)]
        result = progress_between(a, b)
        self.assertEqual(result["excluded"], 1)
        self.assertEqual(result["full"]["pairs"], 2)
        self.assertEqual(result["both_under_one"], dict(
            pairs=1, faster=1, median_gain_ms=250., mean_count_change=1., mean_relocated=1.))

    def test_no_unavailable_features_or_gradient_through_bootstrap(self):
        model = self.new()
        a = State.read(*self.inputs(8))
        obs, valid, frame = self.inputs(8)
        obs[:256] = obs[:256][::-1]
        b = State.read(obs, valid, frame)
        x, _ = model([a, b])
        self.assertFalse(torch.allclose(x[0], x[1]))
        values = torch.ones(1, 2, requires_grad=True)
        adv = advantages(values.detach(), values, torch.tensor([[True, False]]),
                         torch.ones(2, requires_grad=True), .9, .9)
        self.assertFalse(adv.requires_grad)

    def test_missing_pairs_and_exogenous_mismatch(self):
        seeds = self.cfg["test_seeds"]
        def rows(d):
            return [dict(seed=s, status="settled", steps=[], area=d*10, arrivals=10, delay=d)
                    for s in seeds]
        a, b = rows(.4), rows(.35)
        self.assertEqual(assess(a, b, seeds)["verdict"], "passed")
        a[1]["status"] = "risk"
        self.assertEqual(assess(a, b, seeds)["verdict"], "incomplete_pairs")
        b[2]["status"] = "risk"
        self.assertEqual(assess(a, b, seeds)["verdict"], "failed")
        row = dict(stamp="a", fingerprint=1, report=dict(time=7200, arrived=20))
        with self.assertRaises(AssertionError):
            pairing([(1, [row]), (1, [dict(row, fingerprint=2)])])
