"""Cold-start contracts. No simulation advance, weight load or optimizer step."""

import json
from unittest import TestCase
from unittest.mock import patch
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import torch

from agents.deployment.actor import AgentD, State
from agents.deployment.distribution import cardinality_law, choose, catalog, assign_missing, sample
from training.deployment import CONFIG, check_initial, fingerprint, setup
from training.environment import Environment
from training.learning import advantages, objective, feedback, AREA_LIMIT
from training.rollout import Streams, assess, pairing, progress_between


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

    def test_size_mass_is_not_combination_count(self):
        x = torch.zeros(1, 5, requires_grad=True)
        size = torch.tensor([0, 1, 1, 1, 2])
        mask = torch.tensor([[True, True, True, False, True]])
        logit, ok = cardinality_law(torch.zeros(1, 4), x, mask, size)
        torch.testing.assert_close(logit.masked_fill(~ok, -torch.inf).softmax(1),
                                   torch.tensor([[1/3, 1/3, 1/3, 0.]]))
        logit[0, 1].backward()
        torch.testing.assert_close(x.grad, torch.tensor([[0., .5, .5, 0., 0.]]))

    def test_exact_joint_law_and_replay_gradient(self):
        x = torch.tensor([[.3, .7, -.1, 5., 1.]], requires_grad=True)
        k = torch.tensor([0, 1, 1, 1, 2])
        ok = torch.tensor([[True, True, True, False, True]])
        base = torch.tensor([[.1, -.1, .3]])
        logit, valid = cardinality_law(base, x, ok, k)
        paths = []
        for i in (0, 1, 2, 4):
            _, lp = choose(logit, valid, None, k[i:i+1])
            _, lp2 = choose(x, ok & (k == k[i]), None, torch.tensor([i]))
            paths.append((lp+lp2).exp())
        mass = torch.cat(paths)
        exact = (base[0, k]+x[0]-torch.tensor([1.,2.,2.,1.,1.]).log())[ok[0]].softmax(0)
        torch.testing.assert_close(mass, exact)
        torch.testing.assert_close(torch.autograd.grad(mass[1], x, retain_graph=True)[0],
                                   torch.autograd.grad(exact[1], x)[0])
        with self.assertRaises(ArithmeticError):
            choose(x, ok, None, torch.tensor([3]))

    def test_catalog_and_worst_case_collision(self):
        masks, used, sizes, bits = catalog(((1, 2), (2, 1), (2, 2)), 3, 3)
        self.assertEqual(sorted(bits.tolist()), [0, 1, 2, 3, 4])
        self.assertEqual(sizes.max(), 2)
        self.assertTrue((used <= 3).all())
        x = torch.zeros((2,22,32), dtype=torch.bool)
        feasible = torch.ones_like(x)
        feasible[:, :, :10] = False
        def greedy(logits, legal, *args):
            return choose(logits, legal, None)[0]
        placed, conflicts = assign_missing(x, ~x.any(2), feasible, x.float(),
                                             x.float()[..., None], greedy)
        self.assertEqual(conflicts.tolist(), [231, 231])
        self.assertTrue((placed.sum(2) == 1).all())
        self.assertTrue((placed.sum(1) <= 1).all())
        self.assertFalse((placed & ~feasible).any())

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
        single = model.eval().act(obs, valid, frame)
        actions, _ = sample(model, [state]*8)
        np.testing.assert_array_equal(single.action, actions[0].action)
        self.assertAlmostEqual(single.logp, actions[0].logp, places=4)
        frame[32:64] = 1.
        with self.assertRaises(ValueError):
            model.act(obs, valid, frame)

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
        self.assertEqual(set(result.pop("direct")), set(self.cfg["seeds"]))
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
        for delay in (1., 100., 200.):
            self.assertAlmostEqual(sum(feedback(delay, delay, 1, False))*AREA_LIMIT, delay)
        self.assertGreater(sum(feedback(0., 0., 1, True)), sum(feedback(100., 100., 167, True)))
        self.assertAlmostEqual(sum(feedback(100., 100., 1, False))+
                               sum(feedback(300., 400., 168, True)), 1+1/168)

    def test_actor_and_value_gradients_without_update(self):
        model = self.new()
        initial = fingerprint(model)
        state = State.read(*self.inputs(8))
        _, d = sample(model, [state]*4, [[19, i] for i in range(4)])
        rows = [[dict(costs=[v, 0.], terminal=True, risk=False) for v in (.25,.5,.75,0.)]]
        actor, critic, _ = objective([d], rows, torch.zeros(4,3), .95, None, True)
        (actor+critic).backward()
        for name in ("cover", "location", "quantity", "critic", "prefix", "temporal", "network", "chain"):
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
                        risk=dict(reason=int(env == "stopped"), area=110. if tail else 100.))
        calls = []
        with ThreadPoolExecutor(3) as pool:
            streams = Streams(None, pool, self.cfg, calls.append)
            streams.lanes = [("stopped", 11, 0, (0, 0.)), ("live", 12, 2, (50, 50.)),
                             ("final", 13, 167, (70, 90.))]
            raw = sample(model, [state]*3, [[1], [2], [3]])
            raw[1].forecast = None
            with (patch("training.rollout.sample", return_value=raw),
                  patch.object(streams, "states", return_value=[state]*3),
                  patch.object(streams, "reset") as reset,
                  patch("training.rollout.advance", side_effect=reports)):
                _, data = streams.collect(model)
            self.assertEqual([call.args[0] for call in reset.call_args_list], [0, 2])
            self.assertEqual(calls, [3, 1])
            self.assertEqual([v["delta"] for v in data], [100., 50., 20.])
            self.assertLess(data[0]["reward"], -1.)
            self.assertLess(data[1]["reward"], 0.)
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

    def test_exact_static_capacity_certificate(self):
        """Only a mathematical witness. Never visible to the policy or optimizer."""
        dll, cat, _ = setup(self.cfg)
        needs = cat.stages[:, 6:8].astype(int)
        masks, used, size, _ = catalog(tuple(map(tuple, needs.tolist())), 40, 640)
        large = masks[:, needs[:, 0] >= 16].sum(1)
        largest = masks[:, needs[:, 0] == 22].sum(1)
        # Exact local upper bound on copies plus two coverage surcharges.
        price = size+large+largest
        with patch.object(Environment, "step", side_effect=AssertionError("no stepping")):
            for seed in self.cfg["development_seeds"]:
                with Environment(dll, seed, 168, occupancy=True) as env:
                    caps = env.resources()[32:96].reshape(2,32).T.astype(int)
                    upper = sum(price[(used <= torch.tensor(v)).all(1)].max().item() for v in caps)
                    self.assertEqual(upper, 235)
                    self.assertEqual(upper-(needs[:, 0]>=16).sum()-(needs[:, 0]==22).sum(), 225)
                    # Supply a matching lower bound, assembled by RAM and SSD class.
                    x = np.zeros((22,32), np.uint8)
                    x[needs[:,0] == 2] = 1
                    slots = {r:list(np.flatnonzero(caps[:,0] == r)) for r in (26,32,36,40)}
                    for j, host_ram in zip(np.flatnonzero(needs[:,0]>=16),
                                           [26,40,32,32,32,40,40,36], strict=True):
                        host = slots[host_ram].pop()
                        x[j,host] = 1
                        if needs[j,0] == 22 or host_ram == 26:
                            x[2,host] = 0
                    space = caps-x.T@needs
                    slots = [i for i in range(32) if space[i,0] >= 8]
                    for j in np.flatnonzero(needs[:,0] == 8):
                        host = next(i for i in slots if space[i,1] >= needs[j,1])
                        slots.remove(host)
                        x[j,host] = 1
                    x[1,slots] = 1
                    self.assertTrue(x.any(1).all())
                    self.assertEqual(x.sum(), 225)
                    env.validate_layout(x)
                    self.assertEqual(env.report().time, 0.)

    def test_capacity_history_by_resource_class(self):
        # Static counting only. No deployment matrices or policy actions are returned.
        # Equal-resource stage IDs can be assigned cyclically within each class.
        import itertools
        old = [(3,24,192),(6,32,256),(3,40,384),(4,16,384),(8,20,448),(4,24,640),(4,40,640)]
        current = [(3,24,256),(6,26,256),(3,32,384),(4,24,384),(8,24,424),(4,24,640),(1,36,640),(3,40,640)]
        multiplicity = np.array([3,3,2,3,3,2,6])
        dims = tuple(multiplicity+1)
        states = np.array(list(itertools.product(*(range(v) for v in dims))))
        need = np.array([[16,18],[20,22],[22,24],[8,232],[8,296],[8,328],[2,4]])
        actual, count = np.unique(self.cat.stages[:,6:8], axis=0, return_counts=True)
        self.assertEqual(dict(zip(map(tuple, actual), count)), dict(zip(map(tuple, need), multiplicity)))
        for version, profile, maximum in ((109,old,[222,47]),(110,old,[222,56]),(111,current,[225,68])):
            req = need.copy()
            if version == 109:
                req[0], req[3] = [18,20], [8,264]
            best = np.full((len(states),2), -1000)
            best[0] = 0
            for n, ram, ssd in profile:
                legal = states[((states@req) <= [ram,ssd]).all(1)]
                choices = np.column_stack([legal.sum(1), legal[:,:6].sum(1)])
                dest = np.minimum(states[:,None]+legal, multiplicity)
                index = np.ravel_multi_index(tuple(dest.transpose(2,0,1)), dims)
                for _ in range(n):
                    values = best[:,None]+choices
                    np.maximum.at(best,index,values)
            self.assertEqual(best[-1].tolist(), maximum)
