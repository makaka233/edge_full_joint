"""REBUILD180: synthetic states only. No training, artifacts or native calls."""
import unittest
from unittest.mock import patch

import numpy as np
import torch

from agents.policy180 import Actor, D, N, S, SIGMA, features
from training.assess178 import _check_action
from training.run178 import returns


def observations():
    rng = np.random.default_rng(829)
    stages = np.array([(kind, j, depth, .4 + kind / 8, 15., 25., 2., 6.)
                       for kind, depth in enumerate((2, 3, 3, 3, 3, 3, 3, 2)) for j in range(depth)])
    routes = np.zeros((N, N, 104), np.uint8)
    for i in range(N):
        for j in range(N):
            routes[i, j, (i + np.arange((j - i) % N)) % N] = 1
    obs = dict(history=rng.random((24, N, 8)) * .04, valid=np.ones(24, bool),
               previous=np.eye(S, N), carry=rng.random((S, 136, 4)), residual=rng.random(168),
               stages=stages, nodes=np.column_stack((np.linspace(8, 24, N), np.full(N, 4), np.full(N, 12))),
               routes=routes, links=np.tile([0., 0., 12000.], (104, 1)),
               alpha=rng.random(8), beta=rng.random(8))
    memory = dict(od=rng.random((S, N, N)), boundary_dwell=rng.random(3024),
                  served=rng.random((S, 136)), feedback=rng.random(3296),
                  interference=rng.random((136, S, 2)))
    return obs, memory


class TestRebuild180(unittest.TestCase):
    def setUp(self):
        self.addCleanup(torch.set_num_threads, torch.get_num_threads())
        self.addCleanup(torch.set_rng_state, torch.get_rng_state())
        torch.set_num_threads(1)
        torch.manual_seed(180700)
        self.obs, self.memory = observations()

    def test_replay_legal_orders_and_stop(self):
        for variant in ("gat", "plain"):
            net = Actor(variant)
            net.set_temperature(.18)
            a = net.draw(self.obs, 18, self.memory, sign=-1, categorical_seed=7, cache_physical=True)
            other = net.draw(self.obs, 18, self.memory, sign=-1, categorical_seed=13)
            np.testing.assert_array_equal(a["z"], other["z"])
            self.assertFalse(np.array_equal(a["actions"], other["actions"]))
            b = net.draw(self.obs, 975, self.memory, record=a)
            _check_action(a)
            self.assertTrue(a["x"].any(1).all())
            self.assertTrue((a["x"].T @ self.obs["stages"][:, 6:] <= self.obs["nodes"][:, 1:]).all())
            for k in ("x", "actions", "logz", "logp", "dz", "ds", "dj", "di", "choices", "forced"):
                np.testing.assert_array_equal(a[k], b[k])
            # Extra replicas before all stages have coverage and voluntary STOP.
            # Each host can hold two replicas. At saturation STOP is forced.
            for length in (S, S + 2, 2 * N):
                ids = [j % S * N + j for j in range(min(length, N))]
                ids.extend(((j + 1) % S) * N + j for j in range(length - N))
                target = np.zeros((S, N), np.uint8)
                target.flat[ids] = 1
                for order in [sorted(ids), sorted(ids, reverse=True)]:
                    path = dict(z=np.zeros(D), actions=order + [S*N], x=target)
                    real = net.draw(self.obs, 0, self.memory, record=path)
                    self.assertTrue(np.isfinite(real["logp"]).all())
                    self.assertEqual(real["forced"], length == 2 * N)
                    if length == 2 * N:
                        self.assertEqual(real["logp"][-1], 0.)
                    else:
                        # All S stages can still expand and z_stop = 0.
                        self.assertAlmostEqual(real["logp"][-1], -np.log(S + 1), places=10)
            for actions in ([S*N], [0, 0, S*N], [0, N, 2*N, S*N]):
                with self.assertRaises(ValueError):
                    net.draw(self.obs, 0, self.memory, record=dict(a, actions=actions))

    def test_locally_fitting_move_can_prevent_complete_coverage(self):
        # Only host 0 fits stage 0. A smaller stage fits it too, but choosing
        # it first on that host would make a legal completion impossible.
        self.obs["stages"][0, 6:] = (4, 12)
        self.obs["nodes"][1:, 1:] = (2, 6)
        net = Actor()
        record = dict(z=np.zeros(D), x=np.eye(S, N), actions=[N, S*N])
        with self.assertRaisesRegex(ValueError, "illegal host"):
            net.draw(self.obs, 0, self.memory, record=record)
        record["actions"] = [i*N + i for i in reversed(range(S))] + [S*N]
        ok = net.draw(self.obs, 0, self.memory, record=record)
        _check_action(ok)
        self.assertTrue(np.isfinite(ok["logp"]).all())

    def test_output_scores_and_attention_chain_rule(self):
        # Central differences hold both latent and entire ordered path fixed.
        # Only this numerical check uses double precision in the encoder.
        net = Actor("gat").double()
        net.set_temperature(.37)
        with patch("agents.policy180.tensor", lambda a: torch.as_tensor(a, dtype=torch.float64)):
            a = net.draw(self.obs, 66, self.memory)
            f = features(self.obs, self.memory)
            self.assertAlmostEqual(a["dj"].sum(), 0., places=9)
            np.testing.assert_allclose(a["ds"].sum(1), 0., atol=1.e-10)

            def derivative(p, idx, eps=1.e-5):
                with torch.no_grad():
                    start = p[idx].item()
                    values = []
                    try:
                        for sign in (1, -1):
                            p[idx] = start + sign * eps
                            b = net.draw(self.obs, 66, self.memory, record=a)
                            values.append(b["logz"] + b["logp"].sum())
                    finally:
                        p[idx] = start
                return (values[0] - values[1]) / (2 * eps)

            with torch.no_grad():
                outputs = net(f)
            with patch.object(net, "forward", return_value=outputs):
                for p, key in zip(outputs, ("dz", "ds", "dj", "di")):
                    for channel in (range(3) if key == "di" else (None,)):
                        g = a[key] if channel is None else a[key][..., channel]
                        idx = np.unravel_index(abs(g).argmax(), g.shape)
                        self.assertGreater(abs(g[idx]), 1.e-7)
                        at = idx if channel is None else (*idx, channel)
                        self.assertAlmostEqual(derivative(p, at), g[idx], delta=2.e-7)
            net.score(self.obs, self.memory, a).backward()
            for module in (net.route, net.compete):
                for p in (module.qkv.weight, module.bias[-1].weight):
                    self.assertTrue(torch.isfinite(p.grad).all())
                    idx = np.unravel_index(p.grad.abs().argmax().item(), p.shape)
                    self.assertGreater(abs(p.grad[idx].item()), 1.e-9)
                    self.assertAlmostEqual(derivative(p, idx), p.grad[idx].item(), delta=3.e-7)

    def test_gat_vs_plain(self):
        gat, plain = Actor("gat"), Actor("plain")
        plain.load_state_dict(gat.state_dict())
        f = features(self.obs, self.memory)
        self.assertFalse(torch.equal(gat(f)[1], plain(f)[1]))
        for model in (gat, plain):
            a = model.draw(self.obs, 19, self.memory)
            model.score(self.obs, self.memory, a).backward()
            for layer in (model.route, model.compete):
                self.assertEqual(layer.qkv.weight.grad is None, model is plain)
            self.assertTrue(torch.isfinite(model.site[-1].weight.grad).all())

    def test_cold_coefficients_have_no_descendants(self):
        self.obs["history"].fill(0.)
        self.obs["valid"].fill(False)
        self.obs["previous"].fill(0.)
        net = Actor()
        a = net.draw(self.obs, 33)
        b = net.draw(self.obs, 33, sign=-1)
        np.testing.assert_allclose(a["z"] - b["z"], 2 * SIGMA**2 * a["dz"], atol=1.e-12)
        z = a["z"].copy()
        z[[3, 5, 6, 10, 20, 23]] += 10.
        replay = net.draw(self.obs, 33, record=dict(a, z=z))
        np.testing.assert_array_equal(replay["logp"], a["logp"])

    def test_return_includes_terminal_cost_and_excludes_correlated_sibling(self):
        costs = np.arange(1., 13.).reshape(4, 3)
        tracks = [[dict(y=dict(cost=v, dwell=np.array([v*.25, v*.75]))) for v in row] for row in costs]
        future, adv = returns(tracks)
        g = np.array([[line[t:].sum() for t in range(3)] for line in costs])
        np.testing.assert_allclose(future.sum(-1), g)
        for lane in range(4):
            other = g[2:] if lane < 2 else g[:2]
            np.testing.assert_allclose(adv[lane].sum(-1)*1.e8, g[lane] - other.mean(0))
