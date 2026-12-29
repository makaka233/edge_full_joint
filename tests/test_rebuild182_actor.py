"""REBUILD182 policy checks. Synthetic inputs only, with no native runs or training."""
import unittest
from unittest.mock import patch

import numpy as np
import torch

from agents.policy182 import Actor, D, N, Prefix, S, SIGMA, features
from agents.reach178 import Reach
from training.assess178 import _check_action


def observations():
    rng = np.random.default_rng(182713)
    # 52 bidirectional links. Each direction has its own physical queue.
    pairs = [(i, (i + 1) % N) for i in range(N)] + [(i, (i + 7) % N) for i in range(20)]
    links = np.array([(a, b, w) for (i, j), w in zip(pairs, rng.uniform(7000, 13000, 52))
                      for a, b in ((i, j), (j, i))])
    routes = np.zeros((N, N, 104), np.uint8)
    dist = np.full((N, N), np.inf)
    np.fill_diagonal(dist, 0.)
    for e, (i, j, w) in enumerate(links):
        dist[int(i), int(j)] = 1./w
        routes[int(i), int(j), e] = 1
    for k in range(N):
        via = dist[:, k:k+1] + dist[k:k+1, :]
        take = via < dist
        routes[take] = (routes[:, k:k+1] | routes[k:k+1])[take]
        dist[take] = via[take]
    # One possible accelerator family draw with eight of each family.
    family = rng.permutation(N) // 8
    factor = np.stack([rng.permutation([.25, .625, 1., 1.])[family] for _ in range(S)])
    stages = []
    for kind, depth in enumerate((2, 3, 3, 3, 3, 3, 3, 2)):
        data = rng.uniform(3., 97., depth+1)
        for i in range(depth):
            stages.append((kind, i, depth, rng.uniform(.2, 1.5), data[i], data[i+1], 2., 6.))
    state = dict(stages=np.array(stages), factor=factor, links=links, routes=routes,
                 nodes=np.column_stack((rng.uniform(10, 35, N), np.full(N, 4), np.full(N, 12))),
                 history=rng.random((24, N, 8)), valid=np.ones(24, bool),
                 carry=rng.random((S, 136, 4)), residual=rng.random(168), previous=np.eye(S, N),
                 alpha=rng.uniform(.85, 1.15, 8), beta=rng.uniform(.9, 1.1, 8))
    prev = dict(od=rng.integers(0, 700, (S, N, N)), boundary_dwell=rng.random(3024),
                served=rng.random((S, 136)), feedback=rng.random(3296),
                interference=rng.random((136, S, 2)))
    return state, prev


def full_load(s, x, rates, logits):
    """Build every conditional dispatch and propagate all chains from scratch.

    Does not call Prefix or features. The fixture uses logits within a span
    of 60, so an ordinary restricted softmax equals the model's clipped one.
    """
    allowed = x.astype(bool) | ~x.any(1, keepdims=True)
    score = np.where(allowed[:, None, :], logits, -np.inf)
    p = np.exp(score - score.max(2, keepdims=True))
    p /= p.sum(2, keepdims=True)
    stage = s["stages"]
    count = np.empty((S, N))
    traffic = np.zeros((N, N))
    for k, (service, index, *_) in enumerate(stage):
        source = rates[int(service)] if index == 0 else count[k-1]
        dispatched = source[:, None] * p[k]
        count[k] = dispatched.sum(0)
        traffic += dispatched * stage[k, 4]
    cpu = (count * stage[:, 3:4] * s["factor"]).sum(0) / s["nodes"][:, 0]
    wire = np.einsum("oj,oje->e", traffic, s["routes"]) / s["links"][:, 2]
    return cpu, wire, count, p


class TestRebuild182Actor(unittest.TestCase):
    def setUp(self):
        self.addCleanup(torch.set_num_threads, torch.get_num_threads())
        self.addCleanup(torch.set_rng_state, torch.get_rng_state())
        torch.set_num_threads(1)
        torch.manual_seed(182914)
        self.s, self.prev = observations()

    def test_every_legal_margin_against_full_directed_recomputation(self):
        s = self.s
        self.assertTrue(s["routes"].any((0, 1)).all())
        rng = np.random.default_rng(182804)
        rates = rng.random((8, N))
        rates[7] = 0.  # Exercise the empty origin case.
        logits = rng.uniform(-4., 4., (S, N, N))
        graph = Prefix(s, features(s, self.prev), rates, logits)
        space = Reach(s["stages"], s["nodes"])
        x = np.zeros((S, N), np.uint8)
        compared = 0
        for step in range(53):
            allowed = space.allowed(x)
            if step in (0, 13, 36, 52):
                with self.subTest(step=step):
                    self.assertEqual(bool(x.any(1).all()), step == 52)
                    u, v, _, p = full_load(s, x, rates, logits)
                    np.testing.assert_allclose(graph.stage_cpu.sum(0), u, atol=1.e-12)
                    np.testing.assert_allclose(graph.stage_bw.sum(0), v, atol=1.e-12)
                    np.testing.assert_allclose(graph.p, p, atol=1.e-12)
                    for i in np.flatnonzero(allowed.any(1)):
                        margins = graph.margins(i)
                        svc, index, depth = s["stages"][i, :3].astype(int)
                        n = max(rates[svc].sum(), 1.e-6)
                        hosts = np.flatnonzero(allowed[i])
                        expected = []
                        for j in hosts:
                            other = x.copy()
                            other[i, j] = 1
                            a, b, count, prob = full_load(s, other, rates, logits)
                            following = (prob[i+1, j, j]*s["stages"][i, 5]/100
                                         if index+1 < depth else 0.)
                            expected.append([(a.sum()-u.sum())*20/n, (b.sum()-v.sum())*20/n,
                                             a@a-u@u, b@b-v@v, a.max()-u.max(), b.max()-v.max(),
                                             count[i, j]/n, following])
                        np.testing.assert_allclose(margins[hosts], np.arcsinh(expected),
                                                   atol=2.e-11, rtol=2.e-11, err_msg=f"stage {i}")
                        compared += len(hosts)
            if step == 52:
                break
            # Keep one active chain incomplete until multiple prefixes have
            # extra copies elsewhere, then fill the remaining missing rows.
            if step < 36:
                allowed[14] = False
            elif not x.any(1).all():
                allowed[x.any(1)] = False
            i, j = rng.choice(np.argwhere(allowed))
            x[i, j] = 1
            graph.put(i, j, x)
        self.assertGreater(compared, 1600)

    def test_masks_trajectory_replay_and_controls(self):
        s, prev = self.s, self.prev
        graph, shared = Actor(), Actor("shared")
        for net in (graph, shared):
            net.set_temperature(.18)
            a = net.draw(s, 712, prev, sign=-1, categorical_seed=4, cache_physical=True)
            b = net.draw(s, 811, prev, record=a)
            _check_action(a)
            self.assertTrue(a["x"].any(1).all())
            self.assertTrue((a["x"].T @ s["stages"][:, 6:] <= s["nodes"][:, 1:]).all())
            for k in ("x", "actions", "logz", "logp", "z", "choices", "forced", "dz", "dj", "ds", "dg"):
                np.testing.assert_array_equal(a[k], b[k])
            for sequence in ([S*N], [0, 0, S*N], [0, N, 2*N, S*N]):
                with self.assertRaises(ValueError):
                    net.draw(s, 0, prev, record=dict(a, actions=sequence))
        # Frozen controls affect inputs/outputs only, keeping physical state intact.
        graph.ablate = "base"
        with torch.no_grad():
            shared.base.copy_(graph.base)
        a = graph.draw(s, 912, prev)
        b = shared.draw(s, 912, prev)
        np.testing.assert_array_equal(a["logp"], b["logp"])
        graph.ablate = "history"
        a = graph.draw(s, 81, prev)
        graph.ablate = "none"
        blank = dict(s, history=np.zeros_like(s["history"]), valid=np.zeros_like(s["valid"]))
        b = graph.draw(blank, 81, prev)
        np.testing.assert_array_equal(a["logp"], b["logp"])
        self.assertTrue(s["valid"].all())
        self.assertTrue(s["history"].any())
        # All slots filled, with redundant replicas chosen before full coverage.
        ids = [(i % S)*N+i for i in range(N)] + [((i+1) % S)*N+i for i in range(N)]
        target = np.zeros((S, N), np.uint8)
        target.flat[ids] = 1
        path = dict(x=target, actions=sorted(ids)+[S*N], z=np.zeros(D))
        forced = graph.draw(s, 0, prev, record=path)
        self.assertTrue(forced["forced"])
        self.assertEqual(forced["logp"][-1], 0.)
        # Host zero is now the unique home for stage zero. A locally fitting
        # allocation of stage one there must be masked before its selection.
        s["stages"][0, 6:] = (4, 12)
        s["nodes"][1:, 1:] = (2, 6)
        with self.assertRaisesRegex(ValueError, "illegal host"):
            graph.draw(s, 0, prev, record=dict(path, actions=[N, S*N]))
        path.update(x=np.eye(S, N), actions=[i*N+i for i in reversed(range(S))]+[S*N])
        _check_action(graph.draw(s, 0, prev, record=path))

    def test_policy_gradient_and_stop_on_fixed_path(self):
        net = Actor().double()
        temp = .47
        net.set_temperature(temp)
        s, prev = self.s, self.prev
        # Two legal continues followed by voluntary STOP. Every stage can
        # expand at every eligible prefix, so the STOP probability is known.
        ids = [i*N+i for i in range(S)] + [S, N+S+1]
        target = np.zeros((S, N), np.uint8)
        target.flat[ids] = 1
        z = net.base.detach().numpy() + np.linspace(-1., 1., D) * (SIGMA * temp)
        record = dict(x=target, actions=ids+[S*N], z=z)
        with patch("agents.policy182.tensor", lambda a: torch.as_tensor(a, dtype=torch.float64)):
            a = net.draw(s, 11, prev, record=record)
            _check_action(a)
            self.assertFalse(a["forced"])
            self.assertAlmostEqual(a["dj"].sum(), 0., places=10)
            np.testing.assert_allclose(a["ds"].sum(1), 0., atol=1.e-11)

            def central(p, at, conditional=False):
                with torch.no_grad():
                    old = float(p[at])
                    eps = 1.e-5
                    costs = []
                    try:
                        for direction in (1, -1):
                            p[at] = old + direction*eps
                            b = net.draw(s, 11, prev, record=record)
                            costs.append(b["logp"].sum() + (0. if conditional else b["logz"]))
                    finally:
                        p[at] = old
                    return (costs[0] - costs[1])/(2*eps)

            prob = 1./(1. + S*np.exp(-z[22]/temp))
            self.assertAlmostEqual(a["logp"][-1], np.log(prob), places=10)
            self.assertAlmostEqual(central(z, 22, True), (1.-3*prob)/temp, delta=1.e-7)
            # Differentiate the stage/site outputs at fixed latent and path.
            with torch.no_grad():
                local = net.local(s, features(s, prev))
            with patch.object(net, "local", return_value=local):
                for p, key in zip(local, ("ds", "dj")):
                    g = a[key]
                    at = np.unravel_index(np.abs(g).argmax(), g.shape)
                    self.assertGreater(abs(g[at]), 1.e-6)
                    self.assertAlmostEqual(central(p, at), g[at], delta=1.e-7)
            net.score(s, prev, a).backward()
            # Traffic parameters are held fixed during the policy score.
            self.assertTrue(all(p.grad is None for p in net.traffic.parameters()))
            for p in (net.identity, net.node[0].weight, net.head[-1].weight):
                self.assertTrue(torch.isfinite(p.grad).all())
                at = np.unravel_index(p.grad.abs().argmax().item(), p.shape)
                self.assertGreater(abs(p.grad[at].item()), 1.e-9)
                self.assertAlmostEqual(central(p, at), p.grad[at].item(), delta=2.e-7)
            for p in (net.base, net.marginal):
                for i, grad in enumerate(p.grad):
                    with self.subTest(parameter="gaussian" if p is net.base else "graph", k=i):
                        self.assertAlmostEqual(central(p, i), grad.item(), delta=2.e-7)

    def test_traffic_supervision_gradients(self):
        net = Actor().double()
        x = np.eye(S, N, dtype=np.uint8)
        x[np.arange(S), np.arange(S)+1] = 1
        self.assertTrue((x.T @ self.s["stages"][:, 6:] <= self.s["nodes"][:, 1:]).all())
        y = dict(od=self.prev["od"] * x[:, None, :])
        with patch("agents.policy182.tensor", lambda a: torch.as_tensor(a, dtype=torch.float64)):
            def loss():
                return sum(net.traffic.loss(self.s, self.prev, x, y))
            loss().backward()
            self.assertIsNone(net.base.grad)
            self.assertIsNone(net.marginal.grad)
            for p in (net.traffic.forecast[-1].weight, net.traffic.edges[-1].weight, net.traffic.linear.weight):
                self.assertTrue(torch.isfinite(p.grad).all())
                at = np.unravel_index(p.grad.abs().argmax().item(), p.shape)
                self.assertGreater(abs(p.grad[at].item()), 1.e-9)
                with torch.no_grad():
                    old = float(p[at])
                    eps = 1.e-5
                    try:
                        p[at] = old + eps
                        pos = float(loss())
                        p[at] = old - eps
                        neg = float(loss())
                    finally:
                        p[at] = old
                self.assertAlmostEqual((pos-neg)/(2*eps), p.grad[at].item(), delta=2.e-7)
