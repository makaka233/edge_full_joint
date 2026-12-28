"""Independent policy checks. Physical scenarios are generated, never trained fixtures."""
import math
import unittest

import numpy as np
import torch

from agents.policy179 import Policy, STOP, make_inputs


def inputs(seed=179030):
    rng = np.random.default_rng(seed)
    stages = np.array([(b, i, n, .6, 20., 30., 2., 6.)
                       for b, n in enumerate([2, 3, 3, 3, 3, 3, 3, 2]) for i in range(n)])
    route = np.zeros((32, 32, 104), np.uint8)
    for j in range(32):
        for k in range(32):
            route[j, k, (j+np.arange((k-j) % 32)) % 32] = 1
    s = dict(history=rng.integers(1, 40, size=(24, 32, 8)) / 900,
             valid=np.ones(24, bool), previous=rng.integers(2, size=(22, 32)),
             carry=rng.random((22, 136, 4)), residual=rng.random(168),
             nodes=np.tile([20., 6., 20.], (32, 1)), stages=stages,
             links=np.tile([0, 0, 12000.], (104, 1)), routes=route,
             alpha=rng.random(8), beta=rng.random(8))
    prev = dict(od=rng.random((22, 32, 32)), boundary_dwell=rng.random(3024),
                feedback=rng.random(3296), served=rng.random((22, 136)),
                interference=rng.random((136, 22, 2)), bins=rng.random((8, 136)),
                columns=np.array([rng.choice(22, 2, replace=False) for _ in range(136)]))
    return s, prev


class TestPolicy179(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        torch.manual_seed(179081)
        self.s, self.prev = inputs()
        self.p = Policy()

    def verify(self, p, s, prev, **kw):
        a = p.draw(s, 43, prev, categorical_seed=115, sign=-1, cache_physical=True, **kw)
        b = p.replay(s, prev, a)
        uncached = p.replay(s, prev, {k:v for k,v in a.items() if k != '_cache'})
        for key in b:
            torch.testing.assert_close(b[key], uncached[key], atol=0, rtol=0)
        np.testing.assert_allclose(a['logp'], b['logp'].detach(), atol=1.e-8, rtol=0)
        self.assertLess(abs(a['logz']-float(b['logz'].detach())), 1.e-8)
        x = a['x']
        self.assertTrue(x.any(1).all())
        self.assertEqual(a['actions'][-1], STOP)
        np.testing.assert_array_equal(np.sort(a['actions'][:-1]), np.flatnonzero(x))
        self.assertTrue((x.T @ s['stages'][:, 6:] <= s['nodes'][:, 1:]).all())
        self.assertEqual(b['resource'].shape, (3024, 64))
        self.assertEqual(b['xi'].shape, (len(a['actions']), 250))
        for key in ['stage', 'site', 'stop']:
            torch.testing.assert_close(b[key].exp().sum(-1), torch.ones(len(b[key]), dtype=torch.float64))
        self.assertEqual(a['forced'], a['choices'][-1] == 1)
        return a, b

    def test_warm_cold_full_and_simple(self):
        self.assertEqual(sum(p.numel() for p in self.p.parameters()), 42201)
        for p in [self.p, Policy(simple=True)]:
            for warm in [False, True]:
                p.temp.fill_(.2 if warm else 1.)
                s, prev = inputs()
                if not warm:
                    s['history'].fill(0)
                    s['previous'].fill(0)
                    s['valid'].fill(False)
                    prev = None
                a, b = self.verify(p, s, prev)
                p.zero_grad()
                (b['logz'] + b['logp'].sum()).backward()
                for k, param in p.named_parameters():
                    self.assertTrue(torch.isfinite(param.grad).all(), k)
                if not warm:
                    idx = [3, 5, 6, 10, 20]
                    self.assertTrue((p.base.grad[idx] == 0).all())
                    z = a['z'].copy()
                    z[idx] += 70.
                    v = p.draw(s, 43, prev, categorical_seed=115, sign=-1, intervention={'z': z})
                    np.testing.assert_array_equal(a['actions'], v['actions'])
                    np.testing.assert_array_equal(a['logp'], v['logp'])

    def test_competitor_permutations_and_time_order(self):
        f = make_inputs(self.s, self.prev)
        alt = dict(self.prev, columns=self.prev['columns'][:, ::-1],
                   interference=self.prev['interference'][:, :, ::-1])
        g = make_inputs(self.s, alt)
        for k in ('columns', 'comp'):
            torch.testing.assert_close(f[k], g[k], atol=0, rtol=0)
        h = self.p(f)['h']
        changed = dict(self.prev, columns=(self.prev['columns']+1) % 22)
        self.assertFalse(torch.equal(self.p(make_inputs(self.s, changed))['h'], h))
        swapped = dict(self.s, history=self.s['history'][::-1].copy())
        self.assertFalse(torch.equal(self.p(make_inputs(swapped, self.prev))['h'], h))
        simple = Policy(simple=True)
        torch.testing.assert_close(simple(make_inputs(self.s, self.prev, True))['h'],
                                   simple(make_inputs(swapped, changed, True))['h'])

    @torch.no_grad()
    def test_incremental_interaction_equals_complete_recomputation(self):
        a, b = self.verify(self.p, self.s, self.prev)
        qkw = self.p.qkw(b['h']).reshape(STOP, 34).double()
        actions = b['actions']
        for k in [0, 1, 15, len(actions)-1]:
            rho = torch.zeros(STOP, dtype=torch.float64)
            for c in range(2):
                q = qkw[:, 8*c:8*c+8]
                keys = qkw[actions[:k], 16+8*c:24+8*c]
                influence = torch.tanh(q @ keys.T / math.sqrt(8)).sum(1)
                rho += qkw[:, 32+c] * torch.tanh(influence/math.sqrt(k+1))
            torch.testing.assert_close(rho, b['rho'][k].flatten(), rtol=0., atol=1.e-12)
        self.p.interactions = False
        c = self.p.replay(self.s, self.prev, a)
        self.assertEqual(float(c['rho'].abs().sum()), 0.)
        self.assertFalse(torch.equal(c['site'], b['site']))

    @torch.no_grad()
    def test_full_704_path_and_illegal_prefix(self):
        s = dict(self.s, nodes=np.tile([20., 50., 160.], (32, 1)))
        a, b = self.verify(self.p, s, self.prev, intervention={'actions': np.arange(STOP+1)})
        self.assertTrue(a['forced'] and a['x'].all())
        self.assertTrue((b['stop'][:21, 1] == -torch.inf).all())
        for order in ([STOP], [1, 1], [-1]):
            with self.assertRaises(ValueError):
                self.p.draw(s, 2, self.prev, intervention={'actions': order})
        a['x'][1, 2] = 0
        with self.assertRaises(ValueError):
            self.p.replay(s, self.prev, a)

    def test_replay_numerical_gradient(self):
        a, b = self.verify(self.p, self.s, self.prev)
        (b['logz'] + b['logp'].sum()).backward()
        with torch.no_grad():
            for parameter in (self.p.base, self.p.individual, self.p.qkw.weight,
                              self.p.dynamic[0].weight):
                idx = int(parameter.grad.abs().argmax())
                expected = float(parameter.grad.flatten()[idx])
                view = parameter.flatten()
                save = float(view[idx])
                eps = .0005 if parameter.dtype == torch.float32 else 1.e-5
                vals = []
                for delta in [eps, -eps]:
                    view[idx] = save + delta
                    c = self.p.replay(self.s, self.prev, a)
                    vals.append(float(c['logz']+c['logp'].sum()))
                view[idx] = save
                self.assertAlmostEqual(expected, (vals[0]-vals[1])/(2*eps),
                                       delta=.003 + .001*abs(expected))

    def test_tiny_tail_exact_law_and_monte_carlo_score(self):
        # Full model, fixed first 22 additions, exactly one unoccupied unit.
        # STOP or one of 22 final additions, each followed by forced STOP.
        s = dict(self.s, nodes=np.tile([20., 2., 6.], (32, 1)))
        s['nodes'][23:, 1:] = 0.
        order = [i*32+i for i in range(22)]
        a = self.p.draw(s, 419, self.prev, intervention={'actions':order+[STOP]})
        b = self.p.replay(s, self.prev, a)
        logs = [b['stop'][-1, 1]]
        for i in range(22):
            x = self.p.draw(s, 419, self.prev, intervention={'actions':order+[i*32+22]})
            p = self.p.replay(s, self.prev, x)
            self.assertTrue(x['forced'])
            logs.append(p['logp'][-2])
        prob = torch.stack(logs).exp()
        self.assertAlmostEqual(float(prob.sum().detach()), 1., places=12)
        rewards = torch.arange(23, dtype=prob.dtype)
        param = self.p.dynamic[-1].bias
        target = torch.autograd.grad(prob @ rewards, param, retain_graph=True)[0]
        v = torch.multinomial(prob.detach(), 120000, replacement=True)
        freq = torch.bincount(v, minlength=23) / len(v)
        g = torch.autograd.grad((freq * prob.log() * (rewards-7.)).sum(), param)[0]
        self.assertLess(float((g-target).abs().max()), .045)
