"""Numerical and statistical checks for REBUILD179. Synthetic fixture only."""

import copy
import unittest

import numpy as np
import torch

from agents.credit179 import RESOURCES, features
from training.learn179 import (Trial, SCALE, returns, selected_logp,
                               vector, derivative)


def state():
    rng = np.random.default_rng(179021)
    st = np.ones((22, 8))
    st[:, 0] = np.repeat(np.arange(8), [2, 3, 3, 3, 3, 3, 3, 2])
    nd = np.tile([24., 5., 8.], (32, 1))
    links = np.ones((104, 3))
    links[:, 2] = 1000.
    routes = np.zeros((32, 32, 104))
    for node in range(32):
        routes[node, :, node] = 1
        routes[node, node, node] = 0
    return dict(history=rng.random((24, 32, 8)), valid=np.ones(24, bool),
                stages=st, nodes=nd, routes=routes, links=links,
                carry=np.zeros((22,136,4)), previous=np.zeros((22,32)),
                residual=np.zeros(168), alpha=np.ones(8), beta=np.ones(8))


def fake_tracks(trial, h=1):
    # Artificial regression fixture. No deployment is used for real training.
    s = state()
    tracks = []
    for lane in range(4):
        traj = []
        for k in range(h):
            a = trial.net.draw(s, 10000*k+lane//2, sign=1-2*(lane%2))
            v = np.zeros(3024)
            v[:704] = a['x'].ravel() * 100.
            v[-1] = 1000.*lane
            traj.append(dict(s=s, prev=None, action=a, y=dict(dwell=v, cost=v.sum())))
        tracks.append(traj)
    return tracks


def tiny_tree(theta):
    """Enumerate every trajectory of a covered prefix with optional continuation.

    One parameter affects STOP, stage and site. The stage changes the site's
    conditional law, and the terminal costs have nonzero joint interaction.
    """
    def lp(x):
        return torch.log_softmax(torch.stack((x*0, x)), 0)

    stop = lp(.3-theta)
    stage = lp(theta*.9 - .4)
    paths = [(stop[1:2], [1.35], 3.)]
    for i in (0, 1):
        site = lp((2*i-1)*theta+.2)
        for j in (0, 1):
            seq = torch.stack((stop[0], stage[i], site[j]))
            paths.append((seq, [1.35, 1.9, .7+i], [[1., 7.], [4., .2]][i][j]))
    return paths


class TestLearn179(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def test_exact_enumeration_finite_difference_and_repeated_mc(self):
        theta = torch.tensor(.57, dtype=torch.float64, requires_grad=True)
        paths = tiny_tree(theta)
        p = torch.stack([s.sum().exp() for s, _, _ in paths])
        objective = sum(pi*c for pi, (_, _, c) in zip(p, paths))
        exact = torch.autograd.grad(objective, theta, retain_graph=True)[0].item()
        self.assertAlmostEqual(p.sum().item(), 1.)
        def evaluate(x):
            return sum(float(s.sum().exp())*v for s, _, v in tiny_tree(x))
        fd = (evaluate(theta.detach()+1e-5)-evaluate(theta.detach()-1e-5))/2e-5
        self.assertAlmostEqual(exact, fd, places=8)
        case = np.array([torch.autograd.grad(
            (s*(c-theta.new_tensor(b))).sum(), theta, retain_graph=True)[0].item()
            for s, b, c in paths])
        probs = p.detach().numpy()
        self.assertAlmostEqual(case @ probs, exact, places=12)
        rng = np.random.default_rng(179101)
        values = case[rng.choice(len(case), size=(256, 1024), p=probs)]
        stderr = values.mean(1).std(ddof=1)/16
        self.assertLess(abs(values.mean()-exact), 5*stderr)
        print('179 synthetic MC', dict(exact=exact, fd=fd, mc=values.mean(), se=stderr))

    def test_control_never_references_own_pair(self):
        costs = np.array([[10.,1.],[20.,2.],[30.,3.],[40.,4.]])
        t = [[{'y':{'dwell':[c,2*c], 'cost':3*c}} for c in row] for row in costs]
        a, y = returns(t)
        np.testing.assert_array_equal(a[1,:,0], [22.,2.])
        np.testing.assert_allclose(y[0,:,0]*SCALE, [-27.5, -2.5])
        t[1][0]['y'] = dict(dwell=[1.e16,1.e16], cost=2.e16)
        np.testing.assert_array_equal(y[0], returns(t)[1][0])

    def test_temporal_order_and_forced_score(self):
        trial = Trial(179070, 'P')
        s = state()
        net = trial.net
        def sample(seed, z=None, prefix=()):
            action = net.draw(s, seed, intervention=None if z is None else
                              dict(z=z, actions=prefix))
            p = net.replay(s, None, action)
            d = features(p, 3, 2)
            return p, d, trial.credit.totals(d)
        a, d, v = sample(501)
        b, e, w = sample(503)
        self.assertFalse(torch.equal(a['z'], b['z']))
        torch.testing.assert_close(d.query[0], e.query[0], rtol=0, atol=0)
        torch.testing.assert_close(d.resource, e.resource, rtol=0, atol=0)
        self.assertAlmostEqual(float(v[0]), float(w[0]), places=6)
        self.assertEqual(float(a['stop'][0,0].detach()),0.)
        forced = derivative(a['stop'][0,0], tuple(net.parameters()))
        self.assertEqual(float(forced.norm()), 0.)
        z = a['z'].numpy()
        # Change the first *site*, then the first *stage*. Both prefixes are
        # sampled to a legal completion and may differ in their final length.
        rows = []
        for choice in [0, 1, 32]:
            p, x, base = sample(510+choice, z, [choice])
            k = len(p['actions'])-1
            indices = [0, 1, k+2, 2*k+2]
            rows.append((x.query[indices], base[indices]))
            self.assertEqual(float(x.exposure[0].abs().sum()),0.)
            self.assertEqual(float(x.exposure[1,choice]),1.)
            self.assertFalse(x.query.requires_grad or x.resource.requires_grad)
            self.assertFalse(x.pressure.requires_grad or x.exposure.requires_grad)
            self.assertEqual(int(x.query[0,250:273].count_nonzero()),0)
            self.assertEqual(int(x.query[k+2,277:285].count_nonzero()),0)
        for index in [0, 1]:
            torch.testing.assert_close(rows[0][index], rows[1][index], atol=3e-7, rtol=0.)
            torch.testing.assert_close(rows[0][index][:3], rows[2][index][:3],
                                       atol=3e-7, rtol=0.)
        self.assertFalse(torch.equal(rows[0][0][3], rows[2][0][3]))

    def test_3024_sum_identity_and_non_scalar_supervision(self):
        trial = Trial(179081, 'P')
        credit = trial.credit
        self.assertEqual(vector(credit).numel(), 23780)
        rec = trial.estimate(fake_tracks(trial)).records[0]
        data = rec['data']
        ids = data.sample(trial.rng)
        with torch.no_grad():
            exact = credit.components(data, ids).double().sum(1)
            torch.testing.assert_close(credit.totals(data)[ids], exact, atol=1e-6, rtol=1e-6)
        labels = torch.zeros(RESOURCES, dtype=torch.float64)
        labels[0], labels[710] = 2., -2.
        def g(labels, physical):
            l, p = credit.loss(data, ids, labels, physical)
            return derivative(l+p, tuple(credit.parameters()))
        torch.testing.assert_close(g(labels,False),g(-labels,False),atol=0,rtol=0)
        self.assertGreater(float((g(labels,True)-g(-labels,True)).norm()), 1.e-6)

    def test_actor_gradient_fixed_prefix_and_no_outcome_leakage(self):
        tr = Trial(179091,'P')
        tracks = fake_tracks(tr)
        est = tr.estimate(tracks)
        g = tr.estimate(tracks, credit=None)
        torch.testing.assert_close(g.g,est.raw_full_baseline,rtol=1.e-7,atol=1.e-7)
        self.assertLessEqual(est.stats['replay'], 1e-7)
        self.assertEqual(float(tr.measure_kl(est).max()) < 1e-10, True)
        p = tr.net.dynamic[-1].weight
        cursor = 0
        for param in tr.net.parameters():
            if param is p:
                break
            cursor += param.numel()
        grad = est.g[cursor:cursor+p.numel()]
        idx = int(grad.abs().argmax())
        def estimate_cost():
            result = 0.
            for r in est.records:
                q = tr.net.replay(r['s'], r['prev'], r['action'], cache=r['cache'])
                result += float(selected_logp(q) @ (r['target'].sum()-r['baseline'])) / 4.
            return result
        with torch.no_grad():
            initial = float(p.view(-1)[idx])
            p.view(-1)[idx] = initial + 1.e-5
            a = estimate_cost()
            p.view(-1)[idx] = initial - 1.e-5
            b = estimate_cost()
            p.view(-1)[idx] = initial
        self.assertAlmostEqual(float(grad[idx]), (a-b)/2.e-5, places=6)
        tracks[0][0]['y']['dwell'][0] += 1.e5
        tracks[0][0]['y']['cost'] += 1.e5
        alt = tr.estimate(tracks)
        for left,right in zip(est.records,alt.records):
            torch.testing.assert_close(left['baseline'],right['baseline'],atol=0,rtol=0)
        self.assertGreater(float((est.g-alt.g).norm()),0.)

    def test_paired_s_p_frozen_actor_kl_rollback_and_restart(self):
        p, s = Trial(179111,'P'), Trial(179111,'S')
        paths = fake_tracks(p)
        frozen = p.estimate(paths)
        a = p.learn(paths)
        b = s.learn(paths)
        self.assertLessEqual(a['kl'], .5)
        self.assertGreaterEqual(a['descent_dot'],0.)
        self.assertEqual(a['credit_updates'],4)
        self.assertEqual(b['credit_updates'],4)
        self.assertEqual(b['credit_physical_loss'], 0.)
        self.assertGreater(a['credit_physical_loss'],0.)
        self.assertFalse(a['rejected'])
        self.assertAlmostEqual(float(p.measure_kl(frozen).sum()), a['kl'])
        torch.testing.assert_close(vector(p.net), vector(s.net), atol=0.,rtol=0.)
        self.assertGreater(float((vector(p.credit)-vector(s.credit)).norm()), 0.)
        with self.assertRaises(ValueError):
            p.update_actor(frozen)
        alt = Trial(123, 'P').load_state_dict(copy.deepcopy(p.state_dict()))
        paths2 = fake_tracks(p)
        a2, b2 = p.learn(paths2), alt.learn(paths2)
        self.assertEqual(a2,b2)
        torch.testing.assert_close(vector(p.net), vector(alt.net),atol=0.,rtol=0.)
        torch.testing.assert_close(vector(p.credit), vector(alt.credit),atol=0.,rtol=0.)
        with self.assertRaises(ArithmeticError):
            p.estimate(paths2)
        e = p.estimate(fake_tracks(p))
        log = p.update_actor(e,limit=0.)
        self.assertEqual(log['attempts'],9)
        self.assertTrue(log['rejected'])
        self.assertEqual(log['temperature'],e.temp)
        torch.testing.assert_close(vector(p.net), e.theta, atol=0.,rtol=0.)

    def test_same_initial_readout_parameterization(self):
        # Regression evidence for the before-training parameterization decision.
        tr = Trial(179001, 'P')
        tracks = fake_tracks(tr,3)
        e = tr.estimate(tracks)
        scaled_stats = tr.fit_credit(e)
        scaled = tr.estimate(tracks).stats['residual_abs']
        raw = Trial(179001, 'P')
        with torch.no_grad():
            raw.credit.reader[-1].weight.div_(RESOURCES**.5)
        raw.credit.weights = lambda z: raw.credit.reader(z)
        raw_e = raw.estimate(tracks)
        self.assertAlmostEqual(raw_e.stats['baseline_abs'], e.stats['baseline_abs'], places=5)
        raw_stats = raw.fit_credit(raw_e)
        unscaled = raw.estimate(tracks).stats['residual_abs']
        print('179 synthetic readout',
              dict(scaled_mae=scaled, unscaled_mae=unscaled,
                   scaled_peak=scaled_stats['credit_grad_peak'],
                   unscaled_peak=raw_stats['credit_grad_peak']))


if __name__ == '__main__':
    unittest.main()
