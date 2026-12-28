"""Mechanism tests on synthetic observations only. No training artifacts."""
import unittest
from itertools import permutations

import numpy as np
import torch

from agents.policy179 import STOP, Policy
from training.interventions179 import (_cross, _exploration, _plan, _seed,
                                        _summarize, _unlabelled)
try:
    from tests.test_policy179 import inputs
except ImportError:
    from test_policy179 import inputs


class TestProbes179(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        torch.manual_seed(179079)
        cls.actor = Policy().eval().requires_grad_(False)
        cls.s, cls.prev = inputs()
        cls.data = {}
        cls.scene = 910203
        cls.mats, cls.info = _plan(cls.actor, cls.s, cls.prev, cls.scene, cls.data, draws=1)

    def test_feasible_interventions(self):
        sizes = self.s['stages'][:, 6:8]
        for x in self.mats.values():
            self.assertTrue(x.any(1).all())
            self.assertTrue((x.T @ sizes <= self.s['nodes'][:, 1:3]).all())
        a, b, c = [self.mats[k] for k in ('A_stop', 'A_add', 'A_continue')]
        self.assertEqual(int(np.count_nonzero(a != b)), 1)
        self.assertTrue((a <= b).all() and (b <= c).all())
        self.assertEqual(self.info['A']['k'], a.sum())
        self.assertEqual(np.count_nonzero(self.mats['A_delete'] != self.mats['base']), 1)
        u, v = self.mats['B_base'], self.mats['B_move']
        self.assertEqual(np.count_nonzero(u != v), 2)
        np.testing.assert_array_equal(u.sum(1), v.sum(1))
        w = self.mats['D00']
        for name, flips in (('C_D10', 4), ('D01', 4), ('D11', 8)):
            x = self.mats[name]
            np.testing.assert_array_equal(w.sum(1), x.sum(1))
            np.testing.assert_array_equal(w.T @ sizes, x.T @ sizes)
            self.assertEqual(np.count_nonzero(w != x), flips)

    def test_suffix_odds_by_actual_draw(self):
        x, y = self.mats['D00'], self.mats['C_D10']
        attempt = self.info['D']['attempt']
        z = self.data[('retry'+str(attempt) if attempt else 'base')+'_z']
        prefix = np.flatnonzero(x & y).tolist()
        total = []
        for action in (x, y):
            tail = np.flatnonzero(action & (x != y)).tolist()
            mass = 0.
            for suffix in permutations(tail):
                forced = dict(actions=prefix+list(suffix)+[STOP], z=z)
                a = self.actor.draw(self.s, 42, self.prev, intervention=forced)
                np.testing.assert_array_equal(a['x'], action)
                mass += np.exp(a['logp'][len(prefix):].sum())
            total.append(mass)
        odds = self.info['D']['odds'][0]['full']
        np.testing.assert_allclose(odds['log_mass'], np.log(total), atol=1.e-8, rtol=0.)
        self.assertAlmostEqual(odds['p_change'], total[1]/sum(total), places=8)

    def test_frozen_and_pairing(self):
        a = self.actor.draw(self.s, _seed(self.scene, 1), self.prev)
        np.testing.assert_array_equal(a['x'], self.mats['base'])
        self.assertEqual(float(self.actor.temp), 1.)
        self.assertTrue(self.actor.interactions)
        self.assertEqual(self.info['temperature']['broad'], 1.5)
        expected = self.actor.draw(self.s, _seed(self.scene, 8), self.prev)
        np.testing.assert_array_equal(expected['x'], self.mats['native0'])
        # Larger T rescales only the same Gaussian innovation.
        np.testing.assert_allclose(self.data['broad0_z'] - expected['z'],
            .5*float(self.actor.sigma)*np.random.default_rng(_seed(self.scene, 8)).standard_normal(23))
        for f in self.info['F'].values():
            self.assertGreaterEqual(sum(f['path_kl'].values()), -1.e-11)

    def test_no_competitor_slot_leakage(self):
        event = torch.randn(22, 136, 48)
        a, = _unlabelled(None, (event,))
        event[:, :, 20:32] = event[:, :, 20:32].roll(6, -1)
        b, = _unlabelled(None, (event,))
        torch.testing.assert_close(a, b)
        torch.testing.assert_close(a[..., :20], event[..., :20])
        torch.testing.assert_close(a[..., 32:], event[..., 32:])
        self.assertFalse(a[..., 21:25].any())
        self.assertFalse(a[..., 27:31].any())

    def test_reversal_and_validation(self):
        odds = [dict(full=dict(p_change=p), off=dict(p_change=.5))
                for p in (.25, .75, .25, .75)]
        d = _cross([10., 30., 30., 10.], odds)
        self.assertEqual(d['first']['reversal'], 1)
        self.assertEqual(d['first']['full_gain_ms'], 5.)
        self.assertEqual(d['second']['off_gain_ms'], 0.)
        rows = {k:dict(charge_ms=100., severe=0) for k in ('base', 'base_check')}
        for label in ('native', 'broad'):
            for i in range(3):
                rows[label+str(i)] = dict(charge_ms=95., severe=int(i==1))
                rows[label+str(i)+'_check'] = dict(charge_ms=99. if i==0 else 94., severe=0)
        stats = _exploration(rows, 3)
        self.assertEqual(stats['native']['first_confirmed'], 3)
        self.assertEqual([x['confirmed'] for x in stats['broad']['tests']], [0,0,1])

    def test_independent_units(self):
        rows = [dict(seed=i, effects={'matched_ms':float(i)}, periods=3, seconds=1.,
                     info={}, rows={'base':dict(new=i, cost_s=1., severe=0, boundary_pending=[0,0])})
                for i in (1,3)]
        t = _summarize(rows)['effects']['matched_ms']
        self.assertEqual(t['n'], 2)
        self.assertAlmostEqual(t['scene_se'], 1.)
        self.assertEqual(t['arrival_weighted'], 2.5)


if __name__ == '__main__':
    unittest.main()
