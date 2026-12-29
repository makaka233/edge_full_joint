"""Run from the checkout with python -B -m unittest tests.test_physics190 -v."""
import json
from pathlib import Path
import unittest
from unittest.mock import patch

import numpy as np
from numpy.testing import assert_allclose, assert_array_equal

from agents.reach178 import Reach
from simulation.build187 import engine, sha
from simulation.catalog190 import table190
from training.flow187 import PERIOD, World


def random_placement(state, rng):
    reach = Reach(state['stages'], state['nodes'])
    x = np.zeros(reach.shape, dtype=bool)
    while not x.any(axis=1).all():
        choices = np.flatnonzero(reach.allowed(x))
        if not len(choices):
            raise AssertionError('full catalog unreachable')
        x.flat[rng.choice(choices)] = True
    return x


class DynamicPhysics(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.dll = engine(dynamic=True)

    def record(self, name, **values):
        data = dict(binary=self.dll.name, test_sha256=sha(Path(__file__)), **values)
        path = self.dll.parent / ('test_physics190_' + name + '.json')
        path.write_text(json.dumps(data, indent=2), encoding='utf8')

    def check_routes(self, s, n, e):
        links, nominal, routes = s['links'], s['nominal'], s['routes']
        uv = links[:, :2].astype(int)
        assert_array_equal(uv, links[:, :2])
        self.assertTrue(((uv >= 0) & (uv < n)).all())
        self.assertEqual(len(set(map(tuple, uv))), e)
        self.assertFalse((uv[:, 0] == uv[:, 1]).any())
        assert_array_equal(uv[::2], uv[1::2, ::-1])
        assert_array_equal(nominal[::2], nominal[1::2])
        assert_array_equal(links[::2, 2], links[1::2, 2])
        self.assertTrue(np.isin(links[:, 2] / nominal, [.75, .85, .95]).all())
        self.assertTrue(np.isin(routes, [0., 1.]).all())
        assert_array_equal(routes[:, :, ::2], routes.transpose(1, 0, 2)[:, :, 1::2])
        # Independent all-pairs Floyd-Warshall. One extra hop costs less
        # than a single integer unit of reciprocal nominal transmission rate.
        unit = 10000. / nominal
        assert_array_equal(unit, np.rint(unit))
        cost = (n+1)*unit + 1
        dist = np.full((n, n), np.inf)
        np.fill_diagonal(dist, 0.)
        dist[uv[:, 0], uv[:, 1]] = cost
        for k in range(n):
            np.minimum(dist, dist[:, k, None]+dist[None, k, :], out=dist)
        self.assertTrue(np.isfinite(dist).all())
        assert_array_equal(routes @ cost, dist)
        # Equal cost alone would also accept disconnected edge subsets.
        net = np.zeros((n, n, n), dtype=np.int16)
        for edge, (a, b) in enumerate(uv):
            used = routes[:, :, edge].astype(np.int16)
            net[:, :, a] += used
            net[:, :, b] -= used
        eye = np.eye(n, dtype=np.int16)
        assert_array_equal(net, eye[:, None, :] - eye[None, :, :])

    def test_layout_panel(self):
        rows = []
        table = table190()
        for seed in range(190300, 190364):
            with self.subTest(seed=seed), World(self.dll, seed, 168, mode=20) as w:
                n, e, s = w.n, w.e, w.observe()
                self.assertGreaterEqual(n, 1)
                self.assertGreaterEqual(e, 2*(n-1))
                self.assertEqual(s['remaining_periods'], 168)
                shapes = dict(nodes=(n, 3), workers=(n,), hardware=(n,), factor=(22, n),
                              previous=(22, n), xy=(n, 2), contract=(n,), nominal=(e,),
                              links=(e, 3), routes=(n, n, e), carry=(22, n+e, 4),
                              ingress=(32,), radio=(22, 32, 2), history=(24, 32, 8))
                for k, shape in shapes.items():
                    self.assertEqual(s[k].shape, shape, k)
                self.assertTrue(((s['xy'] >= 0.) & (s['xy'] < 1.)).all())
                self.assertTrue(((s['ingress'] >= 0) & (s['ingress'] < n)).all())
                assert_array_equal(s['factor'], table[s['kernel'][:, None], s['hardware']])
                self.assertFalse(s['carry'].any() or s['radio'].any() or s['valid'].any())
                self.check_routes(s, n, e)
                rows.append(dict(seed=seed, n=n, e=e, graph=w.network_digest))
        # A regression panel can disprove a fixed graph or size menu. It
        # cannot establish a distribution or independence by itself.
        counts = {r['n'] for r in rows}
        self.assertGreater(len(counts), 8)
        self.assertLess(min(counts), 32)
        self.assertGreater(max(counts), 32)
        self.assertGreater(len({(r['n'], r['e']) for r in rows}), len(counts))
        self.assertEqual(len({r['graph'] for r in rows}), len(rows))
        self.record('layouts', samples=rows, ordered_pairs=sum(r['n']**2 for r in rows))

    def test_reject_mixed_abi(self):
        with self.assertRaisesRegex(ValueError, 'ABI'):
            World(self.dll, 190300, 1, mode=14)
        # Simulate a library lacking the two dimensions. No older build
        # or historical output is needed to exercise the reverse guard.
        with patch('training.flow187.library', return_value=object()):
            with self.assertRaisesRegex(ValueError, 'ABI'):
                World(self.dll, 190300, 1, mode=20)

    def test_reject_without_advancing(self):
        with World(self.dll, 190300, 2, mode=20) as w:
            state, initial, fingerprint = w.observe(), w.metrics(), w.fingerprint()
            x = random_placement(state, np.random.default_rng(1)).astype(float)
            uncovered = x.copy()
            uncovered[0] = 0.
            fractional = x.copy()
            fractional[0, 0] = .5
            for bad in (x[:, :-1], uncovered, fractional):
                with self.assertRaisesRegex(ValueError, 'binary'):
                    w.step(bad)
            # Find one isolated RAM violation and one isolated SSD violation
            # without changing the coverage of any stage.
            left = state['nodes'][:, 1:] - x.T @ state['stages'][:, 6:]
            excess = state['stages'][:, None, 6:] > left[None, :, :]
            for j in range(2):
                choices = np.argwhere((x == 0) & excess[:, :, j] & ~excess[:, :, 1-j])
                self.assertGreater(len(choices), 0)
                bad = x.copy()
                bad[tuple(choices[0])] = 1.
                with self.assertRaisesRegex(ValueError, 'memory or storage'):
                    w.step(bad)
            self.assertEqual(w.metrics(), initial)
            assert_array_equal(w.fingerprint(), fingerprint)
            with w.fork() as snapshot:
                for k, value in snapshot.observe().items():
                    assert_array_equal(state[k], value, err_msg=k)

    def check_boundary(self, old, x, step, new):
        n, e = len(old['nodes']), len(old['links'])
        self.assertTrue(x.any(axis=1).all())
        self.assertTrue((x.T @ old['stages'][:, 6:] <= old['nodes'][:, 1:]).all())
        assert_array_equal(new['previous'], x)
        self.assertEqual(step['od'].shape, (22, n, n))
        self.assertEqual(step['windows'].shape, (8, 32, 8))
        self.assertEqual(step['dwell'].shape, (22*(n+e)+32,))
        assigned = step['od'].sum(axis=1)
        self.assertFalse(assigned[~x].any())
        # Each first dispatch originated at the radio's actual ingress.
        # Every later dispatch follows completion on the previous CPU.
        for i, (service, index) in enumerate(old['stages'][:, :2].astype(int)):
            if not index:
                emitted = (old['radio'][i, :, 0] + step['windows'][:, :, service].sum(0)
                           - new['radio'][i, :, 0])
                expected = np.bincount(old['ingress'], weights=emitted, minlength=n)
            else:
                expected = step['completed_stage'][i-1]
            assert_array_equal(step['od'][i].sum(axis=1), expected)
        a, b = old['carry'], new['carry']
        assert_array_equal(a[:, :n, 0]+a[:, :n, 2]+assigned-step['completed_stage'],
                           b[:, :n, 0]+b[:, :n, 2])
        assert_array_equal(b[:, n:, 0].sum(1), b[:, :n, 2].sum(1))
        self.assertEqual(b[:, :, 0].sum()+new['radio'][:, :, 0].sum(), step['pending'])
        self.assertEqual(step['pending']+step['completed'], step['arrived'])
        self.assertEqual(step['time'], PERIOD*step['t'])
        self.assertEqual(step['tail'], 0.)
        assert_allclose(step['area'], step['delay']+step['age'], rtol=1.e-9)
        assert_allclose(step['supply'], PERIOD*old['nodes'][:, 0], atol=2.e-4, rtol=0.)
        self.assertTrue((step['served'].sum(0) <= PERIOD+1.e-4).all())
        z = step['boundary_dwell']
        residence = np.hstack((z[:22*n].reshape(22, n), z[22*n:-32].reshape(22, e)))
        assert_allclose(residence, step['served']+step['queue'], atol=1.e-4, rtol=1.e-8)
        assert_array_equal(new['history'][-8:], step['windows']/900.)
        assert_array_equal(new['history'][:-8], old['history'][8:])

    def test_two_period_settlement_and_continuation(self):
        seed = 190300
        rng = np.random.default_rng(190390)
        with World(self.dll, seed, 3, mode=20) as w:
            s0 = w.observe()
            x = random_placement(s0, rng)
            first = w.step(x)
            s1 = w.observe()
            self.check_boundary(s0, x, first, s1)
            self.assertGreater(first['pending'], 0)
            self.assertEqual(s1['remaining_periods'], 2)
            self.assertTrue((s1['links'][:, 2] != s0['links'][:, 2]).any())
            for k in ('nominal', 'routes', 'xy', 'ingress'):
                assert_array_equal(s0[k], s1[k])
            y = random_placement(s1, rng)
            with w.fork(periods=2) as score:
                self.assertEqual(score.observe()['remaining_periods'], 1)
                end = score.step(y)
                self.assertEqual(w.metrics()['t'], 1)
                second = w.step(y)
                self.check_boundary(s1, y, second, w.observe())
                self.assertFalse(second['done'])
                self.assertTrue(end['done'])
                for k in ('od', 'windows', 'served', 'queue', 'completed_stage',
                          'boundary_dwell', 'supply', 'boundary_pending'):
                    assert_array_equal(end[k], second[k], err_msg=k)
                assert_array_equal(score.fingerprint()[:2], w.fingerprint()[:2])
                total = first['windows'].sum()+second['windows'].sum()
                self.assertEqual(end['completed'], total)
                self.assertEqual(end['arrived'], total)
                self.assertEqual(end['pending'], 0)
                self.assertEqual(end['age'], 0.)
                self.assertGreater(end['time'], 2*PERIOD)
                self.assertGreater(end['tail'], 0.)
                assert_allclose(end['delay'], first['cost']+second['cost']+end['tail'],
                                atol=1.e-4, rtol=1.e-8)
                assert_allclose(end['delay'], end['area'], rtol=1.e-9)
                self.assertEqual(sum(score.latencies()['histogram'].values()), total)
                self.record('settlement', seed=seed, n=w.n, e=w.e, requests=int(total),
                            pending=[first['pending'], second['pending']],
                            replicas=[int(x.sum()), int(y.sum())], tail=end['tail'],
                            end_s=end['time'], delay=end['delay'], residence=end['area'],
                            fingerprint=score.fingerprint().tolist())


    def test_independent_clocks_after_slow_branch(self):
        with World(self.dll,190301,3,mode=20) as slow, slow.fork() as fast:
            x=random_placement(slow.observe(),np.random.default_rng(290301))
            first=fast.step(x)
            fp=fast.fingerprint()
            fast.step(x)
            fast.step(x)
            delayed=slow.step(x)
            assert_array_equal(fp,slow.fingerprint())
            for k in ('dwell','windows','supply','completed_stage'):
                assert_array_equal(first[k],delayed[k])


if __name__ == '__main__':
    unittest.main()
