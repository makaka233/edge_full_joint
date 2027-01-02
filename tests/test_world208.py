import unittest
import numpy as np
from simulation.world207 import generate as source
from simulation.world208 import generate, work
from training.fleet208 import properties


class World(unittest.TestCase):
    def test_unchanged_access_prefix_and_replay(self):
        a = source(42)
        n = len(a['ram'])
        w = generate(42)
        z = generate(42,2)
        for k in ('demand','scale','bw','cpu'):
            np.testing.assert_array_equal(z[k][:len(w[k])],w[k])
        for k in ('subs','base','users'):
            np.testing.assert_array_equal(a[k],w[k][:n])
            self.assertEqual(w[k][n:].sum(),0)
        for k in ('demand','scale'):
            np.testing.assert_array_equal(a[k],w[k][:,:n])
        self.assertEqual(w['demand'][:,n:].sum(),0)
        self.assertGreaterEqual(w['work'].size,704)
        self.assertFalse(np.shares_memory(w['work'],z['work']))

    def test_joint_cost(self):
        w = generate(101)
        np.testing.assert_allclose(work(w,w),w['work'])
        np.testing.assert_allclose(w['dense_gflop']+w['host_gflop'],w['ops'])
        p = properties(w)
        self.assertGreater(min(p['whole_sites']),0)
        self.assertGreaterEqual(p['fastest_whole_ms'],p['fastest_staged_ms'])
        self.assertTrue((w['work']>0).all())
        self.assertTrue(np.all((w['edges']>0)==(w['csr']>0)))
        self.assertTrue(np.all((w['pages']>0)==(w['entries']>0)))
        self.assertNotIn('reference_seconds',w)
        self.assertNotIn('speed',w)
