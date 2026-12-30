"""Standalone regression checks. Run from root with python -B -m unittest discover."""
import copy
import unittest

import numpy as np

from simulation.catalog195 import draw
from simulation.world195 import World, validate
from training.controls195 import placement


class Physics(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.s = draw(195011,32)
        cls.x = placement(cls.s, 'pair')
        cls.y = placement(cls.s, 'free')

    def run_stream(self, actions, duration, *, spec=None, scheduler=None, seed=99127):
        with World(spec or self.s,seed,scheduler) as w:
            log = [w.step(x,seconds=duration) for x in actions]
            log.append(w.settle())
        a = log[-1]
        self.assertEqual(a['requests'],a['completed'])
        self.assertEqual(a['outstanding'],0)
        self.assertAlmostEqual(a['area'],a['residence'],places=5)
        self.assertAlmostEqual(a['area'],a['cpu']+a['wired']+a['activation']+a['access'],places=5)
        self.assertAlmostEqual(a['area'],sum(r['step_area'] for r in log),places=5)
        self.assertEqual(a['jobs'],a['dispatch'].sum())
        self.assertEqual(a['requests'],a['demand'].sum())
        self.assertAlmostEqual(a['offered_cores'],a['cores_done'],places=5)
        self.assertAlmostEqual(a['offered_Mbit'],a['bits_done_Mbit'],delta=1e-7*a['offered_Mbit'])
        self.assertLessEqual(a['dual_gap'],1e-10)
        self.assertTrue(np.array_equal(a['ready'],next(x for x in reversed(actions) if x is not None)))
        return log

    def test_coverage_and_budgets(self):
        for n in (24,32,40,48):
            s = draw(420+n,n)
            for rule in ('whole','flat','rank','pair','free'):
                x = placement(s,rule)
                np.testing.assert_array_equal(x,validate(s,x))
        for bad in (np.zeros_like(self.x),np.ones_like(self.x),self.x*.5,self.x[:20]):
            with self.assertRaises(ValueError):
                validate(self.s,bad)
        small = dict(self.s,ssd=[1]*32)
        with self.assertRaisesRegex(ValueError,'ssd'):
            validate(small,self.x)

    def test_variable_replication_and_no_projection(self):
        x=self.x.copy()
        i=int(np.argmax(x.sum(axis=1)))
        x[i,np.flatnonzero(x[i])[0]]=0
        self.run_stream([x],30)

    def test_hold_segmentation(self):
        a = self.run_stream([self.x],180)[-1]
        z = self.run_stream([self.x,None,self.x],60)
        self.assertGreater(z[0]['outstanding'],0)
        self.assertEqual(z[-1]['switches'],0)
        self.assertEqual(z[-1]['activation'],0)
        for key in ('requests','source_hi','source_lo','dispatch','residence','counts','link_mbit'):
            np.testing.assert_array_equal(a[key],z[-1][key])
        self.assertAlmostEqual(a['area'],z[-1]['area'],places=6)

    def test_switches_and_original_failed_case(self):
        self.run_stream([self.y],120)
        logs=self.run_stream([self.x,self.y,self.x],2)
        self.assertEqual(logs[-1]['switches'],2)
        self.assertEqual(logs[-1]['commits'],2)
        self.assertGreater(logs[-1]['new_replicas'],0)
        self.assertGreater(logs[-1]['read_GiB'],0)
        self.assertTrue(logs[1]['switching'])
        base=self.run_stream([self.x],6)[-1]
        for k in ('source_hi','source_lo','counts','access'):
            np.testing.assert_allclose(logs[-1][k],base[k],rtol=1e-12)

    def test_agent_s_and_action_independent_input(self):
        calls=[]
        def select(b,i,src,size,cost):
            calls.append((b,i))
            return np.argmin(cost)
        a=self.run_stream([self.x],30,scheduler=select)[-1]
        self.assertEqual(len(calls),a['jobs'])
        b=self.run_stream([self.x],30)[-1]
        self.assertEqual(a['residence'],b['residence'])
        changed=copy.deepcopy(self.s)
        changed['links']=[v*2 for v in self.s['links']]
        c=self.run_stream([self.y],30,spec=changed)[-1]
        for key in ('source_hi','source_lo','demand'):
            np.testing.assert_equal(a[key],c[key])
        with self.assertRaisesRegex(RuntimeError,'unavailable'):
            self.run_stream([self.x],30,scheduler=lambda *a:-1)

    def test_system_isolation_and_rejection(self):
        with World(self.s,99127) as w:
            with self.assertRaises(ValueError):
                w.step(None)
            w.step(self.x,seconds=10)
            w.settle()
            with self.assertRaises(RuntimeError):
                w.step(None)
        with World(draw(195012,24),42) as fresh:
            with self.assertRaises(ValueError):
                fresh.step(self.x)
            with self.assertRaises(ValueError):
                fresh.step(None)
        self.assertNotEqual(draw(983,32)['paths'],self.s['paths'])
