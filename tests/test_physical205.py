"""Assertions on the actual compiled 205 library. No planner trials on scored systems."""
import unittest
import numpy as np
from simulation.world205 import generate
from simulation.physical205 import Engine,summary
from simulation.compare205 import observe,layout,plan

class Physical(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.w=generate(205900)
        cls.o=observe(cls.w,0)
        cls.x=layout(cls.o,'cutbalance',300)

    def replay(self,x,t=75,whole=False,w=None,split=None):
        e=Engine(self.w if w is None else w,17833,whole=whole)
        try:
            if split is None:r=e.run(x,t,True)
            else:
                e.run(x,split)
                r=e.run(None,t,True)
            s=summary(r,t,e.w)
            self.assertTrue(s['meta']['numeric_pass'])
            return r
        finally:e.close()

    def test_isolation_and_semigroup(self):
        one=self.replay(self.x,308)
        self.replay(layout(self.o,'whole',501),whole=True)
        two=self.replay(self.x,308,split=151)
        for k in one:
            np.testing.assert_allclose(one[k],two[k],rtol=2e-13,atol=1e-10)
        w=generate(205901)
        self.assertFalse(np.array_equal(self.w['work'],w['work']))
        w=generate(205900,2)
        for k in ('cpu','scale','demand','bw'):
            np.testing.assert_array_equal(w[k][:len(self.w[k])],self.w[k])

    def test_upload_and_no_return(self):
        y=layout(self.o,'whole',301)
        full=self.replay(y,whole=True)
        loose=self.replay(self.x)
        self.assertEqual(full['stats'][:,20].sum(),0.)
        self.assertGreater(loose['stats'][:,20].sum(),0.)
        for other in (full,self.replay(self.x,w=dict(self.w,bw=self.w['bw']*1.1))):
            np.testing.assert_array_equal(other['meta'][6:8],loose['meta'][6:8])
            np.testing.assert_array_equal(other['seen'],loose['seen'])
            np.testing.assert_array_equal(other['stats'][:,3],loose['stats'][:,3])
        self.assertNotEqual(other['stats'][:,5].sum(),loose['stats'][:,5].sum())

    def test_step_and_physical_rejection(self):
        e=Engine(self.w,17833)
        try:
            with self.assertRaises(ValueError):e.run(self.x*0,30)
            e.run(self.x,60)
            self.assertGreater(e.rec['refs'].sum(),0)
            z=observe(self.w,0,self.x,refs=e.rec['refs'])
            y=layout(z,'mixed',601)
            self.assertIsNotNone(y)
            self.assertFalse(np.array_equal(y,self.x))
            summary(e.run(y,190,True),190,self.w)
        finally:e.close()
        with self.assertRaises(RuntimeError):self.replay(self.x,whole=True)
        for k in ('ssd','ram'):
            with self.assertRaises(ValueError):self.replay(self.x,w=dict(self.w,**{k:self.w[k]*0.001}))

    def test_uncontended_exact(self):
        # Single execution site, uploads only from that site and negligible
        # offered load. Count and fail on overlap rather than subtracting it.
        w=self.w.copy()
        w['cpu']=np.ones_like(w['cpu'])
        w['demand']=np.zeros_like(w['demand'])
        j=w['ram'].argmax()
        w['demand'][:,j,0]=.02
        y=self.x.copy()
        y[:w['offset'][1]]=False
        y[:w['offset'][1],j]=True
        w['ram']=w['ram']+w['r'].sum()
        w['ssd']=w['ssd']+w['s'].sum()
        self.assertFalse('p' in w)
        a=self.replay(y,350,w=w)
        self.assertEqual(a['meta'][2],1)
        self.assertGreater(a['stats'][0,0],0)
        self.assertAlmostEqual(a['stats'][0,4],a['offered'].sum(),places=9)
        self.assertEqual(a['stats'][0,5],0)

    def test_no_lookahead(self):
        w=generate(205900)
        for k in ('cpu','bw','scale','demand'):w[k][1:]*=.7
        z=observe(w,0)
        for k in z:np.testing.assert_equal(z[k],self.o[k])
        np.testing.assert_array_equal(plan(z,'balance',13)[0],plan(self.o,'balance',13)[0])
