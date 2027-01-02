"""B generator and state cloning regression against the actual event library."""
import unittest
import numpy as np
from simulation.world205b import generate
from simulation.compare205 import layout,observe
from simulation.replay205b import DLL,Engine,fork,summary,probe

class PanelB(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.w=generate(205910)
        cls.x=layout(observe(cls.w,0),'cutbalance',513)

    def test_units_and_immutable_prefix(self):
        w=self.w
        later=generate(205910,2)
        for k in ('cpu','bw','scale','demand','ram','ssd','work','r','s','data'):
            np.testing.assert_array_equal(w[k],later[k][:len(w[k])])
        np.testing.assert_allclose(w['work'],w['ops'][:,None]/w['pf']+w['gb'][:,None]/w['bf'])
        self.assertEqual(len(set(w['work'].argmin(1))),1)
        volume=4*w['rows']*w['dim']/2**20
        volume[w['offset'][1:]-1]=0
        np.testing.assert_array_equal(w['data'],volume)
        self.assertFalse({'cores','freq','p','slots'}&w.keys())

    def test_independent_forks_and_drain(self):
        e=Engine(self.w,10112,DLL)
        try:
            e.run(self.x,450)
            with self.assertRaises(ValueError):fork(e)
            old=e.run(None,900)
            self.assertGreater(old['meta'][1],0)
            baseline={k:v.copy() for k,v in old.items()}
            def evaluate(key):
                _,r=probe(fork(e,key),self.x,930,old['meta'][0],old['seen'].sum())
                summary(r,930,self.w)
                return r
            replay=evaluate(0)
            other=evaluate(10237)
            self.assertFalse(np.array_equal(replay['meta'][6:8],other['meta'][6:8]))
            for k in baseline:np.testing.assert_array_equal(e.rec[k],baseline[k])
            physical=e.run(self.x,930,True)
            for k in physical:np.testing.assert_array_equal(physical[k],replay[k])
        finally:e.close()
