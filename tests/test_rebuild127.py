"""Analytic and bookkeeping tests for the paired policy gradient. No physical steps."""
import unittest
import numpy as np
import torch

from training.state_contrast import bound, pair_weights, view, period_result, TRAIN, TEST
from report_rebuild127 import extract, matched_gain, paired, reversals, shifts


def reward(v):
    return dict(d=1./v-1 if v else None)


class StateContrast(unittest.TestCase):
    def test_physical_destination(self):
        def tick(n,d):
            return dict(n=n,d=d,area=n*d,reason=0)
        a=dict(own=tick(10,.3),away=tick(20,11.))
        b=dict(own=tick(20,.4),away=tick(10,.5))
        arms={"12401-cross":[[a,a],[b,b]],"12401-plain":[[a,a],[b,b]]}
        data=[dict(seed=11,arms=arms)]
        key="12401-cross"
        own,away=extract(data,key),extract(data,key,"away")
        self.assertEqual([y["n"] for y in away[0]],[10,10,20,20])
        self.assertEqual(shifts(data,key),[4,2,2,0,0,1])
        self.assertEqual(reversals(data,key)[0][:7],[2,1,2,2,2,2,2])
        self.assertEqual(paired(away,own)[-1],"是")
        self.assertEqual(matched_gain(data,12401)[4],"0")
        a["own"]["reason"]=1
        a["own"]["d"]=None
        self.assertEqual(paired(away,own)[0],2)
        self.assertEqual(paired(away,own)[-1],"否")

    def test_signal(self):
        self.assertEqual(bound(None),0.)
        self.assertAlmostEqual(bound(0.),1.)
        self.assertAlmostEqual(bound(1.),.5)
        self.assertAlmostEqual(bound(199.),.005)
        a,b=dict(own=reward(.8),away=reward(.7)),dict(own=reward(.6),away=reward(.5))
        np.testing.assert_allclose(pair_weights([a,b],False),pair_weights([a,b],True))
        b["away"]=reward(.9)
        np.testing.assert_allclose(pair_weights([a,b],True),[.6,-.6])

    def test_expectation(self):
        # Enumerate the four ordered outcomes of two independent Bernoulli draws.
        for use_cross in (False,True):
            for p in (.1,.5,.9):
                own,other=(.25,.75),(.8,.5)
                rows = [dict(own=reward(x),away=reward(y)) for x,y in zip(own,other)]
                g=0.
                for i in range(2):
                    for j in range(2):
                        w=pair_weights([rows[i],rows[j]],use_cross)
                        g+=(1-p,p)[i]*(1-p,p)[j]*(w[0]*(i-p)+w[1]*(j-p))/2
                slope=own[1]-own[0]
                if use_cross:
                    slope+=slope-(other[1]-other[0])
                self.assertAlmostEqual(g,p*(1-p)*slope)

    def test_swap(self):
        def make(n):
            return tuple(torch.full(size,n) for size in [(24,32,8,2),(22,32),(32,5),(22,2),(104,),(3,)])
        x,y=make(0.),make(1.)
        for kind in ("real","cpu","history"):
            z=view(x,y,kind)
            torch.testing.assert_close(z[0],y[0] if kind=="history" else x[0])
            torch.testing.assert_close(z[2][:,0],y[2][:,0] if kind=="cpu" else x[2][:,0])
            torch.testing.assert_close(z[2][:,1:],x[2][:,1:])
            for i in (1,3,4,5):
                self.assertIs(z[i],x[i])
        self.assertFalse(x[2].any())
        self.assertTrue(set(TRAIN).isdisjoint(TEST))

    def test_inherited_work(self):
        t=dict(fingerprint=1,report=dict(arrived=410,completed=405,pending=5,delay=120.,age=7.,time=28800),
               risk=dict(area=127.,reason=0,pending=5))
        self.assertEqual(period_result(t,(310,77.))["d"],.5)
        t["risk"]["reason"]=2
        self.assertIsNone(period_result(t,(310,77.))["d"])
