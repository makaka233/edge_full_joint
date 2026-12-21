import unittest

if __package__:
    from .report_rebuild131 import align, common, comparisons, decompose, KEYS, mean, severe
else:
    from report_rebuild131 import align, common, comparisons, decompose, KEYS, mean, severe


def item(d,n=5):
    return dict(area=0 if d is None else d*n,n=n,age=0.,reason=2 if d is None else 0,d=d)


def record(a,b,c,d,n=5):
    return dict(seed=1,start=0,**{k:item(t,n) for k,t in zip(KEYS,[a,b,c,d])})


class Reliability(unittest.TestCase):
    def test_destination_alignment(self):
        groups = [[dict(x=i,own=i,away=10+i) for _ in range(4)] for i in (0,1)]
        log = dict(seed=42,eligible=True,boundaries=[dict(snap=dict(report=dict(age=i))) for i in (0,1)],
                   arms={"12401-0":groups,"12401-24":groups})
        r = align([log],12401)
        self.assertEqual([(x["start"],x["0D"],x["24X"]) for x in r],[(0,0,11)]*4+[(1,1,10)]*4)

    def test_no_matching_effect(self):
        self.assertEqual(decompose([record(2,2,1,1)]),[1000,1000,0,0,0])

    def test_bad_swapped_is_not_real_improvement(self):
        self.assertEqual(decompose([record(2,2,2,4)]),[0,-1000,0,1000,1000])

    def test_weights_and_screening(self):
        r = [record(2,2,1,1),record(4,4,3,3,15)]
        self.assertEqual(mean(r,"0D"),3500)
        r[0]["0X"]["age"] = 7200
        self.assertFalse(common(r[0],KEYS,7200))
        self.assertTrue(common(r[0],["0D","24D"],7200))
        r[0]["start"] = 900
        self.assertFalse(common(r[0],["0D","24D"],900))

    def test_stops_have_no_complete_mean(self):
        r = record(2,3,None,4)
        self.assertFalse(common(r,KEYS))
        self.assertTrue(severe(r["24D"]))
        self.assertTrue(severe(item(10)))
        self.assertEqual(comparisons([r],"0D","24D")[:7],[1,0,1,0,0,0,"—"])
        with self.assertRaises(AssertionError):
            mean([r],"24D")
