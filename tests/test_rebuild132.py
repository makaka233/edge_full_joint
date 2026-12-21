import unittest

if __package__:
    from .report_rebuild132 import paired, summarize, weighted, action
else:
    from report_rebuild132 import paired, summarize, weighted, action


def item(seed,seconds,n=10,age=0.):
    area = n*seconds if seconds is not None else 10.
    step = dict(report=dict(delay=area-age,completed=n,age=age),packed="ff"*88,lp=-2.)
    return dict(seed=seed,n=n,area=area,f=int(seconds is None),steps=[step])


class Convergence(unittest.TestCase):
    def test_common_windows_and_harm(self):
        a = [item(1,3),item(1,2),item(2,5),item(2,4)]
        b = [item(1,1),item(1,None),item(2,1),item(2,1)]
        result = paired(a,b)
        self.assertEqual(result["n"],3)
        self.assertEqual(result["wins"],1)
        self.assertEqual(result["stops"],[1,0])
        self.assertFalse(result["passed"])
        with self.assertRaises(ValueError):
            weighted(b)

    def test_request_weighting(self):
        a = [item(1,2),item(2,1,30)]
        b = [item(1,1),item(2,1,30)]
        z = paired(a,b)
        self.assertEqual(z["delta"],250)
        self.assertEqual(z["dropmin"],0)
        self.assertEqual(z["dropmax"],1000)
        self.assertEqual(z["sub"],0)
        self.assertIsNone(z["subgap"])

    def test_boundary_and_severity(self):
        a = [item(1,20,500,7200),item(2,.5)]
        b = [item(1,10,500),item(2,.6)]
        z = paired(a,b)
        self.assertEqual(z["edge"],1)
        self.assertEqual(z["edgegap"],-100)
        self.assertEqual(z["bad"],[0,0])
        self.assertEqual(summarize(b)["severe"],1)
        self.assertFalse(z["passed"])

    def test_no_completers(self):
        s = [item(1,None)]
        self.assertIsNone(summarize(s)["mean"])
        self.assertFalse(paired(s,s)["passed"])
        self.assertEqual(action(s)["halves"],22)
        with self.assertRaises(AssertionError):
            paired(s,[item(2,1)])
