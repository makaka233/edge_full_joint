"""Small accounting fixtures. No experimental trajectories or native calls."""
import unittest
import numpy as np

if __package__:
    from .report_rebuild130 import clear, measured, paired_days, service_gap, valid
else:
    from report_rebuild130 import clear, measured, paired_days, service_gap, valid


def step(n, t, area, age=0., reason=0, cpu=0., wire=0.):
    return dict(report=dict(time=t,arrived=n,age=age),fingerprint=217,
                risk=dict(reason=reason,area=area),busy=[cpu]+[0.]*31+[wire]+[0.]*103)


class TestCapacity(unittest.TestCase):
    def test_filter_checks_all_boundaries(self):
        rows = [step(200,7200,9000,7200),step(400,14400,9200,0)]
        self.assertTrue(valid(rows,2))
        self.assertFalse(clear(rows,2))
        rows[0]["report"]["age"] = 910
        self.assertTrue(clear(rows,2))
        self.assertFalse(clear(rows,2,900))

    def test_censored_prefix(self):
        rows = [step(15,7200,100),step(20,8000,300,reason=2)]
        self.assertTrue(clear(rows,1))
        self.assertFalse(valid(rows,2))
        self.assertFalse(clear(rows,3))
        self.assertIsNone(measured(rows,2))
        self.assertIsNone(measured(rows,3))

    def test_weighted_nonoverlap(self):
        rows = [step(10,7200,2),step(30,14400,5),step(50,21600,10)]
        self.assertEqual(measured(rows,3,1),200.)
        self.assertEqual(measured(rows,2,1),150.)
        self.assertAlmostEqual(measured(rows,2),5000/30)

    def test_service_and_competition(self):
        a = step(10,7200,10,cpu=3,wire=2)
        b = step(10,7200,14,cpu=2,wire=4)
        np.testing.assert_allclose(service_gap(a,b),[-100,200,300])
        b["fingerprint"] += 1
        with self.assertRaises(AssertionError):
            service_gap(a,b)
        b["fingerprint"] -= 1
        b["report"]["time"] = 168*7200+1
        with self.assertRaises(AssertionError):
            service_gap(b,b)

    def test_tail_attributed_to_last_day(self):
        def series(tail):
            rows = []
            for j in range(1,169+bool(tail)):
                n = 10*min(j,168)
                t = 7200*j if j<=168 else 1209601
                age = .5 if j==168 and tail else 0.
                area = n+int(j==169)
                row = step(n,t,area,age)
                row["report"].update(completed=n-int(bool(age)),delay=area-age,
                                     pending=int(bool(age)),done=(j==168+bool(tail)))
                row["risk"].update(pending=int(bool(age)),time=t)
                rows.append(row)
            return rows
        a,b = series(False),series(True)
        daily,n = paired_days(a,b)
        np.testing.assert_array_equal(daily,[0]*13+[1])
        np.testing.assert_array_equal(n,[120]*14)
        b[24]["fingerprint"] += 1
        with self.assertRaises(AssertionError):
            paired_days(a,b)
