"""Request conservation and offline reporting."""
from unittest import TestCase


class TestPopulationAccounting(TestCase):
    @staticmethod
    def row(status, arrived, completed, delay, age):
        pending = arrived-completed
        count = 168 if status == "settled" else 1
        steps = []
        for i in range(1, count+1):
            final = i == count
            n = arrived if final else 0
            c = completed if final else 0
            p = pending if final else 0
            d, g = (delay, age) if final else (0., 0.)
            report = dict(arrived=n, completed=c, pending=p, delay=d, age=g,
                          time=i*7200., done=final and status == "settled")
            risk = dict(time=i*7200., area=d+g, pending=p,
                        reason=2 if final and status == "risk" else 0)
            steps.append(dict(report=report, risk=risk))
        return dict(status=status, arrivals=arrived, pending=pending, area=delay+age,
                    steps=steps)

    def test_failure_and_unfinished_requests_remain_in_population(self):
        from training.deployment_feedback import population_accounting
        good = self.row("settled", 100, 100, 20., 0.)
        bad = self.row("risk", 100, 10, 30., 9000.)
        result = population_accounting([good, bad])
        self.assertEqual(result["observed_arrivals"], 200)
        self.assertEqual(result["pending"], 90)
        self.assertEqual(result["observed_residence_per_arrival_s"], 45.25)
        self.assertEqual(result["protected_stop_fraction"], .5)
        self.assertAlmostEqual(result["completed_requests_mean_s"], 50/110)
        self.assertIsNone(result["full_population_end_to_end_mean_s"])
        self.assertIsNone(result["request_delay_quantiles_s"])
        # Even zero unfinished requests at a short window is not two-week settlement.
        window = self.row("window", 100, 100, 20., 0.)
        self.assertIsNone(population_accounting([window])["full_population_end_to_end_mean_s"])

    def test_complete_request_weighting_and_conservation(self):
        from training.deployment_feedback import population_accounting
        small = self.row("settled", 10, 10, 10., 0.)
        large = self.row("settled", 100, 100, 20., 0.)
        result = population_accounting([small, large])
        self.assertAlmostEqual(result["full_population_end_to_end_mean_s"], 30/110)
        self.assertNotEqual(result["full_population_end_to_end_mean_s"], .6)
        large["steps"][-1]["report"]["age"] = 1.
        with self.assertRaisesRegex(ValueError, "inconsistent"):
            population_accounting([small, large])

    def test_short_or_risk_trajectory_cannot_claim_full_end_to_end_latency(self):
        from training.deployment_feedback import population_accounting
        short = self.row("window", 100, 100, 20., 0.)
        short["status"] = "settled"
        short["steps"][-1]["report"]["done"] = True
        with self.assertRaisesRegex(ValueError, "false settlement"):
            population_accounting([short])
        failed = self.row("risk", 100, 100, 20., 0.)
        failed["status"] = "settled"
        with self.assertRaisesRegex(ValueError, "outcome label"):
            population_accounting([failed])
