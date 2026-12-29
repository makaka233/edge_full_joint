"""No archived data, simulator, inference or native kernel required."""
import unittest
import numpy as np

from research.REBUILD192 import gap_login as g


def sample(i, n, mean, duration):
    h = np.zeros(32768, dtype=np.int64)
    h[int(np.floor((24+np.log2(duration))*512))] = n
    return dict(index=i, hash=i, requests=n, total=n*mean, hist=h, peak=3, tail_s=1.,
                maximum=duration, components=np.array([[n*mean, 0, 0, 0], [0, 0, 0, 0]]),
                bounds=n*np.array([.01, .02, .03, .04]))


class Gap(unittest.TestCase):
    def test_quantiles_pool_before_reading(self):
        low, high = sample(1, 999, .5, .5), sample(2, 1, 256., 256.)
        result = g.pooled([low, high])
        self.assertLess(result["p999"], .501)
        self.assertEqual(result["at_least_s"][128]["requests"], 1)
        a, b = result["at_least_s"][256]["contribution_s"]
        self.assertEqual(a, .256)
        self.assertLess(b, .257)

    def test_mismatched_stream(self):
        rows = [sample(1, 3, .3, .3), sample(2, 10, .4, .4)]
        for name in ("requests", "hash", "index"):
            changed = [dict(rows[0], **{name: 1234}), rows[1]]
            with self.assertRaisesRegex(ValueError, "unpaired"):
                g.change(rows, changed)

    def test_gap_is_not_per_system_oracle(self):
        # Both policies score .5 on the whole panel. Choosing per-system minima
        # after observation would fabricate a positive witnessed improvement.
        a = [sample(1, 5, .3, .3), sample(2, 5, .7, .7)]
        b = [sample(1, 5, .7, .7), sample(2, 5, .3, .3)]
        result = g.group({512: a, 1000: a, 1536: b})
        np.testing.assert_allclose(result["gap"]["possible_d_improvement_s"], [0., .46])
        np.testing.assert_allclose(result["gap"]["possible_joint_improvement_s"], [0., .47])
        delta = result["comparisons"]["512_1536"]
        self.assertAlmostEqual(delta["gross_pos_s"], -delta["gross_neg_s"])
        self.assertEqual(delta["improved"], 1)

    def test_earlier_policy_can_witness_positive_gap(self):
        a = [sample(1, 10, .3, .3), sample(2, 5, .6, .6)]
        b = [sample(1, 10, .6, .6), sample(2, 5, .3, .3)]
        result = g.group({512: a, 1000: b, 1536: b})
        np.testing.assert_allclose(result["gap"]["possible_d_improvement_s"], [.1, .46])
        self.assertAlmostEqual(result["comparisons"]["512_1536"]["saving_s"], -.1)

    def test_old_waiting_time_is_not_current_residence(self):
        f = np.zeros((2, 24))
        f[0, 20:22] = [60, 160]
        f[1, 20:22] = [210, 212]
        f[1, 2:4] = [150, 52]
        totals = g.reconcile_frame(f, 1)
        self.assertEqual(totals["completion_minus_residence_s"], 98.)
        f[1, 3] = 150
        with self.assertRaises(AssertionError):
            g.reconcile_frame(f, 1)

    def test_screen_does_not_rank_by_future_load(self):
        rows = [dict(index=1, step=j, predicted=j, previous_frame=j,
                     prior_backlog=0, residual_cpu_s=j, cpu_occupancy=20-j, peak=j+10)
                for j in range(20)]
        report = g.screen(rows)
        self.assertEqual(report["scores"]["predicted"]["worst_ten_hits"], 0)
        self.assertEqual(report["worst_cpu"][0]["rank"]["predicted"], 20)
        self.assertEqual(report["scores"]["prior_backlog"]["selected"], 20)


if __name__ == "__main__":
    unittest.main()
