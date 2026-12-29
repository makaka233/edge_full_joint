"""CPU work and software support checks for REBUILD190."""

from itertools import combinations
import json
import unittest

import numpy as np

from simulation.catalog184 import MEASUREMENT
from simulation.catalog190 import table190


class TestCatalog190(unittest.TestCase):
    def test_work_from_measured_cpu_times(self):
        data = json.loads(MEASUREMENT.read_text("utf-8"))
        self.assertEqual(data["template_count"], 128)
        for q in ("p25", "median", "p75"):
            table = table190(quantile=q)
            self.assertEqual(table.shape, (32, 8))
            self.assertEqual(table.dtype, np.float64)
            self.assertTrue(table.flags.c_contiguous)
            self.assertTrue(np.isfinite(table).all() and (table > 0).all())
            np.testing.assert_array_equal(table[:8], np.ones((8, 8)))
            # Check the native row-major lookup, including fixed costs.
            flat = table.ravel(order="C")
            for first, fixed, count, optimized in (
                (8, 1488, 3, (1, 3, 5, 7)),
                (16, 768, 3, (2, 3, 6, 7)),
                (24, 768, 2, (4, 5, 6, 7)),
            ):
                for version, dim in enumerate((16, 32, 64, 128) * 2):
                    stats = data["statistics"][str(dim)]
                    for build in range(8):
                        backend = "simd" if build in optimized else "auto"
                        ns = stats[backend]["cpu_ns_per_distance"][q]
                        actual = fixed + count * 128 * (16 / dim) * 2.1 * ns
                        reference = fixed + count * 3072
                        index = 8 * (first + version) + build
                        self.assertAlmostEqual(flat[index] * reference, actual, places=10)

    def test_partial_support_can_reverse_equal_capacity_rank(self):
        table = table190()
        # Two sites with complementary search/verification builds, 16-D.
        self.assertLess(table[16, 2], table[16, 4])
        self.assertGreater(table[24, 2], table[24, 4])
        # No reversals for builds where one support set includes the other.
        for a, b in combinations(range(8), 2):
            diff = table[:, a] - table[:, b]
            crosses = diff.min() < 0 < diff.max()
            self.assertEqual(crosses, (a & b) not in (a, b))


if __name__ == "__main__":
    unittest.main()
