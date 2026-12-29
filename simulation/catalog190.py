"""REBUILD190 site software profiles for the edge185 workload.

The measurements are CPU time for exact squared-L2 matching on one host.
We assume the fused search (PI), separate search (I) and verification (V)
modules can be deployed independently with either compiler vectorization
or the AVX2 kernel. The eight columns enumerate all combinations. They
describe synthetic software installations, not measured processor models.
"""

import numpy as np

from simulation.catalog187 import table187


def table190(*, quantile="median"):
    """Return C-order [kernel, site build] actual/reference CPU work.

    Build bits 0, 1, 2 enable AVX2 for PI, I, V respectively. All descriptor
    lengths in one module use the same backend. The workload still searches
    three levels and verifies two candidates. Only matching work changes.
    """
    compiler = table187(runtime="compiler", quantile=quantile, candidates=2)
    avx2 = table187(runtime="avx2", quantile=quantile, candidates=2)
    # Rows 0:8 are pure preprocessing, unaffected by distance matching.
    builds = np.arange(8)
    for bit, first in enumerate((8, 16, 24)):
        enabled = (builds & (1 << bit)) != 0
        rows = slice(first, first + 8)
        compiler[rows, enabled] = avx2[rows, enabled]
    return np.ascontiguousarray(compiler, dtype=np.float64)
