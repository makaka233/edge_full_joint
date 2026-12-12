"""Activity-dependent mobile service mix, independent of the execution network."""
from hashlib import sha256

import numpy as np

from .prototype_demand import PrototypeDemand


class UrbanDemand(PrototypeDemand):
    """Change only the service draw after the original mobile arrival is accepted."""

    def __init__(self, spec, key):
        super().__init__({"days": spec["days"]}, key)
        if not np.array_equal(self.mobile_services, [1, 2, 5, 8, 9]):
            raise ValueError("Unexpected mobile service order")
        weights = np.array(spec["urban"]["context_weights"], dtype=float, copy=True)
        if (weights.shape != (5, 5) or not np.isfinite(weights).all()
                or (weights < 0).any() or not (weights > 0).any(axis=1).all()):
            raise ValueError("Expected five nonnegative finite service weights per activity with positive mass")
        self.weights = weights


def reference_counts(city, day, key):
    """Count one historical day, checking identities before hashing the raw requests."""
    source = UrbanDemand(city, key)
    original = PrototypeDemand({"days": city["days"]}, key)
    counts = np.empty((12, 32, 10), dtype=np.int64)
    hashes = []
    for period in range(12):
        step = day * 12 + period
        rows, prior = source.requests(step), original.requests(step)
        if (len(rows) != len(prior)
                or any(not np.array_equal(rows[k], prior[k]) for k in ("seconds", "uid", "ap"))
                or np.any((rows["uid"] < 0) & (rows["service"] != prior["service"]))):
            raise ValueError(f"Unexpected external demand drift at step {step}")
        counts[period] = np.bincount(10 * rows["ap"].astype(int) + rows["service"],
                                     minlength=320).reshape(32, 10)
        hashes.append(sha256(rows).hexdigest())
    return counts, hashes
