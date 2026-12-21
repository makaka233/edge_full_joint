"""Agent-D feedback with separate failure, window and settled outcomes."""
from dataclasses import dataclass
from math import fsum, isclose, isfinite
import numpy as np

NOMINAL = 880_200
PERIODS = 168


@dataclass(frozen=True)
class Outcome:
    status: str
    reason: int
    arrivals: int
    pending: int
    area: float
    increments: tuple
    horizon: int

    @property
    def rewards(self):
        # Diagnostics for any observed prefix, including interrupted paths.
        return tuple(-x/NOMINAL for x in self.increments)

    @property
    def failure(self):
        if self.status == "interrupted":
            return None
        return int(self.status == "risk")

    @property
    def delay(self):
        return self.area/self.arrivals if self.status == "settled" and self.arrivals else None


def outcome(steps, horizon):
    """Consecutive reports from an empty episode. Tail belongs to action 168."""
    if not steps or not 1 <= horizon <= PERIODS:
        raise ValueError("missing episode or invalid horizon")
    delta = []
    area = time = 0.
    arrived = completed = 0
    status = "interrupted"
    for j, step in enumerate(steps, 1):
        if status != "interrupted" or (j > horizon and horizon != PERIODS):
            raise ValueError("step after termination")
        r, f = step["report"], step["risk"]
        reason = f["reason"]
        if (reason not in (0, 1, 2, 3) or (reason and r["done"])
                or r["pending"] != r["arrived"]-r["completed"] or r["pending"] < 0
                or r["pending"] != f["pending"] or r["arrived"] < arrived
                or r["completed"] < completed or (j > PERIODS and r["arrived"] != arrived)
                or not isfinite(r["time"]) or not time < r["time"] == f["time"]
                or not isfinite(f["area"]) or f["area"] < area
                or not isclose(r["delay"]+r["age"], f["area"], rel_tol=1e-8, abs_tol=1e-6)):
            raise ValueError("inconsistent accounting")
        if j <= PERIODS and (r["time"] > j*7200 or (not reason and r["time"] != j*7200)):
            raise ValueError("incomplete decision period")
        diff = f["area"]-area
        if j <= PERIODS:
            delta.append(diff)
        else:
            delta[-1] += diff
        area, time = f["area"], r["time"]
        arrived, completed = r["arrived"], r["completed"]
        if reason:
            status = "risk"
        elif r["done"]:
            if j < PERIODS or r["pending"] or r["age"]:
                raise ValueError("false settlement")
            status = "settled"
        elif j == horizon < PERIODS:
            status = "window"
    if not isclose(fsum(delta), area, rel_tol=1e-12, abs_tol=1e-6):
        raise ArithmeticError("area mismatch")
    return Outcome(status, reason, arrived, r["pending"], area, tuple(delta), horizon)


def feedback(batch):
    """Coefficients multiplying each trajectory's log probability for descent.

    Use the sum of the weighted log probabilities. Do not divide by n again.
    """
    n = len(batch)
    if n < 2 or len({o.horizon for o in batch}) != 1:
        raise ValueError("need comparable trajectories")
    if any(o.failure is None for o in batch):
        raise ValueError("resume or account for interrupted sampling first")
    y = np.array([o.failure for o in batch], dtype=float)
    if y.all():
        return "stop", np.zeros(n)
    if y.any():
        return "risk", (y-y.mean())/(n-1)
    scale = NOMINAL*batch[0].horizon
    a = np.array([o.area for o in batch])/scale
    m = np.array([o.arrivals for o in batch])/scale
    if not m.any():
        return "empty", np.zeros(n)
    # Exact cancellation of equal per-request ratios, up to roundoff.
    w = (a*m.sum()-m*a.sum())/(n*(n-1))
    if not np.isfinite(w).all():
        raise ArithmeticError("invalid delay coefficients")
    return batch[0].status, w
