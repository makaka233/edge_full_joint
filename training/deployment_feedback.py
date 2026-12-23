"""Agent-D feedback with separate failure, window and settled outcomes."""
from dataclasses import dataclass
from math import fsum, isclose, isfinite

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


def population_accounting(rows):
    """Keep every observed request, including stopped and unfinished episodes.

    Observed residence is not a prediction of the unobserved suffix. Request
    quantiles cannot be recovered from the aggregate reports stored by the DLL.
    This is reporting only: it supplies no reward or policy input.
    """
    if not rows:
        raise ValueError("empty evaluation population")
    counts = dict.fromkeys(("settled", "window", "risk", "interrupted"), 0)
    arrived = completed = pending = 0
    delay, age, areas = [], [], []
    for row in rows:
        status = row["status"]
        if status not in counts or not row["steps"]:
            raise ValueError("missing outcome or final report")
        # Legacy files do not store horizon. A window ends at its recorded
        # decision count; other statuses must obey the full 168-period task.
        horizon = len(row["steps"]) if status == "window" else PERIODS
        audited = outcome(row["steps"], horizon)
        if audited.status != status:
            raise ValueError("outcome label disagrees with audited trajectory")
        report = row["steps"][-1]["report"]
        a, c, p = (report[k] for k in ("arrived", "completed", "pending"))
        d, g = report["delay"], report["age"]
        if (any(not isinstance(v, int) or isinstance(v, bool) or v < 0 for v in (a, c, p))
                or a != c+p or a != row["arrivals"] or p != row["pending"]
                or not all(isfinite(v) and v >= 0 for v in (d, g, row["area"]))
                or not isclose(d+g, row["area"], rel_tol=1e-8, abs_tol=1e-6)
                or not isclose(audited.area, row["area"], rel_tol=1e-8, abs_tol=1e-6)
                or (status == "settled" and (p or g or not report["done"]))
                or (report["done"] and status != "settled")):
            raise ValueError("inconsistent population accounting")
        counts[status] += 1
        arrived += a
        completed += c
        pending += p
        delay.append(d)
        age.append(g)
        areas.append(row["area"])
    total = fsum(areas)
    all_settled = counts["settled"] == len(rows)
    return dict(
        episodes=len(rows), outcomes=counts,
        protected_stop_fraction=counts["risk"]/len(rows),
        observed_arrivals=arrived, observed_completions=completed,
        pending=pending, completed_delay_seconds=fsum(delay),
        unfinished_age_seconds=fsum(age), observed_residence_seconds=total,
        observed_residence_per_arrival_s=total/arrived if arrived else None,
        completed_requests_mean_s=fsum(delay)/completed if completed else None,
        all_episodes_naturally_settled=all_settled,
        full_population_end_to_end_mean_s=total/arrived if all_settled and arrived else None,
        request_delay_quantiles_s=None,
        quantiles_unavailable_reason="Only request counts and delay sums were recorded.",
        interpretation=("Observed residence includes failures and unfinished ages. "
                        "Different stopping times give different observed populations; "
                        "this ratio is not full-horizon end-to-end latency."))
