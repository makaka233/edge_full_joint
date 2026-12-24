"""REBUILD163 full-task costs and honest censored-request accounting.

The nominal request count only fixes units.  It never replaces the actual
arrival count when reporting end-to-end latency.  No simulator or policy is
called here, and unfinished administrative truncations have no training cost.
"""
from collections import Counter
from collections.abc import Mapping
from dataclasses import asdict, is_dataclass
from math import fsum, isclose, isfinite
from numbers import Integral


PERIODS = 168
PERIOD_SECONDS = 7200
NOMINAL_REQUESTS_PER_PERIOD = 880_200
NOMINAL_REQUESTS = PERIODS * NOMINAL_REQUESTS_PER_PERIOD
AREA_LIMIT = 4_436_208_000.0
FAILURE_BASE_SECONDS = 60.0
FAILURE_REMAINDER_SECONDS = 30.0


class IncompleteTrajectory(ValueError):
    """A wall-clock/compute interruption is not a physical terminal outcome."""


def _number(value, name, *, nonnegative=True):
    if isinstance(value, bool):
        raise ValueError(f"{name} must be numeric, not boolean")
    value = float(value)
    if not isfinite(value) or (nonnegative and value < 0):
        raise ValueError(f"invalid {name}")
    return value


def _count(value, name):
    if isinstance(value, bool) or not isinstance(value, Integral) or value < 0:
        raise ValueError(f"invalid {name}")
    return int(value)


def _report_fields(report):
    if is_dataclass(report):
        report = asdict(report)
    if not isinstance(report, Mapping):
        raise TypeError("report must be a Report or mapping")
    r = {key: _count(report[key], key) for key in ("arrived", "completed", "pending")}
    r.update({key: _number(report[key], key) for key in ("time", "delay", "age")})
    if not isinstance(report["done"], bool):
        raise ValueError("done must be boolean")
    r["done"] = report["done"]
    if r["arrived"] != r["completed"] + r["pending"]:
        raise ValueError("request conservation failure")
    return r


def terminal_metrics(report, risk, *, periods=PERIODS):
    """Account for a full 168-period task, including a possible unfinished tail.

    This accepts an intermediate report for diagnostics, returning ``cost=None``
    and ``risk_failure=None``.  Only the native ``done``/``reason`` fields can
    establish terminality.  Counts and physical residence remain in all cases.
    """
    if isinstance(periods, bool) or periods != PERIODS:
        raise ValueError("paired learning requires the complete 168-period task")
    if not isinstance(risk, Mapping):
        raise TypeError("risk must be a mapping")
    r = _report_fields(report)
    reason = _count(risk["reason"], "risk reason")
    if reason not in (0, 1, 2, 3):
        raise ValueError("unknown native risk reason")
    if _count(risk["pending"], "risk pending") != r["pending"]:
        raise ValueError("risk pending disagrees with report")
    if _number(risk["time"], "risk time") != r["time"]:
        raise ValueError("risk time disagrees with report")
    area = r["delay"] + r["age"]
    if not isclose(_number(risk["area"], "risk area"), area,
                   rel_tol=1e-8, abs_tol=1e-6):
        raise ValueError("risk area disagrees with observed residence")
    if reason and r["done"]:
        raise ValueError("protection and natural settlement are distinct outcomes")
    horizon_seconds = PERIODS * PERIOD_SECONDS
    if r["done"] and (r["time"] < horizon_seconds or r["pending"] or r["age"]):
        raise ValueError("false full-task settlement")
    if r["done"] and area > AREA_LIMIT * (1 + 1e-8):
        raise ValueError("settlement exceeds the native cumulative-area protection")
    status = "risk" if reason else "settled" if r["done"] else "interrupted"
    failure = int(bool(reason)) if status != "interrupted" else None
    if status == "settled":
        cost = area / NOMINAL_REQUESTS
    elif status == "risk":
        cost = FAILURE_BASE_SECONDS + FAILURE_REMAINDER_SECONDS * max(
            0.0, (horizon_seconds - r["time"]) / horizon_seconds)
    else:
        cost = None
    observed_mean = area / r["arrived"] if r["arrived"] else None
    completed_mean = r["delay"] / r["completed"] if r["completed"] else None
    return dict(
        status=status, terminal=status != "interrupted", risk_failure=failure,
        cost=cost, cost_unit="nominal-request seconds or absorbing failure cost",
        nominal_requests=NOMINAL_REQUESTS, horizon_seconds=horizon_seconds,
        seconds=r["time"], reason=reason, arrivals=r["arrived"],
        completed=r["completed"], pending=r["pending"], area=area,
        completed_delay_seconds=r["delay"], unfinished_age_seconds=r["age"],
        observed_residence_per_arrival_s=observed_mean,
        completed_requests_mean_s=completed_mean,
        true_end_to_end_mean_s=observed_mean if status == "settled" else None,
        observed_severe=bool(reason or (observed_mean is not None and observed_mean >= 10)),
        request_delay_quantiles_s=None,
    )


def terminal_cost(report, risk, *, periods=PERIODS):
    """Return the declared task cost, never a fabricated unfinished suffix."""
    result = terminal_metrics(report, risk, periods=periods)
    if not result["terminal"]:
        raise IncompleteTrajectory("no natural settlement or native protection outcome")
    return result["cost"]


def pair_signal(left, right, *, multiplier, eta=168.0, first_interval_area_delta=None):
    """Cost(left)-cost(right), with an optional measured physical decomposition.

    ``eta`` is a log-odds update scale, not additional information or a variance
    reduction method.  ``first_interval_area_delta`` must be the measured
    difference of residence increments during the intervened decision interval.
    It is diagnostic only: the target always retains the entire terminal cost.
    """
    multiplier = _number(multiplier, "risk multiplier")
    eta = _number(eta, "eta")
    if eta <= 0:
        raise ValueError("eta must be positive")
    for row in (left, right):
        if not row["terminal"] or row["status"] not in ("risk", "settled"):
            raise IncompleteTrajectory("both physical continuations must terminate")
        if row["risk_failure"] != int(row["status"] == "risk"):
            raise ValueError("inconsistent terminal failure indicator")
        _number(row["cost"], "terminal cost")
    settled = left["status"] == right["status"] == "settled"
    if settled and left["arrivals"] != right["arrivals"]:
        raise ValueError("paired settled branches must have the same scored arrivals")
    delta_cost = float(left["cost"] - right["cost"])
    delta_failure = int(left["risk_failure"] - right["risk_failure"])
    delta_g = delta_cost + multiplier * delta_failure
    result = dict(
        delta_cost=delta_cost, delta_failure=delta_failure, delta_g=delta_g,
        eta=eta, eta_delta_g=eta * delta_g, multiplier=multiplier,
        both_settled=settled,
        true_end_to_end_delta_s=(left["true_end_to_end_mean_s"] -
                                 right["true_end_to_end_mean_s"]) if settled else None,
        first_interval_nominal_delta_s=None, observed_later_nominal_delta_s=None,
        linear_residence_decomposition_valid=settled and first_interval_area_delta is not None,
    )
    if first_interval_area_delta is not None:
        delta_first = _number(first_interval_area_delta, "first interval area delta",
                              nonnegative=False) / NOMINAL_REQUESTS
        result["first_interval_nominal_delta_s"] = delta_first
        result["observed_later_nominal_delta_s"] = (
            (left["area"] - right["area"]) / NOMINAL_REQUESTS - delta_first)
    return result


def population_metrics(rows):
    """Request-weighted accounting without dropping risk or censored episodes."""
    rows = list(rows)
    if not rows:
        raise ValueError("empty population")
    statuses = Counter(row["status"] for row in rows)
    if set(statuses) - {"settled", "risk", "interrupted"}:
        raise ValueError("unknown population status")
    arrivals = sum(row["arrivals"] for row in rows)
    completed = sum(row["completed"] for row in rows)
    area = fsum(row["area"] for row in rows)
    delay = fsum(row["completed_delay_seconds"] for row in rows)
    age = fsum(row["unfinished_age_seconds"] for row in rows)
    all_terminal = not statuses["interrupted"]
    all_settled = statuses["settled"] == len(rows)
    return dict(
        episodes=len(rows), outcomes=dict(statuses), observed_arrivals=arrivals,
        observed_completions=completed, pending=sum(row["pending"] for row in rows),
        observed_residence_seconds=area, completed_delay_seconds=delay,
        unfinished_age_seconds=age,
        observed_residence_per_arrival_s=area / arrivals if arrivals else None,
        completed_requests_mean_s=delay / completed if completed else None,
        full_population_end_to_end_mean_s=area / arrivals if all_settled and arrivals else None,
        protected_stop_fraction=statuses["risk"] / len(rows) if all_terminal else None,
        observed_protected_stop_fraction=statuses["risk"] / len(rows),
        mean_cost=fsum(row["cost"] for row in rows) / len(rows) if all_terminal else None,
        all_episodes_naturally_settled=all_settled,
        request_delay_quantiles_s=None,
    )
