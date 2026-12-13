"""Two views of one native city run. All times are seconds relative to its start."""
from hashlib import sha256
from math import fsum, isclose, isfinite

import numpy as np

from .environment_b_pair import H, require, stats


def _digest(a):
    return sha256(np.ascontiguousarray(a)).hexdigest()


def _delay(a, e, cutoff):
    """Signed absolute terminal timestamps, zero only for in-flight requests."""
    done = e != 0
    dt = np.abs(e[done]) - a[done]
    expired = e[done] < 0
    require((np.abs(e) <= cutoff).all(), "Future terminal")
    require(((dt >= 0.) & (dt <= 1.50000001)).all(), "Invalid completion time")
    require(np.allclose(dt[expired], 1.5, rtol=0, atol=1e-8), "Wrong timeout instant")
    require((a[~done] + 1.5 > cutoff).all(), "Unsettled past deadline")
    return np.where(expired, 11.5, dt)


def _cohort(t, a, e, holding, switch):
    """Recompute independently with the original city reporting function."""
    require((e != 0).all(), "Incomplete arrival cohort")
    if len(a):
        metrics = stats(np.where(e < 0, -1., e - a))
    else:
        metrics = dict(arrived=0, completed=0, timeouts=0, completed_ms=None,
                       p99_completed_ms=None, penalized_ms=None)
    reward = -.01 * (metrics["penalized_ms"] or 0.) - holding - switch
    return dict(t=t, gs=t+1, holding=holding, switch=switch, reward=reward,
                terminal_sha256=_digest(e), **metrics)


class Ledger:
    """Pay once per observed terminal, using the denominator at arrival.

    Request IDs are indices into cumulative, time-ordered float64 vectors.
    The 1.5 s deadline is shorter than H, so only the previous window can
    carry unsettled IDs. Checkpoints store their IDs and prefix checksums.
    The caller must also restore the native state and the original vectors.
    """

    def __init__(self):
        self._n = 0
        self._pending = np.empty(0, dtype=np.intp)
        self._a_sha = self._e_sha = sha256().hexdigest()
        self._cohorts = []
        self._payments = []
        self._final = False

    def pay(self, t, arrivals, ends, holding, switch, final):
        """Settle through (t+1)*H, including the scoring tail only if final."""
        require(not self._final and isinstance(t, (int, np.integer))
                and not isinstance(t, bool) and t == len(self._payments), "Bad ledger clock")
        require(isinstance(final, (bool, np.bool_)), "Invalid final flag")
        t, final = int(t), bool(final)
        holding, switch = float(holding), float(switch)
        require(isfinite(holding+switch) and min(holding, switch) >= 0.
                and (t > 0 or switch == 0.), "Invalid fees")
        a, e = np.asarray(arrivals), np.asarray(ends)
        n = self._n
        require(a.dtype == e.dtype == np.float64 and a.ndim == 1
                and a.shape == e.shape and len(a) >= n, "Invalid cumulative vectors")
        # An old terminal is immutable. Only the pending slots may change.
        carried = self._pending
        earlier = e[:n].copy()
        earlier[carried] = 0.
        require(_digest(a[:n]) == self._a_sha and _digest(earlier) == self._e_sha,
                "Rewritten arrival or terminal")
        boundary = (t+1)*H
        cutoff = boundary + (1.50001 if final else 0.)
        require((a[n:] >= t*H).all() and (a[n:] < cutoff).all()
                and (np.diff(a[n:]) >= 0.).all(), "Invalid arrival clock")
        stop = n + int(np.searchsorted(a[n:], boundary))
        _delay(a[stop:], e[stop:], cutoff)  # Tail arrivals compete but earn no credit.
        debt = _delay(a[carried], e[carried], cutoff)
        current = _delay(a[n:stop], e[n:stop], cutoff)
        pending = n + np.flatnonzero(e[n:stop] == 0.)
        require(len(debt) == len(carried) and (not final or not len(pending)),
                "Unsettled targets")
        rows = []
        deferred = 0.
        if len(carried):
            prev = self._payments[-1]
            start = n - prev["arrived"]
            require((np.abs(e[carried]) > t*H).all(), "Backdated terminal")
            deferred = float(debt.sum()) / prev["arrived"]
            rows.append(_cohort(t-1, a[start:n], e[start:n], prev["holding"], prev["switch"]))
        if not len(pending):
            rows.append(_cohort(t, a[n:stop], e[n:stop], holding, switch))

        penalty = 10. * (deferred + float(current.sum()) / max(1, stop-n))
        payment = dict(t=t, gs=t+1, arrived=stop-n, settled=len(current)+len(debt),
                       carried=len(carried), pending=len(pending), holding=holding, switch=switch,
                       reward=-penalty-holding-switch, tail_arrived=len(a)-stop,
                       tail_pending=int(np.count_nonzero(e[stop:] == 0.)), final=final)
        if final:
            paid = self._payments + [payment]
            closed = self._cohorts + rows
            require(len(closed) == t+1 and sum(x["arrived"] for x in closed) == stop
                    and sum(x["settled"] for x in paid) == stop, "Request conservation")
            require(isclose(fsum(x["reward"] for x in closed), fsum(x["reward"] for x in paid),
                            rel_tol=1e-12, abs_tol=1e-10), "Reward conservation")
        # Commit only after validation. Do not retain mutable views into caller arrays.
        self._n, self._pending, self._final = stop, pending, final
        self._a_sha, self._e_sha = _digest(a[:stop]), _digest(e[:stop])
        self._cohorts.extend(rows)
        self._payments.append(payment)
        return payment.copy()

    def cohorts(self):
        """Original arrival-window Reward, available only after the true final tail."""
        require(self._final, "Trajectory still open")
        return [row.copy() for row in self._cohorts]
