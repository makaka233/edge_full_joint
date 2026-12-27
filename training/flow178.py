"""Physical boundary used by REBUILD178. No policy or placement changes."""

import math
from pathlib import Path

import numpy as np

from simulation.agentd175_env import AgentDEnv, build_engine


ROOT = Path(__file__).resolve().parents[1] / "runs" / "results" / "REBUILD178"
PERIOD = 7200


def engine():
    return build_engine(output_dir=ROOT)


def _check(predicate, description):
    if not predicate:
        raise RuntimeError("Physical invariant failed: " + description)


def _inventory(obs):
    # CPU assignments include traffic currently in transit to that CPU.
    carry = obs["carry"][:, :32]
    return carry[..., 0] + carry[..., 2]


class World:
    """A streaming simulator. Terminal calls include natural cohort settlement.

    Each observation precedes the decision. Ordinary measurements are frozen at
    the next 7200 s boundary. Only scored dwell, cost, delay and the associated
    report include the terminal tail. No simulation label is a policy input here.
    """

    def __init__(self, dll, seed, periods):
        self._sim = AgentDEnv(dll, int(seed), int(periods))
        self._boundary = None

    def __enter__(self):
        return self

    def close(self):
        self._sim.close()

    def __exit__(self, *exc):
        self.close()

    def _state(self):
        if self._boundary is None:
            self._boundary = self._sim.observe()
        return self._boundary

    def observe(self):
        return {name: a.copy() if isinstance(a, np.ndarray) else a
                for name, a in self._state().items()}

    def fingerprint(self):
        """External input fingerprint, event count, dispatches and completions.

        Keep the four integers as Python integers or np.uint64 when storing.
        """
        return self._sim.fingerprint()

    def fork(self):
        branch = object.__new__(World)
        branch._sim = self._sim.fork()
        branch._boundary = None
        return branch

    def step(self, x):
        before = self._state()
        raw = np.asarray(x)
        if raw.shape != (22, 32) or not np.isin(raw, [0, 1]).all():
            raise ValueError("expected 22 x 32 binary action")
        used = raw.T @ before["stages"][:, 6:8]
        if not raw.any(axis=1).all() or (used > before["nodes"][:, 1:3]).any():
            raise ValueError("action violates physical capacity or stage coverage")
        y = self._sim.step(raw)
        self._boundary = None
        terminal = self._sim.t == self._sim.periods
        end = self._sim.t * PERIOD
        _check(bool(y["done"]) == terminal, "cohort boundary")
        _check(y["time"] >= end if terminal else y["time"] == end, "clock")
        _check(y["arrived"] == y["completed"] + y["pending"], "request balance")
        if terminal:
            _check(y["pending"] == 0 and y["age"] == 0, "unsettled requests")
        else:
            _check(y["tail"] == 0 and y["pending"] == y["boundary_pending"], "live tail")

        assigned = y["od"].sum(axis=1)
        _check(np.array_equal(assigned.ravel(), y["feedback"][:704]), "assignments")
        _check(not assigned[raw == 0].any(), "assignments to missing replica")
        inventory = _inventory(before) + assigned - y["completed_stage"]
        _check((inventory >= 0).all() and inventory.sum() <= y["boundary_pending"],
               "stage inventory at ordinary boundary")
        if not terminal:
            after = self._state()
            _check(np.array_equal(raw, after["previous"]), "action execution")
            _check(np.array_equal(_inventory(after), inventory), "cross-period inventory")

        # Account for cancellation in differences between large cumulative areas.
        atol = max(1.e-5, 32 * math.ulp(self._sim.area))

        def integral(lhs, rhs, title):
            _check(np.allclose(lhs, rhs, rtol=2.e-8, atol=atol), title)

        dwell = y["boundary_dwell"]
        cpu = dwell[:704].reshape(22, 32).sum(0)
        wire = dwell[704:2992].reshape(22, 104).sum(0)
        _check(0 <= y["tail"] <= y["cost"], "settlement charge")
        integral(y["delay"] + y["age"], self._sim.area, "accrued request seconds")
        integral(y["cost"], y["dwell"].sum(), "total dwell")
        integral(y["cost"] - y["tail"], dwell.sum(), "ordinary dwell")
        integral(y["bins"].sum(0), np.r_[cpu, wire], "residence by resource")
        integral(y["served"].sum(0), y["feedback"][2992:3128], "busy seconds")
        return y
