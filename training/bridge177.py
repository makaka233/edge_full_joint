"""Audited REBUILD177 transport for the native event simulator.

One step is one unchanged deployment, never a policy callback. All observations
precede the decision and all feedback follows it. Costs are in request seconds.
"""

from pathlib import Path
import math

import numpy as np

from simulation.agentd175_env import AgentDEnv, build_engine


ROOT = Path(__file__).resolve().parents[1] / "runs" / "results" / "REBUILD177"


def build():
    return build_engine(output_dir=ROOT)


def _equal(actual, expected, field):
    if not np.array_equal(actual, expected):
        raise RuntimeError(f"inconsistent physical {field}")


def _near(actual, expected, tolerance, field):
    if not np.allclose(actual, expected, atol=tolerance, rtol=2e-8):
        raise RuntimeError(f"inconsistent physical integral for {field}")


def _assigned(state):
    # CPU assignments include committed work still crossing a link.
    return state["carry"][:, :32, 0] + state["carry"][:, :32, 2]


def _audit(result, layout, area):
    # A final action keeps executing under open arrivals until the last scored
    # request departs. The ordinary labels end at the nominal 7200 s boundary.
    cost, tail = result["cost"], result["tail"]
    eps = max(1e-5, 32 * math.ulp(area))
    if not 0 <= tail <= cost or (not result["done"] and tail):
        raise RuntimeError("invalid terminal cost")
    if result["arrived"] != result["completed"] + result["pending"]:
        raise RuntimeError("scored requests are not conserved")
    if result["done"] and (result["pending"] or result["age"]):
        raise RuntimeError("unsettled scored requests at terminal")
    _near(area, result["delay"] + result["age"], eps, "cumulative request seconds")
    _near(result["dwell"].sum(), cost, eps, "scored dwell")
    boundary = result["boundary_dwell"]
    _near(boundary.sum(), cost - tail, eps, "boundary dwell")
    cpu = boundary[:704].reshape(22, 32).sum(0)
    wire = boundary[704:2992].reshape(22, 104).sum(0)
    _near(result["bins"].sum(0), np.concatenate((cpu, wire)), eps, "resource bins")
    _near(result["served"].sum(0), result["feedback"][2992:3128], eps, "busy time")
    assigned = result["od"].sum(1)
    _equal(assigned, result["feedback"][:704].reshape(22, 32), "new assignments")
    if assigned[layout == 0].any():
        raise RuntimeError("new assignments outside executed placement")


class Stream:
    """Native stream. Save and restore only at live deployment boundaries.

    Save both the named file and its .demand companion. fingerprint() gives
    the input checksum followed by the engine's event, decision and completion
    counts. These include background traffic during final settlement.
    """

    def __init__(self, dll, seed, periods=168):
        self.env = AgentDEnv(dll, int(seed), int(periods))
        self._state = None

    def observe(self):
        if self._state is None:
            self._state = self.env.observe()
        # Keep the physical boundary separate from downstream array operations.
        return {k: v.copy() if isinstance(v, np.ndarray) else v
                for k, v in self._state.items()}

    def step(self, x):
        layout = np.asarray(x)
        if layout.shape != (22, 32) or not np.isin(layout, (0, 1)).all():
            raise ValueError("expected a binary 22 x 32 deployment")
        if self._state is None:
            self._state = self.env.observe()
        before = self._state
        need = layout.T @ before["stages"][:, 6:8]
        if not layout.any(axis=1).all() or (need > before["nodes"][:, 1:3]).any():
            raise ValueError("invalid physical coverage or capacity")
        # No projection, candidate replacement or resampling on any path.
        result = self.env.step(layout)
        self._state = None
        _audit(result, layout, self.env.area)
        if not result["done"]:
            self._state = self.env.observe()
            _equal(self._state["previous"], layout, "executed deployment")
            outstanding = _assigned(before) + result["od"].sum(1) - result["completed_stage"]
            _equal(_assigned(self._state), outstanding, "stage assignments across boundaries")
        return result

    def save(self, path):
        if self.env.t >= self.env.periods:
            raise RuntimeError("cannot checkpoint a settled physical stream")
        self.env.save(str(path))

    def restore(self, path):
        self._state = None
        self.env.restore(str(path))
        return self

    def fingerprint(self):
        return self.env.fingerprint()

    def fork(self):
        child = type(self).__new__(type(self))
        child.env = self.env.fork()
        child._state = None
        return child

    def close(self):
        self._state = None
        self.env.close()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()
