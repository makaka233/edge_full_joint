"""Finite REBUILD181B physics with observable per-stage, per-node execution work."""
import ctypes as ct
from pathlib import Path

import numpy as np

from simulation.agentd175_env import build_engine
from training.environment import DoublePtr, checked
from training.flow178 import PERIOD
from training.flow181 import ALL, CPU, DEMAND, NETWORK, World as BaseWorld, digest


ROOT = Path(__file__).resolve().parents[1] / "runs" / "results" / "REBUILD182"


def engine():
    return build_engine(output_dir=ROOT, study182=True)


class World(BaseWorld):
    """Mode zero reproduces 181B mode zero. Other modes enable hardware
    and storage heterogeneity alongside 181B demand, CPU and topology bits.
    Stage work is in nominal Gcycles. Actual work is work[i] * factor[i,j].
    """

    def _network(self):
        super()._network()
        native = self._sim.native
        api = native.dll.agentd182_factor
        api.argtypes = [ct.c_void_p, DoublePtr, ct.c_size_t]
        self.factor = np.empty((22, 32), dtype=np.float64)
        checked(api(native.handle, self.factor.ctypes.data_as(DoublePtr), self.factor.size))
        self.factor.flags.writeable = False
        self.factor_digest = digest(self.factor)

    def _state(self):
        state = super()._state()
        state["factor"] = self.factor
        return state

    @classmethod
    def load(cls, dll, path):
        with Path(str(path)+".demand").open("rb") as stream:
            tag, seed, horizon, end, mode = stream.readline(256).decode("ascii").split()
        if tag != "AGENTD182v1":
            raise ValueError("incompatible physical version")
        obj = cls(dll, int(seed), int(horizon), int(mode))
        try:
            obj._sim.restore(path)
            obj._network()
            if obj._sim.t*PERIOD != int(end):
                raise ValueError("restored time mismatch")
        except BaseException:
            obj.close()
            raise
        return obj
