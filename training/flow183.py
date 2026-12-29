"""Synthetic low-rate inference with opaque hardware and kernel categories.

The default scheduler samples eligible replicas uniformly. The optional P3
comparison is a distinct native binary and has an incompatible snapshot tag.
factor is a physical audit field and must not be passed into the learned policy.
"""
import ctypes as ct
from pathlib import Path

import numpy as np

from simulation.agentd175_env import build_engine
from training.environment import checked
from training.flow182 import ALL, CPU, DEMAND, NETWORK, PERIOD, World as BaseWorld, digest


ROOT = Path(__file__).resolve().parents[1] / "runs" / "results" / "REBUILD183"


def engine(*, p3=False):
    return build_engine(output_dir=ROOT, study183=True, p3_183=p3)


class World(BaseWorld):
    def _network(self):
        super()._network()
        native = self._sim.native
        api = native.dll.agentd183_ids
        ptr = ct.POINTER(ct.c_int32)
        api.argtypes = [ct.c_void_p, ptr, ct.c_size_t]
        ids = np.empty(54, np.int32)
        checked(api(native.handle, ids.ctypes.data_as(ptr), ids.size))
        self.kernel, self.hardware = np.split(ids.astype(np.int64), [22])
        self.kernel.flags.writeable = self.hardware.flags.writeable = False
        self.ids_digest = digest(self.kernel, self.hardware)

    def _state(self):
        state = super()._state()
        state.update(kernel=self.kernel, hardware=self.hardware)
        return state

    @classmethod
    def load(cls, dll, path):
        with Path(str(path)+".demand").open("rb") as stream:
            tag, seed, horizon, end, mode = stream.readline(256).decode("ascii").split()
        if tag not in ("AGENTD183Bv1", "AGENTD183BP3v1"):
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
