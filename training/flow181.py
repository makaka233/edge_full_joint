"""Optional physical modes of the edge simulation, with no change to P3 or rewards."""
import ctypes as ct
import hashlib
from pathlib import Path

import numpy as np

from simulation.agentd175_env import build_engine
from training.environment import checked, DoublePtr
from training.flow178 import PERIOD
from training.flow179 import World as BaseWorld


ROOT = Path(__file__).resolve().parents[1] / 'runs' / 'results' / 'REBUILD181B'
DEMAND = 1
CPU = 2
NETWORK = 4
ALL = DEMAND | CPU | NETWORK


def engine():
    return build_engine(output_dir=ROOT, study181=True, finite181=True)


def digest(*values):
    h = hashlib.sha256()
    for item in values:
        h.update(np.ascontiguousarray(item).tobytes())
    return h.hexdigest()


class World(BaseWorld):
    def __init__(self, dll, seed, periods, mode=ALL):
        if type(mode) is not int or not 0 <= mode <= ALL:
            raise ValueError('invalid physical scenario')
        super().__init__(dll, seed, periods)
        try:
            self.scenario = mode
            native = self._sim.native
            checked(native.dll.agentd179_configure(native.handle, mode))
            self._network()
        except BaseException:
            self.close()
            raise

    def _network(self):
        native = self._sim.native
        api = native.dll.agentd181_network
        api.argtypes = [ct.c_void_p, DoublePtr, ct.c_size_t, DoublePtr, ct.c_size_t]
        self.links = np.empty((104, 3), dtype=np.float64)
        self.routes = np.empty((32, 32, 104), dtype=np.float64)
        checked(api(native.handle, self.links.ctypes.data_as(DoublePtr), self.links.size,
                    self.routes.ctypes.data_as(DoublePtr), self.routes.size))
        self.links.flags.writeable = self.routes.flags.writeable = False
        self.network_digest = digest(self.links, self.routes)

    def _state(self):
        s = super()._state()
        s.update(links=self.links, routes=self.routes)
        return s

    def fork(self, periods=None):
        endpoint = self._sim.periods if periods is None else int(periods)
        if not self._sim.t < endpoint <= self._sim.periods:
            raise ValueError('endpoint must be a live future boundary')
        child = object.__new__(type(self))
        child.scenario, child._boundary = self.scenario, None
        child._sim = self._sim.fork()
        child._bind()
        try:
            if endpoint != self._sim.periods:
                native = child._sim.native
                checked(native.dll.agentd179_shorten(native.handle, endpoint))
                child._sim.periods = endpoint
            child._network()
            if self.network_digest != child.network_digest:
                raise RuntimeError('physical fork changed topology')
        except BaseException:
            child.close()
            raise
        return child

    @classmethod
    def load(cls, dll, path):
        with Path(str(path)+'.demand').open('rb') as stream:
            tag, seed, horizon, end, mode = stream.readline(256).decode('ascii').split()
        if tag != 'AGENTD181Bv1':
            raise ValueError('incompatible physical version')
        obj = cls(dll, int(seed), int(horizon), int(mode))
        try:
            obj._sim.restore(path)
            obj._network()
            if obj._sim.t*PERIOD != int(end):
                raise ValueError('restored time mismatch')
        except BaseException:
            obj.close()
            raise
        return obj
