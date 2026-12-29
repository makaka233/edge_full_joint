"""Observation/action boundary for one procedurally sampled open physical stream.

The public input has no scene id, RNG key, future frames or arrival tape.
No reward mapping, optimizer, policy or deployment heuristic lives in the simulator.
"""
from functools import lru_cache
from hashlib import blake2b
import operator
from threading import Lock

import numpy as np

from agents.reach178 import Reach
from simulation.build187 import engine
from training.flow187 import World

_build=Lock()


def stream_key(split, stream, domain):
    """Separate random streams. No sample selection, recycling or fallback."""
    if split not in ('train','validation','test','physics'):
        raise ValueError('unknown stream split')
    i=operator.index(stream)
    if i<0 or domain not in ('environment','action','intervention'):
        raise ValueError('invalid stream key')
    tag=f'REBUILD190/{split}/{i}/{domain}'.encode('ascii')
    return int.from_bytes(blake2b(tag,digest_size=8).digest(),'little')


@lru_cache(maxsize=1)
def _library():
    return engine(dynamic=True)


def physical_library():
    with _build:
        return _library()


class InfeasibleInventory(ValueError):
    """An exogenous inventory cannot cover every stage. Never replace this draw."""


class Trajectory:
    """One fixed-length stream. Step returns the physical ledger after execution.

    A caller supplies a fresh instance per reset. Natural final settlement is
    part of the final step. There is no overload cutoff or synthetic terminal.
    """
    def __init__(self, split, stream, periods):
        self._env=World(physical_library(),stream_key(split,stream,'environment'),
                        operator.index(periods),mode=20)
        try:
            s=self._env.observe()
            self.action_shape=s['previous'].shape
            feasible=Reach(s['stages'],s['nodes']).allowed(s['previous'])
            if not feasible.any():
                raise InfeasibleInventory(f'no complete placement for {self.action_shape}')
        except BaseException:
            self.close()
            raise

    def __enter__(self):
        return self

    def __exit__(self,*exc):
        self.close()

    def close(self):
        self._env.close()

    def observe(self):
        return self._env.observe()

    def step(self,x):
        if not self._env.handle or self._env.m['done']:
            raise ValueError('no live episode')
        y=self._env.step(x)
        if not np.array_equal(x,self._env.previous):
            raise ArithmeticError('action was modified')
        # Do not expose any internal storage for mutation.
        return y

    def arrived_digest(self):
        """Audit only. Cumulative hash of elapsed arrival times, APs, users and services."""
        return int(self._env.fingerprint()[0])

    def census(self):
        if not self._env.m['done'] or not self._env.handle:
            raise ValueError('settlement required')
        return self._env.metrics(),self._env.latencies()
