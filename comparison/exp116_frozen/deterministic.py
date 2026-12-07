"""MECTF structure, NOT an exact reproduction of exclusive-container EAT.

The estimator receives immutable current-state numbers, never a simulator,
event queue, RNG, future request, or learned policy. Units: seconds, CPU work,
Mbit, CPU work/s and Mbit/s. See README.md for the physical approximation.
"""
from dataclasses import dataclass
import math


@dataclass(frozen=True)
class CurrentWork:
    cpu_capacity: tuple[float, ...]
    cpu_remaining: tuple[float, ...]
    cpu_committed_inflight: tuple[float, ...]
    link_capacity: tuple[float, ...]
    link_remaining: tuple[float, ...]
    routes: tuple[tuple[int, ...], ...]
    task_work: float
    input_mbit: float

    def validate(self):
        n = len(self.cpu_capacity)
        if not n or any(len(x) != n for x in
                        (self.cpu_remaining, self.cpu_committed_inflight, self.routes)):
            raise ValueError('Inconsistent node dimensions')
        if len(self.link_capacity) != len(self.link_remaining):
            raise ValueError('Inconsistent directed-link dimensions')
        positive = self.cpu_capacity + self.link_capacity
        nonnegative = (self.cpu_remaining + self.cpu_committed_inflight +
                       self.link_remaining + (self.task_work, self.input_mbit))
        if any(not math.isfinite(x) or x <= 0 for x in positive):
            raise ValueError('Capacity must be finite and positive')
        if any(not math.isfinite(x) or x < 0 for x in nonnegative):
            raise ValueError('Work must be finite and nonnegative')
        if any(not 0 <= k < len(self.link_capacity) for route in self.routes for k in route):
            raise ValueError('Invalid directed-link route')


def estimates(state: CurrentWork, mask):
    """Return legal (node, transfer, virtual availability, compute, score).

    Shared CPUs do not have exclusive-container availability. The present
    committed work / capacity is a virtual clearance estimate, not an actual
    queue admission time. Future arrivals and KKT rate changes are not predicted.
    """
    state.validate()
    if len(mask) != len(state.cpu_capacity) or not any(mask):
        raise ValueError('A nonempty matching legal deployment mask is required')
    result = []
    for node, legal in enumerate(mask):
        if not legal:
            continue
        transfer = sum((state.link_remaining[k] + state.input_mbit) /
                       state.link_capacity[k] for k in state.routes[node])
        available = (state.cpu_remaining[node] + state.cpu_committed_inflight[node]) / state.cpu_capacity[node]
        compute = state.task_work / state.cpu_capacity[node]
        score = max(transfer, available) + compute  # no final-return leg in this engine
        result.append((node, transfer, available, compute, score))
    return tuple(result)


def choose_node(state: CurrentWork, mask):
    return min(estimates(state, mask), key=lambda row: (row[-1], row[0]))[0]
