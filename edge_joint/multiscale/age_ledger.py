"""Bounded, conservative *diagnostic* age bands for operation-level fluid queues.

An age band stores a mass-weighted MODELED age, not exact request ages.
New requests arriving at any point in a coarse time step receive age zero;
old queued mass advances by the full step. This approximation must never be
used as an exact E2E/P99 or censoring/reward estimator. All routing is tied to the operation IDs in the
sparse native graph, and partially processed work is allocated proportionally
among age bands, an additional processor-sharing approximation.

The array shape is constant in request count and physical time: operations x
age bands. Exceeding the maximum tracked age uses a single unbounded final band.
"""
from dataclasses import dataclass
import math
import numpy as np

DEFAULT_AGE_FLOORS = (0., .05, .2, .4, 1., 2., 5., 10., 30., 120., 900., 7200.)


@dataclass(frozen=True)
class AgeSnapshot:
    age_floors_seconds: np.ndarray
    pending_by_age: np.ndarray
    pending_modeled_age_seconds: float
    overflow_pending: float
    tagged_completed: float
    pending_total: float
    approximation: str = 'modeled_age_band_fluid_diagnostic_not_e2e'


class AgeLedger:
    """Track age-band counts exactly relative to the *fluid* completion vector.

    This only certifies internal mass alignment with the surrogate. It does not
    certify that the fluid completion vector reproduces native event physics.
    """

    def __init__(self, operation_count: int, *, floors=DEFAULT_AGE_FLOORS,
                 max_bytes=64 * 1024 * 1024):
        floors = np.asarray(floors, dtype=np.float64)
        if (operation_count < 1 or floors.ndim != 1 or len(floors) < 2 or
                floors[0] != 0 or not np.isfinite(floors).all() or
                np.any(np.diff(floors) <= 0)):
            raise ValueError('Invalid bounded age-band configuration')
        cost = int(operation_count) * len(floors) * 8
        if cost > max_bytes:
            raise MemoryError(f'Age-band queue would allocate {cost} bytes, limit {max_bytes}')
        self.floors = floors.copy()
        self.mass = np.zeros((int(operation_count), len(floors)), dtype=np.float64)
        self.age_sum = np.zeros_like(self.mass)
        self.tagged_completed = 0.
        self.step_completed = 0.
        self.in_step = False
        self.steps = 0

    @property
    def nbytes(self) -> int:
        return self.mass.nbytes

    def _match(self, queue, *, atol=1e-7):
        observed = self.mass.sum(axis=1)
        queue = np.asarray(queue, dtype=float)
        if queue.shape != observed.shape or not np.all(np.isfinite(queue)):
            raise ArithmeticError('Age ledger has no matching operation queue')
        absolute = float(np.max(np.abs(observed - queue), initial=0.))
        reference = max(1., float(queue.sum()))
        if absolute > atol * reference:
            raise ArithmeticError(f'Age-band queue differs from fluid mass: {absolute}')
        return absolute

    def begin(self, dt, external, queue_before):
        if self.in_step or not math.isfinite(dt) or dt < 0:
            raise ValueError('Overlapping/invalid age ledger step')
        self._match(queue_before)
        external = np.asarray(external, dtype=float)
        if (external.shape != (len(self.mass),) or
                np.any(~np.isfinite(external)) or np.any(external < 0)):
            raise ValueError('Invalid external tagged flow')
        # Preserve the first age moment when discretizing to wider bins. Using
        # only each bin's lower edge would freeze ages inside wide bins forever.
        age_mean = np.divide(self.age_sum, self.mass,
                             out=np.zeros_like(self.age_sum),where=self.mass>0)
        mapped = np.searchsorted(self.floors, age_mean + dt,side='right') - 1
        moved = np.zeros_like(self.mass)
        aged = np.zeros_like(self.age_sum)
        op = np.arange(len(self.mass))
        for old in range(len(self.floors)):
            target = mapped[:,old]
            moved[op,target] += self.mass[:,old]
            aged[op,target] += self.age_sum[:,old] + dt*self.mass[:,old]
        moved[:,0] += external
        self.mass, self.age_sum = moved, aged
        self.step_completed = 0.
        self.in_step = True

    def transfer(self, operation_ids, finished, kernel):
        """Conserve all age-tagged request mass during a native-graph flow step."""
        if not self.in_step:
            raise RuntimeError('Age step must be opened before stage flow')
        ids = np.asarray(operation_ids, dtype=np.int64)
        finished = np.asarray(finished, dtype=float)
        if (ids.ndim != 1 or finished.shape != ids.shape or
                np.any(ids < 0) or np.any(ids >= len(self.mass)) or
                len(np.unique(ids)) != len(ids) or
                np.any(finished < -1e-9) or not np.all(np.isfinite(finished))):
            raise ValueError('Invalid finished operation mass')
        if not len(ids):
            return
        existing = self.mass[ids].sum(axis=1)
        if np.any(finished > existing + 1e-7 * np.maximum(existing, 1)):
            raise ArithmeticError('Age ledger attempted to serve nonexistent jobs')
        fractions = np.divide(finished, existing, out=np.zeros_like(finished), where=existing > 0)
        portions = self.mass[ids] * np.clip(fractions[:, None], 0., 1.)
        ages = self.age_sum[ids] * np.clip(fractions[:,None], 0., 1.)
        self.mass[ids] -= portions
        self.age_sum[ids] -= ages
        if np.any(self.mass[ids] < -1e-8):
            raise ArithmeticError('Age-band mass underflow')
        # Both count mass and its age moment follow exactly the same routing.
        outgoing = np.asarray(portions.T @ kernel[ids, :])  # bands x operations
        out_age = np.asarray(ages.T @ kernel[ids, :])
        if outgoing.shape != (len(self.floors), len(self.mass)):
            raise ArithmeticError('Bad sparse age-flow shape')
        self.mass += outgoing.T
        self.age_sum += out_age.T
        terminal = float(portions.sum() - outgoing.sum())
        if terminal < -1e-7 * max(1., float(portions.sum())):
            raise ArithmeticError('Age mass duplicated by the routing kernel')
        self.step_completed += max(0., terminal)

    def end(self, queue_after, completed_delta):
        if not self.in_step:
            raise RuntimeError('Age-band step was not opened')
        error = self._match(queue_after)
        if np.any(~np.isfinite(self.age_sum)) or np.min(self.age_sum) < -1e-6:
            raise ArithmeticError('Invalid modeled age moment')
        if abs(self.step_completed - completed_delta) > 1e-7 * max(1., abs(completed_delta)):
            raise ArithmeticError('Age-tagged completions do not match fluid completions')
        self.tagged_completed += self.step_completed
        self.in_step = False
        self.steps += 1
        return error

    def snapshot(self):
        if self.in_step:
            raise RuntimeError('Do not read an unfinished age ledger step')
        by_age = self.mass.sum(axis=0)
        return AgeSnapshot(self.floors.copy(), by_age.copy(),
                           float(self.age_sum.sum()),float(by_age[-1]),
                           float(self.tagged_completed),float(by_age.sum()))

    def pending_age_floor_at_least(self, cutoff_seconds):
        """Count in mean-age bins above threshold; NOT a true overdue bound."""
        if not math.isfinite(cutoff_seconds) or cutoff_seconds < 0:
            raise ValueError('Invalid age threshold')
        return float(self.mass[:, self.floors >= cutoff_seconds].sum())
