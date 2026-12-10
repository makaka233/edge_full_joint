"""Low-cost age-moment sidecar for sparse-fluid long-horizon progression.

Tracks only a mass-weighted first and second moment of MODELED request age
per operation, with O(number_of_operations) state. A macro segment treats
new arrivals as if they occurred at its END, so inferred ages and residence
are not exact. It cannot recover percentile, deadline or per-request E2E.
This is a speed-oriented diagnostic alternative to full age-band tracking.
"""
from dataclasses import dataclass
import math
import numpy as np


@dataclass(frozen=True)
class MomentSnapshot:
    pending: float
    mean_modeled_age_seconds: float
    std_modeled_age_seconds: float
    modeled_age_seconds_sum: float
    tagged_completed: float
    approximation: str = 'fluid_age_moments_not_e2e_or_tail'


class AgeMomentLedger:
    def __init__(self, operation_count, *, max_bytes=16*1024*1024):
        if operation_count<1 or operation_count*3*8 > max_bytes:
            raise MemoryError('Invalid/oversized age moment state')
        self.live=np.zeros(operation_count,dtype=np.float64)
        self.first=np.zeros_like(self.live)
        self.second=np.zeros_like(self.live)
        self.tagged_completed=0.
        self._step_completed=0.
        self._in_step=False
        self.steps=0

    @property
    def nbytes(self):
        return self.live.nbytes+self.first.nbytes+self.second.nbytes

    def _check(self,expected):
        exp=np.asarray(expected,dtype=float)
        if (exp.shape!=self.live.shape or not np.isfinite(exp).all() or
                np.max(np.abs(self.live-exp),initial=0.)>1e-7*max(1.,float(exp.sum())) or
                np.any(self.first < -1e-7) or np.any(self.second < -1e-6)):
            raise ArithmeticError('Age moment state diverges from fluid queue')

    def begin(self,dt,external,queue_before):
        if self._in_step or not math.isfinite(dt) or dt<0:
            raise ValueError('Invalid/overlapping moment step')
        self._check(queue_before)
        incoming=np.asarray(external,dtype=float)
        if (incoming.shape!=self.live.shape or not np.isfinite(incoming).all() or
                np.any(incoming<0)):
            raise ValueError('Invalid external age-tagged demand')
        previous_first=self.first.copy()
        self.second += 2*dt*previous_first + dt*dt*self.live
        self.first += dt*self.live
        self.live += incoming  # new arrivals assigned age zero at coarse-step end
        self._step_completed=0.
        self._in_step=True

    def transfer(self,ids,finished,kernel):
        if not self._in_step:
            raise RuntimeError('Moment ledger step not opened')
        ids=np.asarray(ids,dtype=np.int64)
        finished=np.asarray(finished,dtype=float)
        if (ids.ndim!=1 or finished.shape!=ids.shape or
                np.any(ids<0) or np.any(ids>=len(self.live)) or
                len(np.unique(ids))!=len(ids) or
                not np.isfinite(finished).all() or np.any(finished<-1e-9)):
            raise ValueError('Invalid transferred ages')
        if not len(ids):return
        amount=self.live[ids]
        if np.any(finished>amount+1e-7*np.maximum(1.,amount)):
            raise ArithmeticError('Moment ledger over-served')
        ratio=np.divide(finished,amount,out=np.zeros_like(finished),where=amount>0)
        departure_first=self.first[ids]*ratio
        departure_second=self.second[ids]*ratio
        self.live[ids]-=finished
        self.first[ids]-=departure_first
        self.second[ids]-=departure_second
        routed=np.asarray(finished @ kernel[ids,:]).ravel()
        self.live+=routed
        self.first+=np.asarray(departure_first @ kernel[ids,:]).ravel()
        self.second+=np.asarray(departure_second @ kernel[ids,:]).ravel()
        self._step_completed+=max(0.,float(finished.sum()-routed.sum()))

    def end(self,queue_after,completed_delta):
        if not self._in_step:raise RuntimeError('Moment step not opened')
        self._check(queue_after)
        if abs(self._step_completed-completed_delta)>1e-7*max(1.,abs(completed_delta)):
            raise ArithmeticError('Moment terminal mass differs from fluid')
        self.tagged_completed+=self._step_completed
        self._in_step=False
        self.steps+=1

    def snapshot(self):
        if self._in_step:raise RuntimeError('Unfinished modeled age step')
        total=float(self.live.sum())
        mean=float(self.first.sum()/total) if total>0 else 0.
        variance=max(0.,float(self.second.sum()/total)-mean*mean) if total>0 else 0.
        return MomentSnapshot(total,mean,math.sqrt(variance),float(self.first.sum()),
                              float(self.tagged_completed))
