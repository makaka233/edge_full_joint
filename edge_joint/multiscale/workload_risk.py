"""Bounded cross-GS workload-risk *proxy* from measured native resource work.

NOT an exact cross-window queue. It is deliberately conservative: the largest
sampled offered load in an epoch is projected across its macro duration.
Excess over physical resource capacity accumulates and is not zeroed at GS
boundaries. An uncertain or overload indication vetoes the sampled D/T label.
This does NOT prove safety when observed loads are low: skipped intervals have
unknown resource work. Independent true-long-time validation remains required.
"""
from __future__ import annotations
from dataclasses import dataclass
import math
import numpy as np


@dataclass(frozen=True)
class RiskSnapshot:
    gs: int
    time_seconds: float
    max_predicted_outstanding_seconds: float
    max_offered_ratio: float
    flagged: bool
    method: str = 'sample_peak_workload_projection_uncertified'


class ResourceRiskLedger:
    def __init__(self,capacities,*,horizon=7200.,threshold_seconds=0.1):
        c=np.asarray(capacities,dtype=float)
        if c.ndim!=1 or not len(c) or not np.isfinite(c).all() or np.any(c<=0):
            raise ValueError('Physical CPU/wired/wireless capacities required')
        if not math.isfinite(horizon) or horizon<=0 or threshold_seconds<0:
            raise ValueError('Bad physical horizon/risk threshold')
        self.capacities=c
        self.horizon=float(horizon)
        self.threshold=float(threshold_seconds)
        self.proxy_pending=np.zeros_like(c)
        self.time=0.
        self.step=0
        self.history=[]

    def advance(self,offered_work_per_second):
        rates=np.asarray(offered_work_per_second,dtype=float)
        if rates.ndim!=2 or rates.shape[1]!=len(self.capacities) or not len(rates):
            raise ValueError('Each native probe must submit a full physical resource vector')
        if np.any(~np.isfinite(rates)) or np.any(rates<0):
            raise ValueError('Impossible exogenous resource workload sample')
        # Max over stratified independent exact windows, not an invented
        # favorable average that could conceal local hotspots.
        peak=np.max(rates,axis=0)
        self.proxy_pending=np.maximum(0.,self.proxy_pending+(peak-self.capacities)*self.horizon)
        self.time+=self.horizon
        r=float(np.max(self.proxy_pending/self.capacities))
        load=float(np.max(peak/self.capacities))
        flagged=r>self.threshold or load>=1.
        snap=RiskSnapshot(self.step,self.time,r,load,flagged)
        self.step+=1
        self.history.append(snap)
        return snap
