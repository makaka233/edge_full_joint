"""Causal accounting between consecutive global scheduling decisions."""
from bisect import bisect_right
from dataclasses import dataclass
import math

import numpy as np


@dataclass
class Decision:
    time: float
    obs: np.ndarray
    mask: np.ndarray
    action: int
    request: int
    stage: int
    collection_step: int
    version: int
    dual_version: int


@dataclass
class GlobalTransition:
    first: Decision
    next_obs: np.ndarray
    next_mask: np.ndarray
    cost: float
    residual: float
    discount: float
    terminated: bool

    @property
    def collection_step(self):
        return self.first.collection_step


@dataclass(frozen=True)
class Charge:
    time: float
    origin: float
    cost: float
    residual: float
    key: tuple
    before_ties: bool


class GlobalCredit:
    """Put each origin-corrected physical charge on exactly one event interval."""

    def __init__(self,gamma,period_seconds):
        self.gamma,self.period_seconds=gamma,period_seconds
        self.pending=None
        self.carry=np.zeros(2)
        self.prefix=np.zeros(2)
        self.actual=np.zeros(2)
        self.expected=np.zeros(2)
        self.authorized=set()
        self.transitions=0

    def discount(self,elapsed):
        return self.gamma**(elapsed/self.period_seconds)

    def advance(self,decisions,charges,clock,terminal=False):
        timeline=([self.pending] if self.pending is not None else [])+list(decisions)
        times=[event.time for event in timeline]
        if any(a>b for a,b in zip(times,times[1:])) or (times and times[-1]>clock):
            raise ValueError("Noncausal scheduling observations")
        buckets=np.zeros((len(timeline),2))
        if self.pending is not None:
            buckets[0]=self.carry
        for item in charges:
            if item.key in self.authorized or not 0.<=item.origin<=item.time<=clock:
                raise ValueError("Duplicate or premature system charge")
            self.authorized.add(item.key)
            amount=np.array((item.cost,item.residual))
            self.expected+=self.discount(item.origin)*amount
            # Opening invoice follows the previous window and precedes this window's
            # first event, including when their physical timestamps coincide.
            place=((0 if self.pending is not None else -1) if item.before_ties
                   else bisect_right(times,item.time)-1)
            if place<0:
                if self.transitions:
                    raise ValueError("Charge arrived after the corresponding interval was closed")
                self.prefix+=self.discount(item.origin)*amount
            else:
                # gamma^(release-decision) * gamma^-(release-origin).
                buckets[place]+=self.discount(item.origin-times[place])*amount
        result=[]
        for i in range(max(0,len(timeline)-1)+int(terminal and bool(timeline))):
            a=timeline[i]
            last=i+1==len(timeline)
            b=None if last else timeline[i+1]
            x=np.zeros_like(a.obs) if last else b.obs
            mask=np.ones_like(a.mask) if last else b.mask
            amount=buckets[i]
            self.actual+=self.discount(a.time)*amount
            result.append(GlobalTransition(a,x,mask,float(amount[0]),float(amount[1]),
                                           0. if last else self.discount(b.time-a.time),last))
        self.transitions+=len(result)
        if timeline and not terminal:
            self.pending=timeline[-1]
            self.carry=buckets[-1]
        else:
            self.pending=None
            self.carry=np.zeros(2)
        return result

    def audit(self):
        waiting=self.discount(self.pending.time)*self.carry if self.pending is not None else self.carry
        actual=self.prefix+self.actual+waiting
        if not np.allclose(actual,self.expected,rtol=1e-11,atol=1e-10):
            raise ValueError("Global scheduling time-accounting mismatch")
        return dict(charges=len(self.authorized),transitions=self.transitions,
                    expected=self.expected.tolist(),actual=actual.tolist(),prefix=self.prefix.tolist(),
                    max_error=float(np.max(np.abs(actual-self.expected))))


def scoring_charge(row,scale,clock):
    if row["score_deadline"]>clock:
        raise ValueError("Request cohort scored before its original deadline")
    seconds,requests=scale.totals(row)
    residual=scale.residual(seconds,requests)
    if not math.isfinite(residual):
        raise ValueError("Nonfinite system delay residual")
    return Charge(row["score_deadline"],row["start"],0.,residual,("score",row["period"]),False)
