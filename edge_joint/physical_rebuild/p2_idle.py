"""Mathematically safe idle-boundary *state* certificate for bounded-TTL requests.

No queue/reward is invented. An idle boundary does not reveal the cumulative
Reward earned during the skipped interval. Background/migration work forbids it.
"""
from __future__ import annotations
from dataclasses import dataclass
import math


@dataclass(frozen=True)
class IdleBoundaryCertificate:
    boundary_seconds:float
    checked_from_seconds:float
    active_foreground_exactly_zero:bool
    exact_reward_available:bool=False
    rationale:str=''


def certify_idle_boundary(*,boundary_seconds,max_request_ttl,arrivals,
                           complete_recent_tape,active_background=False,
                           pending_migration=False):
    if not complete_recent_tape:raise RuntimeError('Cannot certify missing arrivals')
    t=float(boundary_seconds);ttl=float(max_request_ttl)
    if not math.isfinite(t) or not math.isfinite(ttl) or ttl<=0 or t<ttl:
        raise ValueError('Invalid idle-boundary times')
    if active_background or pending_migration:
        raise RuntimeError('Idle foreground alone does not identify long-lived resources')
    from_time=t-ttl
    for a in arrivals:
        x=float(a.time)
        if from_time-1e-8<=x<t:
            raise RuntimeError('An arrival inside the maximum TTL invalidates empty-boundary proof')
    return IdleBoundaryCertificate(t,from_time,True,False,
        'Bounded request lifetime and no arrivals during the last max TTL; score still unknown')
