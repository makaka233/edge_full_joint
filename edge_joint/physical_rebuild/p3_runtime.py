"""P3 entry: optimized EXACT physical reference, not a 24s fast macro proxy."""
from __future__ import annotations
from .macro_reference import FullPhysicalMacroRunner
from .p3_exact_fast import FastExactPeriodSimulator


def make_exact_reference(env, deployment, frozen_scheduler, *,
                         request_timeout_seconds, scheduler_identity,
                         environment_identity, initial_period=0,
                         initial_install_cost=0.):
    """Factory for a full-truth 7200s macro runner with cached observation geometry.

    All 7200 physical seconds and ALL requests are executed in the original
    event loop. This entry never labels sampled statistics as true successor
    state. Caller must provide complete exogenous arrival tape for each period.
    """
    if not scheduler_identity or not environment_identity:
        raise ValueError('Explicit frozen scheduler and environment identities required')
    if getattr(env.w, 't', 0.) != initial_period*7200.:
        raise ValueError('Environment physical time must start on a macro boundary')
    sim=FastExactPeriodSimulator(env, deployment, frozen_scheduler,
                                 initial_period, 0, False,
                                 request_timeout_seconds=request_timeout_seconds)
    runner=FullPhysicalMacroRunner(sim,scheduler_identity=scheduler_identity,
                                    environment_identity=environment_identity,
                                    initial_period=initial_period,
                                    initial_install_cost=initial_install_cost)
    return runner


def deny_statistical_training():
    raise RuntimeError('P3 statistical sampling has no exact macro successor state; '
                       'it cannot emit formal D/S/T training rewards')
