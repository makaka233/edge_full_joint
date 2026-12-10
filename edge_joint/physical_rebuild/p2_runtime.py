"""P2 safe runtime interface; cannot silently mistake statistical samples for state.

Production path is opt-in and frozen. P1 FULL returns a trusted next state.
P2 EXACT_CACHE returns the exact same state for a previously visited identical
input. Unseen policies, missing traffic and approximate state providers do not.
"""
from __future__ import annotations
from .macro_reference import FullPhysicalMacroRunner
from .p2_exact_cache import ExactMacroCache


class P2MacroExecutor:
    def __init__(self,cache:ExactMacroCache|None=None):
        self.cache=cache

    def step(self,runner,arrivals,*,mode,external_fingerprint,
             tape_complete,action='KEEP',candidate=None,decision_identity='',
             advance_demand=False,training=False):
        if not isinstance(runner,FullPhysicalMacroRunner):
            raise TypeError('P2 requires full production macro reference runner')
        if training:
            raise RuntimeError('P2 training denied: D/S/T delayed loss is not yet migrated')
        if mode=='SAMPLE_FAST':
            raise RuntimeError('SAMPLE_FAST denied: trustworthy 7200s successor state not available')
        if mode=='FULL_REFERENCE':
            result=runner.step_macro(arrivals,action=action,candidate=candidate,
                           decision_identity=decision_identity,tape_complete=tape_complete,
                           advance_demand=advance_demand)
            return runner,result,dict(mode='FULL_REFERENCE',physical_truth=True)
        if mode=='EXACT_CACHE':
            if self.cache is None:raise RuntimeError('No configured exact cache')
            return self.cache.step(runner,arrivals,action=action,candidate=candidate,
                         decision_identity=decision_identity,tape_complete=tape_complete,
                         external_fingerprint=external_fingerprint,
                         advance_demand=advance_demand)
        raise ValueError('Mode must be FULL_REFERENCE, EXACT_CACHE or SAMPLE_FAST')
