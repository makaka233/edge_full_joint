"""Strict training-bridge contracts for the three native learning time scales.

This module deliberately DOES NOT synthesize an E2E reward from fluid backlog.
A native trainer must supply a certified system reward and S transitions.
The callback abstraction avoids silently changing historical D/S/T optimizer code.
"""
from dataclasses import dataclass
from typing import Callable, Any
import math
import numpy as np
from .fluid import FluidNetwork
from .protocol import ValidationError


@dataclass(frozen=True)
class CertifiedSystemReturn:
    """Exactly one GS of verifiable system-level costs and delays."""
    period: int
    reward: float
    e2e_seconds: float
    holding_cost: float
    switching_cost: float
    provenance: str  # e.g. independently checked 'exact_native_state_matched'
    validation_id: str

    def check(self, period, *, verifier=None):
        if (self.period != period or not self.validation_id or
                self.provenance not in ('exact_native_state_matched', 'calibrated_with_bound') or
                not all(math.isfinite(x) for x in (self.reward,self.e2e_seconds,
                    self.holding_cost,self.switching_cost)) or
                self.e2e_seconds < 0 or self.holding_cost < 0 or self.switching_cost < 0):
            raise ValidationError('Invalid macro reward identity or physical values')
        # A caller-supplied provenance label is NOT independent physical proof.
        # A trusted native evaluator must validate the actual matching receipt.
        if verifier is None or not callable(verifier) or verifier(self) is not True:
            raise ValidationError('Missing/rejected independent physical reward verifier')


@dataclass
class JointHooks:
    """Inject unmodified native D/S/T actor and optimizer implementations."""
    propose_d: Callable[[Any], Any]
    decide_t: Callable[[Any, Any], str]
    update_s: Callable[[int, Any], None]
    update_d: Callable[[list], None]
    update_t: Callable[[list], None]
    demand_and_graph: Callable[[int, Any, str, Any], tuple]
    probe: Callable[[int, Any], Any]
    system_return: Callable[[int, Any], CertifiedSystemReturn]
    verify_system_return: Callable[[CertifiedSystemReturn], bool] | None = None


class JointTrainingBridge:
    """Coarse timeline and update clock; not a complete native RL training entry."""
    def __init__(self, fluid: FluidNetwork, hooks: JointHooks, *, duration=7200.,
                 update_block=8, step_seconds=15.):
        if duration<=0 or update_block<=0 or step_seconds<=0:
            raise ValueError('Invalid bridge time scale')
        self.fluid=fluid
        self.hooks=hooks
        self.duration=duration
        self.update_block=update_block
        self.step_seconds=step_seconds
        self.rows=[]

    def run(self, count):
        if count <=0 or count%self.update_block:
            raise ValueError('Require a complete update block')
        for j in range(count):
            gs=len(self.rows)+1
            state_before=self.fluid.state.snapshot()
            original_graph=self.fluid.graph
            proposal=self.hooks.propose_d(state_before)
            action='BOOTSTRAP' if gs==1 else self.hooks.decide_t(state_before,proposal)
            if action not in ('KEEP','REDEPLOY','BOOTSTRAP'):
                raise ValueError('Invalid T action')
            rates, graph=self.hooks.demand_and_graph(gs,state_before,action,proposal)
            if graph is not None:
                # Operation identity/capacity/work must not change under a new layout.
                old=self.fluid.graph
                if (not np.array_equal(old.resource_of,graph.resource_of) or
                    not np.array_equal(old.work_per_job,graph.work_per_job) or
                    not np.array_equal(old.capacity,graph.capacity)):
                    raise ValidationError('Redeployment changed in-flight operation identity')
                self.fluid.replace_routing(graph.successor)
            probe=self.hooks.probe(gs,state_before)
            if probe is None:
                raise ValidationError('S needs a real matched micro sample')
            # The surrogate does not issue its own certified Reward. Rejecting
            # an unmatched exact-period receipt must leave the fluid clock and
            # routing graph at the original pre-decision state.
            try:
                surrogate=self.fluid.advance(self.duration,rates,step_seconds=self.step_seconds)
                physical=self.hooks.system_return(gs,self.fluid.state.snapshot())
                physical.check(gs,verifier=self.hooks.verify_system_return)
            except Exception:
                self.fluid.state=state_before.snapshot()
                self.fluid.graph=original_graph
                raise
            self.hooks.update_s(gs,probe)
            row=dict(gs=gs,action=action,proposal_executed=action!='KEEP',
                     system_reward=physical.reward,e2e_seconds=physical.e2e_seconds,
                     holding_cost=physical.holding_cost,switching_cost=physical.switching_cost,
                     credit_provenance=physical.provenance,
                     reward_validation_id=physical.validation_id,
                     surrogate_active=surrogate['active'],
                     macro_time=self.fluid.state.time)
            self.rows.append(row)
            if gs%self.update_block==0:
                batch=self.rows[-self.update_block:]
                # D must not learn as if its proposal ran on KEEP periods.
                self.hooks.update_d([x for x in batch if x['proposal_executed']])
                self.hooks.update_t(batch)
        return list(self.rows)
