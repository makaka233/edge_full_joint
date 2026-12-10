"""P1 macro reference path on the ORIGINAL 28-stage cancellable event engine.

Physical time advances by exactly 7200 s per macro period; the implementation
DOES NOT pretend that 24 seconds equals two hours. No skipped demand is
fabricated: a full external arrival tape is mandatory at every step.

P1 intentionally exposes a delayed reward ledger instead of changing legacy
adaptive_training.episode's 24s+8s scoring. Full reference is correct but slow
at 20 requests/s and cannot yet serve as a 5040GS training runner.
"""
from __future__ import annotations
from hashlib import sha256
import json
import math
import numpy as np

from .checkpoint import snapshot as physical_snapshot, restore as physical_restore
from .macro_accounting import MACRO_SECONDS, TOL, MacroCostLedger, MacroRewardAccountant

BUNDLE_VERSION='macro-reference-P1-v1'


def canonical(value):
    return json.dumps(value,sort_keys=True,separators=(',',':'),ensure_ascii=False,allow_nan=False)


def digest(value):
    return sha256(canonical(value).encode('utf-8')).hexdigest()


def demand_state_contract(world):
    """Fingerprint the scheduler-visible demand AND its future stochastic state.

    This is a consistency guard, not a generic serialized demand-process
    restore. The caller must provide an environment with matching user plan,
    stochastic evolution and RNG states before restoring the P1 macro bundle.
    """
    def norm(v):
        if isinstance(v,np.ndarray):return v.tolist()
        if isinstance(v,np.generic):return v.item()
        if isinstance(v,dict):return {str(k):norm(val) for k,val in sorted(v.items())}
        if isinstance(v,(tuple,list)):return [norm(x) for x in v]
        if isinstance(v,(str,int,float,bool,type(None))):return v
        raise TypeError(f'Unknown demand state type: {type(v).__name__}')
    names=('t','macro_time','macro_index','plan_period','remaining',
           'regime_id','hot_region','hot_service','residuals','log_global',
           'log_region','log_service','scale','region_scale','mark',
           'group_mark','user_counts','user_access','user_group','base_pref',
           'daily_factor','daily_amplitude','amplitude','shift','phase_shift',
           'amplitude_latent','events','prehistory_slots')
    state={k:norm(getattr(world,k)) for k in names if hasattr(world,k)}
    for key in ('rng','center_rng','noise_rng'):
        rng=getattr(world,key,None)
        if rng is not None:state[key]=norm(rng.bit_generator.state)
    plan=getattr(world,'user_plan',None)
    if plan is not None:
        state['user_plan_identity']=str(plan.identity)
    reference=getattr(world,'comparison_rate_reference',None)
    if reference is not None:
        if reference is world:
            raise ValueError('Cyclic comparison demand reference')
        state['comparison_reference_sha256']=demand_state_contract(reference)
    return digest(state)


def arrival_tape_digest(arrivals):
    """The complete declared arrival list, not a proof that a caller supplied all arrivals."""
    rows=[[float(a.time),int(a.user),int(a.access),int(a.service)] for a in arrivals]
    return digest(rows)


class FullPhysicalMacroRunner:
    """Physical-truth macro runner with arrival-owned, delayed Reward.

    The supplied simulator MUST be opt-in CancellablePeriodSimulator and
    MUST NOT be using legacy batch replay termination. D/T can submit one
    valid candidate at each 7200-second decision boundary. S is a callable
    frozen policy; no optimizer steps are performed here.

    A full supplied arrival tape is a declared external input. `tape_complete`
    is an assertion by the source of that tape, not an algorithmic way to
    discover arrivals that have never been provided. This class never invokes
    a fast queue approximation or fills unobserved time with zero traffic.
    """
    def __init__(self, sim, *, scheduler_identity: str, environment_identity: str,
                 initial_period: int | None = None, macro_seconds: float = MACRO_SECONDS,
                 initial_install_cost: float = 0.):
        from .cancellable import CancellablePeriodSimulator
        if not isinstance(sim,CancellablePeriodSimulator):
            raise TypeError('Use the P0 cancellable production simulator')
        if sim.collect:
            raise RuntimeError('P1 full physical reference is frozen evaluation, not old S replay training')
        if sim.system_credit:
            raise RuntimeError('Cancelled system cohort credit is not yet integrated')
        if not scheduler_identity or not environment_identity:
            raise ValueError('Explicit frozen policy and environment identities are required')
        if not math.isfinite(macro_seconds) or macro_seconds <= 0:
            raise ValueError('Invalid macro seconds')
        if abs(float(sim.env.w.c.period_seconds)-macro_seconds)>TOL:
            raise ValueError('Macro decision clock differs from the physical configuration')
        if initial_period is None:
            initial_period=round(sim.now / macro_seconds)
        if initial_period < 0 or abs(sim.now - initial_period*macro_seconds)>TOL:
            raise ValueError('Runner must start at a real macro boundary')
        if max(sim.timeouts) >= macro_seconds:
            raise ValueError('P1 real-time request deadline must be shorter than one macro period')
        if not math.isfinite(initial_install_cost) or initial_install_cost < 0:
            raise ValueError('Invalid initial installation tariff')
        self.sim=sim
        self.macro_seconds=float(macro_seconds)
        self.period=int(initial_period)
        self.scheduler_identity=str(scheduler_identity)
        self.environment_identity=str(environment_identity)
        self.costs=MacroCostLedger(start_time=sim.now,macro_seconds=macro_seconds)
        self.scores=MacroRewardAccountant(
            delay_weight=float(sim.env.cost['delay_weight']),
            failure_penalty_seconds=float(sim.env.failure_penalty),
            macro_seconds=macro_seconds)
        self.tapes=[]
        self.last_step=None
        self.failed=False  # a failed partial physical step cannot be resumed in-place
        if initial_install_cost:
            self.costs.record_switch(sim.now,initial_install_cost)

    @property
    def current_time(self):
        return self.period*self.macro_seconds

    def step_macro(self, arrivals, *, action: str='KEEP', candidate=None,
                   decision_identity: str='', tape_complete: bool=False,
                   expected_tape_sha256: str | None=None,
                   advance_demand: bool=False):
        """Run one REAL two-hour event interval, then release settled rewards.

        `advance_demand=True` calls the existing demand model's `.advance()`
        at the boundary, AFTER all physical events are processed. The caller
        owns generation of exogenous arrivals for the NEXT step using that
        updated demand state. This call does NOT create arrivals itself.
        """
        if self.failed:
            raise RuntimeError('P1 runner failed mid-period; restore the last committed macro checkpoint')
        if not tape_complete:
            raise RuntimeError('FULL reference requires an explicitly complete 7200s arrival tape')
        if abs(self.sim.now-self.current_time)>TOL:
            raise RuntimeError('Physical clock and macro boundary diverged')
        arrivals=list(arrivals)
        start=self.current_time
        end=start+self.macro_seconds
        if action not in ('KEEP','REDEPLOY','BOOTSTRAP'):
            raise ValueError('Expected KEEP, REDEPLOY or BOOTSTRAP')
        if action=='REDEPLOY' and candidate is None:
            raise ValueError('REDEPLOY must supply a full legal matrix')
        if action!='REDEPLOY' and candidate is not None:
            raise ValueError('Only an executed REDEPLOY may carry a replacement matrix')
        for a in arrivals:
            if not math.isfinite(float(a.time)) or not (start<=a.time<end):
                raise ValueError('Each input arrival must be inside this exact macro period')
            if not (0<=a.access<self.sim.c.n and 0<=a.service<len(self.sim.c.services)):
                raise ValueError('Input arrival is outside the physical network/service catalog')
        arrivals.sort(key=lambda a:(a.time,a.user,a.access,a.service))
        tape_sha=arrival_tape_digest(arrivals)
        if expected_tape_sha256 is not None and expected_tape_sha256!=tape_sha:
            raise ValueError('Complete arrival tape SHA256 mismatch')
        # Do not run two independent arrival generation paths over one interval.
        for _,_,_,kind,payload in self.sim.heap:
            if kind=='arrival' and start <= payload.time < end:
                raise RuntimeError('Unregistered prescheduled arrivals in this macro interval')
        if self.period in self.scores.periods:
            raise RuntimeError('Physical macro period already opened')
        # Validate the requested matrix BEFORE registering any period state.
        if action=='REDEPLOY':
            from .cancellable import CancellablePeriodSimulator
            from edge_joint.adaptive_physics import capacity_ok
            a=np.asarray(candidate)
            if (a.shape!=self.sim.deployment.shape or not np.isin(a,(0,1)).all()
                    or not a.any(axis=1).all() or not capacity_ok(a,self.sim.env.spec,self.sim.env.capacity)):
                raise ValueError('D proposed an illegal deployment matrix')
        try:
            self.scores.register_decision(self.period,action,decision_identity)
            change=dict(status='unchanged',switch_cost=0.0,activated_at=None)
            if action=='REDEPLOY':
                change=self.sim.redeploy(candidate)
                self.costs.record_switch(self.sim.now,change['switch_cost'])
            holding_per_macro=float(self.sim.holding_cost())
            self.sim.add_arrivals(arrivals)
            self.sim.run_until(end)
            # For this P1 reference, the layout remains unchanged within the macro
            # window; when P2 introduces activation events, these must segment fees.
            self.costs.accrue_until(end,holding_per_macro)
            self.scores.sync_physical(self.sim)
            self.scores.seal_period(self.period,physical_time=self.sim.now,costs=self.costs)
            released=self.scores.release_ready(self.sim.now)
            physical_error,capacity_error=self.sim.verify()
            meta=dict(period=self.period,start=start,end=end,arrivals_declared=len(arrivals),
                      complete_tape_asserted=True,tape_sha256=tape_sha,
                      action=action,decision_identity=decision_identity,
                      switch=change,holding_for_this_period=self.costs.holding[self.period],
                      score_released_for_periods=[x['period'] for x in released],
                      still_pending_periods=self.scores.open_periods(),
                      active_foreground=self.sim.active_requests,
                      active_background=sum(q['status']=='ACTIVE' for q in self.sim.background.values()),
                      physical_conservation_error=physical_error,capacity_error=capacity_error)
            self.tapes.append(dict(period=self.period,sha256=tape_sha,count=len(arrivals)))
            self.last_step=meta
            self.period+=1
            if advance_demand:
                # State evolution is a separate, explicit choice. No future traffic
                # realization is peeked or used by the old-period score.
                self.sim.env.w.advance()
                if abs(self.sim.env.w.t-self.sim.now)>TOL:
                    raise AssertionError('Demand and physical clocks did not advance together')
            else:
                # The exogenous demand state is intentionally held fixed, but the
                # physical clock still advances by a REAL two hours. This also
                # aligns snapshots with a restored environment's clock.
                self.sim.env.w.t=self.sim.now
            return dict(meta=meta,released_rewards=released,
                        reward_pending_periods=self.scores.open_periods())
        except BaseException:
            self.failed=True
            raise

    def checkpoint(self, *, external_fingerprint: str):
        """Durable P1 checkpoint. Physical + fees + delayed scoring are one unit."""
        if self.failed:
            raise RuntimeError('Cannot checkpoint a failed partial P1 physical period')
        if abs(self.sim.now-self.current_time)>TOL or abs(self.costs.cursor-self.sim.now)>TOL:
            raise RuntimeError('Macro checkpoint only at a completed physical boundary')
        content=dict(version=BUNDLE_VERSION,period=self.period,
                     macro_seconds=self.macro_seconds,
                     scheduler_identity=self.scheduler_identity,
                     environment_identity=self.environment_identity,
                     external_fingerprint=external_fingerprint,
                     demand_state_sha256=demand_state_contract(self.sim.env.w),
                     physical=physical_snapshot(self.sim,external_fingerprint=external_fingerprint),
                     accounting=self.scores.as_state(),costs=self.costs.as_state(),
                     tapes=list(self.tapes))
        return dict(payload=content,sha256=digest(content))

    @classmethod
    def from_checkpoint(cls,bundle,env,scheduler,*,external_fingerprint,
                        scheduler_identity,environment_identity):
        if bundle.get('sha256')!=digest(bundle.get('payload')):
            raise ValueError('P1 macro checkpoint checksum mismatch')
        state=bundle['payload']
        if state.get('version')!=BUNDLE_VERSION:
            raise ValueError('Unsupported P1 macro schema')
        if (state['external_fingerprint']!=external_fingerprint or
                state['scheduler_identity']!=scheduler_identity or
                state['environment_identity']!=environment_identity):
            raise ValueError('Checkpoint exogenous / policy / environment identity differs')
        sim=physical_restore(state['physical'],env,scheduler,
                             external_fingerprint=external_fingerprint)
        if demand_state_contract(sim.env.w)!=state['demand_state_sha256']:
            raise ValueError('Macro demand lifecycle/RNG state differs from checkpoint')
        obj=cls(sim,scheduler_identity=scheduler_identity,
                environment_identity=environment_identity,
                initial_period=state['period'],macro_seconds=state['macro_seconds'])
        obj.scores=MacroRewardAccountant.from_state(state['accounting'])
        obj.costs=MacroCostLedger.from_state(state['costs'])
        obj.tapes=list(state['tapes'])
        if obj.scores.request_cursor!=len(sim.requests):
            raise ValueError('Restored request count differs from physical snapshot')
        if set(obj.scores.pending)!={r.id for r in sim.requests if r.lifecycle_status=='ACTIVE'}:
            raise ValueError('Restored pending scores contradict physical state')
        if abs(obj.costs.cursor-sim.now)>TOL:
            raise ValueError('Restored cost clock differs from physical time')
        return obj


class FastMacroGate:
    """Safety contract: unvalidated 24s windows cannot emit training reward."""
    def __init__(self,calibration_certificate=None):
        self.certificate=calibration_certificate

    def require_approval(self, *, environment_identity, scheduler_identity,
                         macro_period, full_reference_identity):
        c=self.certificate
        if (not c or c.get('environment_identity')!=environment_identity or
                c.get('scheduler_identity')!=scheduler_identity or
                c.get('full_reference_identity')!=full_reference_identity or
                not c.get('calibration_validated',False) or
                macro_period not in c.get('validated_macro_periods',())):
            raise RuntimeError('FAST denied: a physically verified queue and sampling certificate is required')
        return True
