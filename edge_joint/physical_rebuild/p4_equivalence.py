"""P4 exact counterfactual reuse when a NEW D/S policy executes identical actions.

A counterfactual deployment may add/remove replicas and a new frozen S may
have different parameters.  If ALL physical scheduling choices remain equal
at every dispatch of a trusted baseline trajectory, the physical jobs and
E2E are the same by induction (original P1 instantaneous-deploy physics).
The new layout can still have different holding/switch costs.

No lookahead: alternative dispatches are evaluated on baseline's CURRENT
physical resource state, before the real action is submitted.  A single
mismatched choice fails the certificate. This is a paired policy-evaluation
shortcut, NOT generic fast simulation of an arbitrary new strategy.
"""
from __future__ import annotations
from dataclasses import dataclass
import numpy as np
from edge_joint.adaptive_physics import capacity_ok
from .p4_streaming import StreamingFastPeriodSimulator


class ShadowFastSimulator(StreamingFastPeriodSimulator):
    def ready(self, request, previous=None):
        previous_request=getattr(self,'_shadow_request',None)
        self._shadow_request=request
        try:
            return super().ready(request,previous)
        finally:
            self._shadow_request=previous_request


@dataclass
class AgreementCertificate:
    decisions_checked: int
    divergent_decisions: int
    first_divergent_request_id: int|None
    same_physical_jobs: bool
    full_baseline_executed: bool
    supports_alternative_reward: bool
    assumption: str='Deterministic stateless new S, instantaneous P1 deployment, same arrivals and physical initial queue'


class ShadowActionAgreement:
    """Wrap a REAL scheduler, check one alternate full deployment and new S.

    The caller must install AFTER the original layout has been activated at the
    macro boundary.  Reject adaptive/stateful S, migration/background model
    changes and unseen request streams as unverifiable.
    """
    def __init__(self,sim,baseline_scheduler,alternate_layout,alternate_scheduler,*,
                 baseline_scheduler_stateless=False,alternate_scheduler_stateless=False,
                 no_new_migration_physics=False):
        if not isinstance(sim,ShadowFastSimulator) or sim.collect:
            raise TypeError('Requires frozen ShadowFastSimulator')
        if not (baseline_scheduler_stateless and alternate_scheduler_stateless and no_new_migration_physics):
            raise ValueError('Uncertified policy state/migration change')
        matrix=np.asarray(alternate_layout)
        if (matrix.shape!=sim.deployment.shape or not np.isin(matrix,(0,1)).all()
                or not matrix.any(axis=1).all() or not capacity_ok(matrix,sim.env.spec,sim.env.capacity)):
            raise ValueError('Illegal alternative deployment')
        self.sim=sim
        self.baseline=baseline_scheduler
        self.alternative=alternate_scheduler
        self.alternate_layout=matrix.astype(bool)
        self.reference_layout=sim.deployment.copy()
        self.checked=0
        self.differed=0
        self.first_request=None
        self._nonmatching=False

    def __call__(self,orig_obs,orig_mask):
        sim=self.sim
        old_action=int(self.baseline(orig_obs,orig_mask))
        if not 0 <= old_action<len(orig_mask) or not orig_mask[old_action]:
            raise ValueError('Baseline illegal S dispatch')
        self.checked += 1
        if self._nonmatching:
            return old_action
        request=getattr(sim,'_shadow_request',None)
        if request is None:
            raise RuntimeError('Shadow evaluator called outside physical stage-ready event')
        if not np.array_equal(sim.deployment,self.reference_layout):
            raise RuntimeError('Unexpected mid-period baseline deployment change')
        try:
            sim.change_deployment(self.alternate_layout)
            alternate_obs,alternate_mask=sim.observation(request)
            candidate_action=int(self.alternative(alternate_obs,alternate_mask))
            if not 0<=candidate_action<len(alternate_mask) or not alternate_mask[candidate_action]:
                raise ValueError('Alternate S chose an illegal host')
        finally:
            sim.change_deployment(self.reference_layout)
        if candidate_action!=old_action:
            self.differed += 1
            self._nonmatching=True
            self.first_request=request.id
        return old_action

    def certificate(self):
        return AgreementCertificate(
            decisions_checked=self.checked,divergent_decisions=self.differed,
            first_divergent_request_id=self.first_request,
            same_physical_jobs=(self.differed==0),full_baseline_executed=True,
            supports_alternative_reward=(self.differed==0))

    def alternate_successor(self, *, external_fingerprint: str):
        """Materialize the certified alternate future-state at a macro boundary.

        This uses an exact P0 physical snapshot to rebind callbacks, then only
        changes the effective deployment matrix. The new frozen S must be the
        same stateless callable that passed the complete shadow-action audit.
        The returned simulator is a physical state, not a complete reward
        accountant or full replacement for the P1 macro bundle.
        """
        if self.differed or self.checked==0:
            raise RuntimeError('No action-equivalence proof for alternate successor')
        from copy import deepcopy
        from .checkpoint import snapshot,restore
        actual=snapshot(self.sim,external_fingerprint=external_fingerprint)
        env=deepcopy(self.sim.env)
        alt=restore(actual,env,self.alternative,external_fingerprint=external_fingerprint)
        alt.change_deployment(self.alternate_layout)
        return alt

    def alternate_reward(self, *,baseline_penalized_mean_seconds,
                         holding_tariff_per_macro,initial_layout,
                         delay_weight,switch_weight,removal_ratio,
                         resource_normalizer,env):
        """Recover the original P1 cost convention after EXACT action agreement.

        Full run's actual observed mean delay is reused.  Only resource tariffs
        differ for a redeployment that did not change any physical dispatch.
        """
        if self.differed:
            raise RuntimeError('Counterfactual dispatches diverged: full physical simulation REQUIRED')
        from edge_joint.adaptive_physics import footprint,switch_cost
        # Reuse exact original functions to avoid double counting.
        if float(env.cost['switch_weight'])!=float(switch_weight):
            raise ValueError('Switch tariff mismatch')
        holding=float(env.cost['holding_weight'])*footprint(env,self.alternate_layout)
        switching=float(switch_cost(env,np.asarray(initial_layout,dtype=bool),self.alternate_layout))
        if not np.isclose(holding_tariff_per_macro,holding):
            raise ValueError('Alternate holding tariff mismatch')
        reward=-(float(delay_weight)*float(baseline_penalized_mean_seconds)+holding+switching)
        return dict(reward_raw=reward,penalized_e2e_seconds=float(baseline_penalized_mean_seconds),
                    holding_cost=holding,switch_cost=switching,
                    status='EXACT_ACTION_EQUIVALENT_COUNTERFACTUAL',
                    supports_next_physical_work_state=True,
                    statement='Physical jobs identical; post-macro deployment metadata must be set to alternate layout')
