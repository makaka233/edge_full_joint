"""D/T only learn from EXECUTED placements and physically settled rewards.

The observer can be wired to the original 74-dimensional PlannedTiming model.
It does not invent counterfactual outcomes for rejected D proposals. This is a
replay-level bridge; it does not call any optimizer without an actual model.
"""
from dataclasses import dataclass
import math
from typing import Sequence
import numpy as np
from .exact_macro import ExactMacroReturn
from .protocol import ValidationError


@dataclass(frozen=True)
class FactualTimingSample:
    gs: int
    observation: tuple[float,...]
    action: int
    next_observation: tuple[float,...]
    reward_raw: float
    terminated: bool
    originating_layout: str
    executed_layout: str
    candidate_layout: str
    policy_version: str
    scored_at: float
    source: str = 'continuous_original_native_factual_T_transition'


@dataclass(frozen=True)
class FactualDeploymentSample:
    gs: int
    timing_context: tuple[float,...]
    actual_placement: str
    reward_raw: float
    scored_at: float
    source: str = 'executed_matrix_evidence_only_not_D_policy_gradient'


class _Decision:
    def __init__(self,gs,observation,action,old_layout,proposed_layout,executed_layout,version):
        self.gs=gs
        self.observation=observation
        self.action=action
        self.old_layout=old_layout
        self.proposed_layout=proposed_layout
        self.executed_layout=executed_layout
        self.version=version
        self.next_observation=None


class FactualCreditCollector:
    """Synchronized real physical return + T successor, no mixed trajectories.

    To create a T sample, a registered executed decision, the NEXT actual
    decision-time observation and its own EXACT native settled cohort are all
    mandatory. A D sample exists only if its proposal was actually deployed.
    """
    def __init__(self, *, t_features: int=74, d_features: int|None=None):
        if t_features<1 or (d_features is not None and d_features<1):
            raise ValueError('Invalid model observation dimensions')
        self.t_features=t_features
        self.d_features=d_features
        self.decisions={}
        self.returned=set()
        self.t_samples=[]
        self.d_samples=[]

    def _observation(self,obs,size):
        a=np.asarray(obs,dtype=float)
        if a.ndim!=1 or a.size!=size or not np.isfinite(a).all():
            raise ValidationError('Decision observation violates explicit model contract')
        return tuple(float(v) for v in a)

    def choose(self, *, gs:int, observation, action:int, old_layout:str,
               proposed_layout:str, executed_layout:str, version:str):
        if gs!=len(self.decisions) or action not in (0,1) or not version:
            raise ValidationError('Missing/duplicate or reordered physical decision')
        obs=self._observation(observation,self.t_features)
        if not old_layout or not proposed_layout or not executed_layout:
            raise ValidationError('Missing original/proposed/executed layout identity')
        if action==0 and executed_layout!=old_layout:
            raise ValidationError('KEEP cannot execute an unevaluated deployment')
        if action==1 and executed_layout!=proposed_layout:
            raise ValidationError('REDEPLOY must execute its sampled proposal')
        self.decisions[gs]=_Decision(gs,obs,action,old_layout,proposed_layout,executed_layout,version)
        if gs>0:
            prior=self.decisions[gs-1]
            prior.next_observation=obs

    def accept_settled(self, receipt:ExactMacroReturn, *, terminal:bool=False):
        if not isinstance(receipt,ExactMacroReturn) or not receipt.valid_full_macro or \
                receipt.source!='original_native_event_engine_exact_cohort':
            raise ValidationError('D/T credit requires actual native event-level settled receipt')
        gs=receipt.gs
        if gs not in self.decisions or gs in self.returned:
            raise ValidationError('Unknown or already consumed factual macro return')
        d=self.decisions[gs]
        if d.executed_layout != receipt.layout_digest or (gs>0 and
              (d.action==0)!=(receipt.action=='KEEP')):
            raise ValidationError('Factual return does not correspond to the executed layout/action')
        if not math.isfinite(receipt.reward_raw) or receipt.actual_score_time<receipt.deadline-1e-9:
            raise ValidationError('Physically unscored or nonfinite native system return')
        if abs(receipt.reward_raw + receipt.delay_cost + receipt.holding_cost + receipt.switching_cost)>1e-7:
            raise ValidationError('Physical Reward algebra mismatch')
        if d.next_observation is None and not terminal:
            raise ValidationError('T credit precedes its actual physical successor')
        nxt=tuple(0. for _ in range(self.t_features)) if terminal else d.next_observation
        self.t_samples.append(FactualTimingSample(gs,d.observation,d.action,nxt,
              float(receipt.reward_raw),bool(terminal),d.old_layout,
              d.executed_layout,d.proposed_layout,d.version,float(receipt.actual_score_time)))
        if d.action==1:
            # This record is an executed action's physics receipt, NOT a valid
            # 28x32x39 D actor gradient: it lacks the sampled Gaussian latent
            # and behavior log-density. Preserve it solely as factual evidence.
            self.d_samples.append(FactualDeploymentSample(gs,d.observation,
                  d.executed_layout,float(receipt.reward_raw),float(receipt.actual_score_time)))
        self.returned.add(gs)
        return self.t_samples[-1]

    def counts(self):
        return dict(decisions=len(self.decisions),T_factual=len(self.t_samples),
                    D_executed=len(self.d_samples),pending=len(self.decisions)-len(self.returned),
                    rejected_D_proposals_credited=0)
