"""Actual executed-action credits for one continuous original-native trajectory.

This bridge can drive original D/S/T optimizers. It never infers outcomes for
T-rejected placement proposals, and never substitutes a fluid delay proxy.
The D update here is a minimal on-policy smoke rule, not a claim that the
full long-horizon D value problem has been solved.
"""
from __future__ import annotations
from dataclasses import dataclass
from collections import defaultdict
import math
import torch

from .exact_macro import ExactMacroReturn
from .protocol import ValidationError


@dataclass
class PlacementAction:
    gs: int
    matrix_digest: str
    log_probability: torch.Tensor
    _scored: bool = False


class ExecutedDeploymentCredit:
    """Collect real executed Gaussian D samples; all scores are delayed exact receipts.

    Each sampled D action is credited with the mean original native Reward
    during its *observed* holding interval, up to the next actual D action
    or the current update boundary. This is a finite observed-return estimator,
    not an oracle for unknown future demand. KEEP proposals are never scored.
    """
    def __init__(self):
        self.actions: dict[int, PlacementAction] = {}
        self.receipts: dict[int, ExactMacroReturn] = {}
        self.used: set[int] = set()
        self.dropped_unexecuted = 0

    def register(self,gs:int,*,executed:bool,executed_digest:str,candidate_digest:str,
                 log_probability:torch.Tensor|None):
        if gs<0 or gs in self.actions or not executed_digest or not candidate_digest:
            raise ValidationError('Invalid D action identity')
        if not executed:
            if log_probability is not None:
                raise ValidationError('A rejected D proposal cannot enter executed-action policy gradient')
            self.dropped_unexecuted+=1
            return False
        if executed_digest!=candidate_digest or log_probability is None or not isinstance(log_probability,torch.Tensor):
            raise ValidationError('Executed D action is missing the original sampled Gaussian log-density')
        if log_probability.ndim!=0 or not log_probability.requires_grad or not torch.isfinite(log_probability):
            raise ValidationError('D log-density must be a finite differentiable scalar')
        self.actions[gs]=PlacementAction(gs,executed_digest,log_probability)
        return True

    def accept(self,receipt:ExactMacroReturn):
        if not isinstance(receipt,ExactMacroReturn) or not receipt.valid_full_macro or \
                receipt.source!='original_native_event_engine_exact_cohort':
            raise ValidationError('Only complete original native cohort receipts are eligible')
        if receipt.gs in self.receipts:
            raise ValidationError('Duplicate physical return')
        if not math.isfinite(receipt.reward_raw) or not math.isfinite(receipt.delay_cost):
            raise ValidationError('Nonfinite physical reward')
        if abs(receipt.reward_raw + receipt.delay_cost + receipt.holding_cost + receipt.switching_cost)>1e-7:
            raise ValidationError('Original native cost decomposition inconsistent')
        self.receipts[receipt.gs]=receipt

    def eligible(self, cutoff: int):
        actions=sorted(self.actions)
        available=[]
        for index, gs in enumerate(actions):
            if gs in self.used or gs>=cutoff:continue
            next_action=actions[index+1] if index+1<len(actions) else cutoff
            stop=min(next_action,cutoff)
            # Never use partially scored or missing true macro returns.
            if gs in self.receipts and all(k in self.receipts for k in range(gs,stop)):
                available.append((gs,stop))
        return available

    def update(self,policy,opt,*,cutoff:int,baseline_reward:float|None=None,
               clip_grad:float=5.,gamma:float=.99):
        eligible=self.eligible(cutoff)
        if not eligible:
            return dict(updated=False,reason='no_complete_executed_placement_returns',samples=0)
        if clip_grad<=0 or not 0<gamma<=1:raise ValueError('Invalid D gradient contract')
        losses=[];values=[]
        for start,end in eligible:
            discounted=sum(gamma**(k-start)*self.receipts[k].reward_raw for k in range(start,end))
            denom=sum(gamma**i for i in range(end-start))
            value=discounted/denom
            values.append(value)
        # A deliberately explicit, externally registered baseline avoids
        # manufacturing a reward improvement merely by centering one sample.
        if baseline_reward is None:
            return dict(updated=False,reason='no_causal_D_return_baseline',samples=len(values))
        if not math.isfinite(baseline_reward):raise ValueError('Nonfinite D baseline')
        for (start,end),value in zip(eligible,values):
            losses.append(-self.actions[start].log_probability * (value-baseline_reward))
        loss=torch.stack(losses).mean()
        opt.zero_grad(set_to_none=True);loss.backward()
        gradient=torch.nn.utils.clip_grad_norm_(policy.parameters(),clip_grad,error_if_nonfinite=True)
        opt.step()
        self.used.update(start for start,_ in eligible)
        return dict(updated=True,samples=len(eligible),score_mean=float(sum(values)/len(values)),
                    baseline_reward=float(baseline_reward),loss=float(loss.detach()),
                    gradient=float(gradient),source='factual_original_native_executed_D_only')


def native_t_transition(sample,receipt:ExactMacroReturn,*,world:str,periods:int=168):
    """Encode an actual 74-feature action for original VersionedTiming replay."""
    from edge_joint.versioned_timing import VersionedTransition
    if sample.gs!=receipt.gs or sample.executed_layout!=receipt.layout_digest or \
       sample.source!='continuous_original_native_factual_T_transition' or \
       receipt.source!='original_native_event_engine_exact_cohort':
        raise ValidationError('T original physical credit mismatch')
    if len(sample.observation)!=74 or len(sample.next_observation)!=74 or not sample.policy_version:
        raise ValidationError('Original 74D timing observation/version mismatch')
    return VersionedTransition(obs=list(sample.observation),action=sample.action,
          next_obs=list(sample.next_observation),terminated=sample.terminated,
          period=int(sample.gs+1),h=max(0,int(periods-sample.gs-1)),
          cost=float(receipt.holding_cost+receipt.switching_cost),
          released_P=float(receipt.mean_penalized_e2e_seconds or 0.)*receipt.arrivals,
          released_N=int(receipt.arrivals),
          released_legacy_delay_cost=float(receipt.delay_cost),
          world=str(world),source='factual',age=0.,command_age=0.,
          collection_step=int(sample.gs+1),ds_version=sample.policy_version)


def calibrated_t_scales(receipts):
    """Normalize by *observed* one-period physical costs and delay sums."""
    rows=list(receipts)
    if not rows or any(not isinstance(r,ExactMacroReturn) for r in rows):
        raise ValidationError('Timing scale calibration requires real settled native cohorts')
    cost=sum(r.holding_cost+r.switching_cost for r in rows)/len(rows)
    delay=sum((r.mean_penalized_e2e_seconds or 0.)*r.arrivals for r in rows)/len(rows)
    C0=max(cost,1.e-6);P0=max(delay,1.e-6)
    return dict(C0=C0,P0=P0,A0=1.,mean_cost_C0=cost/C0,
                mean_P_P0=delay/P0,b0=-(cost/C0+delay/P0),
                bA=-1./167,source='observed_full_original_native_cohort_prefix')
