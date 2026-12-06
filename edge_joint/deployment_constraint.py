"""Causal request-weighted constraint for fixed-interval deployment training."""
from dataclasses import dataclass
import math

import torch
from torch import nn


@dataclass(frozen=True)
class CostDelayScale:
    cost: float
    requests: float
    target: float

    def totals(self, cohort):
        samples=cohort["penalized_delays"]
        if len(samples)!=cohort["requests"] or not all(math.isfinite(x) and x>=0. for x in samples):
            raise ValueError("Inconsistent scoring cohort")
        return math.fsum(samples),len(samples)

    def residual(self, penalty_seconds, requests):
        return (penalty_seconds-self.target*requests)/(self.target*self.requests)


class MultiplierGate(nn.Module):
    """Keep the original frozen features and initial value, condition only the baseline."""

    def __init__(self, original, initial):
        super().__init__()
        self.hidden=original.hidden
        self.policy=original.policy
        features=original.value.in_features
        self.value=nn.Linear(2*features,1)
        self.reference=float(initial)
        self.multiplier=float(initial)
        with torch.no_grad():
            self.value.weight.zero_()
            self.value.weight[:,:features].copy_(original.value.weight)
            self.value.bias.copy_(original.value.bias)

    def forward(self,state):
        features=self.hidden(state)
        shift=self.multiplier/self.reference-1.
        return self.policy(features).squeeze(),self.value(torch.cat((features,shift*features),dim=-1)).squeeze()


class DeploymentConstraint:
    def __init__(self, scale, gate, gamma, dual_lr):
        self.scale,self.gate,self.gamma,self.dual_lr=scale,gate,gamma,dual_lr
        self.releases=[]

    def observe(self, current, previous, terminal, clock):
        cost=(current["holding_cost"]+current["switch_cost"])/self.scale.cost
        groups=([(previous,1/self.gamma)] if previous is not None else [])+([(current,1.)] if terminal else [])
        residual=0.
        released=[]
        for cohort,weight in groups:
            if clock<cohort["score_deadline"]:
                raise ValueError("Constraint read before scoring deadline")
            penalty,n=self.scale.totals(cohort)
            residual+=weight*self.scale.residual(penalty,n)
            released.append(dict(period=cohort["period"],penalty_seconds=penalty,requests=n,weight=weight))
        reward=-cost-self.gate.multiplier*residual
        row=dict(c=cost,causal_g=residual,lambda_used=self.gate.multiplier,utility=reward,released=released)
        current["constraint"]=row
        self.releases.append(row)
        return reward

    def advance(self):
        if len(self.releases)!=8:
            raise ValueError("Expected the same eight causal releases as the Actor")
        weights=[self.gamma**i for i in range(len(self.releases))]
        before=self.gate.multiplier
        residual=sum(w*r["causal_g"] for w,r in zip(weights,self.releases,strict=True))/sum(weights)
        after=max(0.,before+self.dual_lr*residual)
        if not math.isfinite(residual) or not math.isfinite(after):
            raise ValueError("Nonfinite multiplier update")
        released=[cohort for r in self.releases for cohort in r["released"]]
        self.gate.multiplier=after
        self.releases.clear()
        return dict(estimated_g=residual,lambda_before=before,lambda_after=after,
                    penalized_seconds=math.fsum(x["penalty_seconds"] for x in released),
                    requests=sum(x["requests"] for x in released),
                    cohorts=[x["period"] for x in released])
