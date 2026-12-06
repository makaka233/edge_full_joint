"""Two factual value components and a pre-block feasibility decision."""
from collections import deque
import math

import torch
from torch import nn

from edge_joint.deployment_constraint import DeploymentConstraint
from edge_joint.joint_timing import bootstrap_returns


class ComponentGate(nn.Module):
    """Algebraically split the old affine conditional value at any multiplier."""

    def __init__(self,previous):
        super().__init__()
        self.hidden=previous.hidden
        self.policy=previous.policy
        width=previous.value.in_features//2
        self.value=nn.Linear(width,2)
        self.multiplier=previous.multiplier
        with torch.no_grad():
            weights=previous.value.weight[0]
            self.value.weight[0].copy_(-weights[:width]+weights[width:])
            self.value.weight[1].copy_(-weights[width:]/previous.reference)
            self.value.bias[0].copy_(-previous.value.bias[0])
            self.value.bias[1].zero_()

    def components(self,state):
        return self.value(self.hidden(state))

    def forward(self,state):
        features=self.hidden(state)
        c,g=self.value(features).unbind(-1)
        return self.policy(features).squeeze(),-c-self.multiplier*g


class FeasibleDeployment(DeploymentConstraint):
    def __init__(self,scale,gate,gamma,dual_lr,recent_cohorts):
        super().__init__(scale,gate,gamma,dual_lr)
        self.recent=deque(recent_cohorts,maxlen=32)
        self.decision=self.decide()

    def decide(self):
        seconds=math.fsum(x["penalty_seconds"] for x in self.recent)
        requests=sum(x["requests"] for x in self.recent)
        mean=seconds/requests if requests else None
        enough=len(self.recent)==32 and requests>0
        mode="cost" if enough and mean<=self.scale.target else "constraint"
        reason="insufficient_scored_history" if not enough else ("within_target" if mode=="cost" else "above_target")
        return dict(mode=mode,reason=reason,mean=mean,requests=requests,cohorts=len(self.recent))

    def components(self,state):
        return self.gate.components(state)

    def observe(self,current,previous,terminal,clock):
        mixed=super().observe(current,previous,terminal,clock)
        row=current["constraint"]
        self.recent.extend(row["released"])
        selected="c" if self.decision["mode"]=="cost" else "causal_g"
        row.update(diagnostic_mixed_utility=mixed,actual_actor_mode=self.decision["mode"],
                   mode_evidence=self.decision,utility=-row[selected])
        return row["utility"]

    def prepare_update(self,actor,credit,bootstrap):
        values=torch.stack([value for _,_,value in credit])
        targets=torch.stack([bootstrap_returns([r[key] for r in self.releases],self.gamma,float(bootstrap[i]))
                             for i,key in enumerate(("c","causal_g"))],dim=1)
        advantages=targets-values.detach()
        discounts=self.gamma**torch.arange(len(credit))
        logp=torch.stack([lp for _,lp,_ in credit])
        losses=(discounts[:,None]*logp[:,None]*advantages).mean(0)
        params=tuple(p for p in actor.parameters() if p.requires_grad)
        vectors=[torch.cat([v.flatten() for v in torch.autograd.grad(loss,params,retain_graph=True)])
                 for loss in losses.unbind()]
        norms=[float(v.norm()) for v in vectors]
        dot=float(vectors[0]@vectors[1])
        part=0 if self.decision["mode"]=="cost" else 1
        selected=[(gate_logp,lp,-value[part]) for gate_logp,lp,value in credit]
        audit=dict(predictions=values.detach().tolist(),targets=targets.tolist(),advantages=advantages.tolist(),
                   gradient_norms=norms,gradient_dot=dot,gradient_cosine=dot/(norms[0]*norms[1]) if all(norms) else None,
                   selected=part,actor_gradient_sign_convention="loss descent on positive component advantages")
        return selected,-targets[:,part],torch.nn.functional.smooth_l1_loss(values,targets),audit

    def advance(self):
        audit=super().advance()
        decision=self.decision
        self.decision=self.decide()
        return audit|dict(mode_used=decision,mode_next=self.decision,
                          changed=decision["mode"]!=self.decision["mode"],lambda_used_for_actor=False)
