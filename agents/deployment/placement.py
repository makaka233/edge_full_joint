"""Agent-D for externally scheduled calls. The only action is a placement matrix."""
import math

import torch
from torch import nn

from agents.deployment.adaptive import Coverage, quality_weights, unit
from agents.deployment.agent_d import AgentD, advantages, targets
from agents.deployment.hierarchy import decision


class PlacementPolicy(nn.Module):
    """Keep the exact five-level generator and only its trainable parameters."""
    def __init__(self, graph):
        super().__init__()
        self.graph = graph
        self.log_odds = nn.Parameter(torch.zeros((), dtype=torch.double))
        self.spread = nn.Parameter(torch.zeros((), dtype=torch.double))
        self.log_scale = nn.Parameter(torch.zeros(5, dtype=torch.double))

    def encode(self, inputs):
        return self.graph.encode(inputs)

    def forward(self, encoded, active, width):
        # Reuse the unchanged position and split scores of REBUILD125.
        return Coverage.forward(self, encoded, active, width)

    def import_generator(self, source):
        params = source.state_dict()
        params.pop("retain")
        self.load_state_dict(params, strict=True)


class PlacementAgent(AgentD):
    """AgentD.act samples decision() directly. Recompute the same law for learning."""
    def __init__(self, catalog, routes, cfg):
        super().__init__(catalog, routes, cfg)
        self.actor = PlacementPolicy(self.actor)
        self.policy_optimizer = torch.optim.Adam([
            dict(params=[self.actor.log_odds],lr=.5),
            dict(params=[self.actor.spread,self.actor.log_scale],lr=.05),
            dict(params=self.actor.graph.parameters(),lr=.0003)],betas=(.8,.95))

    def save(self):
        return dict(super().save(),policy_optimizer=self.policy_optimizer.state_dict())

    def restore(self, obj):
        super().restore(obj)
        self.policy_optimizer.load_state_dict(obj["policy_optimizer"])

    def learn(self, rows, paths, outcomes):
        if len(rows)!=len(paths) or len(rows)!=len(outcomes) or any(
                len(path)!=len(o.increments) for path,o in zip(paths,outcomes)):
            raise ValueError("inconsistent batch")
        y=targets(outcomes)
        steps=[s for path in paths for s in path]
        ids=torch.tensor([i for i,path in enumerate(paths) for _ in path])
        inputs=torch.stack([s.features for s in steps])
        with torch.no_grad():
            w=torch.column_stack((advantages(y,self.value(inputs),ids),quality_weights(rows)))

        params=tuple(self.actor.parameters())
        scores=[]; errors=[]
        for step in steps:
            _,lp,_=decision(self.actor,step.inputs,step.caps,action=step.action)
            error=abs(step.logp-lp.item())
            if not math.isfinite(error) or error>=1e-8:
                raise ArithmeticError("placement probability mismatch")
            errors.append(error)
            gs=torch.autograd.grad(lp,params,allow_unused=True)
            scores.append(torch.cat([(torch.zeros_like(p) if g is None else g).flatten()
                                     for p,g in zip(params,gs)]))
        gradients=w.T @ torch.stack(scores)
        if not torch.isfinite(gradients).all():
            raise ArithmeticError("non-finite placement gradients")
        risk,delay,quality=map(unit,gradients)
        perf=quality+.20*delay
        joint=risk+perf-min(0.,float(perf@risk))*risk
        self.policy_optimizer.zero_grad(set_to_none=True)
        for p,g in zip(params,joint.split([p.numel() for p in params])):
            p.grad=g.view_as(p)
        history_grad=math.sqrt(sum(float(p.grad.square().sum()) for layer in
                               (self.actor.graph.history,self.actor.graph.access) for p in layer.parameters()))
        if joint.any():
            self.policy_optimizer.step()
            with torch.no_grad():
                self.actor.log_odds.clamp_(-6,6)
                self.actor.spread.clamp_(-8,8)
            if not all(torch.isfinite(p).all() for p in params):
                raise ArithmeticError("non-finite placement parameters")
        weight=1./torch.bincount(ids)[ids].double()
        for _ in range(self.cfg["value_steps"]):
            loss=((self.value(inputs)-y[ids]).square().sum(1)*weight).sum()/len(y)
            self.optimizer.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(self.value.parameters(),1.,error_if_nonfinite=True)
            self.optimizer.step()
        return dict(updated=bool(joint.any()),error=max(errors),norms=gradients.norm(dim=1).tolist(),
                    history_grad=history_grad,log_odds=self.actor.log_odds.item(),
                    spread=self.actor.spread.item(),log_scale=self.actor.log_scale.tolist())
