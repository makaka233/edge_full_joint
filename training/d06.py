"""Local, frozen-opponent D06 update. No gradient through placement or physics."""
from copy import deepcopy
from dataclasses import dataclass
import math

import torch
from torch.nn.utils import parameters_to_vector, vector_to_parameters

from agents.deployment.d06 import BLOCKS,SIGMA
from simulation.demand import H


@dataclass(frozen=True)
class Outcome:
    elapsed: float
    score: float | None

    def __post_init__(self):
        if (self.elapsed<0 or not math.isfinite(self.elapsed)
                or (self.score is not None and not math.isfinite(self.score))):
            raise ValueError('invalid physical result')

    @property
    def success(self):
        return int(self.score is not None)


def compare(a,b):
    if a.success!=b.success:
        return float(a.success-b.success)
    if not a.success:
        return a.elapsed/(H+a.elapsed)-b.elapsed/(H+b.elapsed)
    delta = a.score-b.score
    return delta/(1+abs(delta))


@dataclass(frozen=True)
class Sample:
    observation: object
    base: torch.Tensor
    other: torch.Tensor
    outcomes: tuple

    def weights(self):
        if len(self.outcomes)!=4 or not all(isinstance(v,Outcome) for v in self.outcomes):
            raise ValueError('all four physical outcomes required')
        a,*others = self.outcomes
        return [(compare(a,b),a.success-b.success) for b in others]


class Learner:
    def __init__(self,actor):
        self.actor = actor
        self.optim = [torch.optim.Adam(b.parameters(),lr=.0003) for b in actor.blocks]

    def update(self,records,opportunities):
        if opportunities<len(records) or opportunities<=0:
            raise ValueError('invalid predeclared denominator')
        if not records:
            return dict(states=0,opportunities=opportunities,blocks={})
        features = [self.actor.features(r.observation) for r in records]
        diff = torch.stack([r.base-r.other for r in records]).detach()
        weights = diff.new_tensor([r.weights() for r in records])
        info = {}
        for b,name in enumerate(BLOCKS):
            net = self.actor.blocks[b]
            def means():
                return torch.stack([net(f,self.actor.decode.fit) for f in features])
            mu = means()
            # Each block is evaluated at exactly the sampling version.
            dot = (mu*diff[:,b]).sum((-1,-2))/(2*SIGMA**2*opportunities)
            utility,survival = (dot[:,None]*weights[:,b]).sum(0)
            params = list(net.parameters())
            g = torch.autograd.grad(utility,params,retain_graph=True)
            h = torch.autograd.grad(survival,params)
            info[name] = self._step(params,self.optim[b],g,h,means,mu.detach())
        return dict(states=len(records),opportunities=opportunities,blocks=info)

    @staticmethod
    @torch.no_grad()
    def _step(params,opt,g,h,means,original):
        grad = parameters_to_vector(g)
        guard = parameters_to_vector(h)
        if not torch.isfinite(grad).all() or not torch.isfinite(guard).all():
            raise ArithmeticError('invalid gradients')
        report = dict(norm=grad.norm().item(),scale=0.,kl=0.,projected=False)
        if not torch.any(grad):
            return report
        before = parameters_to_vector(params)
        saved = deepcopy(opt.state_dict())
        for p,t in zip(params,g):
            p.grad = -t
        opt.step()
        opt.zero_grad(set_to_none=True)
        step = parameters_to_vector(params)-before
        inner = step@guard
        if inner<0:
            step -= (inner/(guard@guard))*guard
            report['projected'] = True
        if grad@step>0:
            for idx in range(16):
                scale = .5**idx
                vector_to_parameters(before+scale*step,params)
                displacement = means()-original
                kl = (displacement.square().sum((-2,-1)).max()/(2*SIGMA**2)).item()
                if math.isfinite(kl) and kl<=.02 and kl>0.:
                    report.update(scale=scale,kl=kl)
                    return report
        # Restore the unmodified policy and all optimizer moments on rejection.
        vector_to_parameters(before,params)
        opt.load_state_dict(saved)
        return report
