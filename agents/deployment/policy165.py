"""CPU bridge from a PyTorch scorer to REBUILD164. First derivatives only."""
from dataclasses import dataclass

import torch
from torch.autograd.function import once_differentiable

from .network165 import Actor


class _Logs(torch.autograd.Function):
    @staticmethod
    def forward(ctx,record,*heads):
        # Treat x, Y and B as fixed discrete observations. Compute all native
        # VJPs in FP64. No STE, no differentiating the selected component.
        saved = [torch.tensor(rows,dtype=torch.float64).reshape(3,-1)
                 for rows in zip(*record["jac"])]
        if any(J.shape[1]!=h.numel() or not torch.isfinite(J).all()
               for h,J in zip(heads,saved)):
            raise RuntimeError("invalid native adjoint")
        ctx.save_for_backward(*heads,*saved)
        return torch.tensor(record["logs"],dtype=torch.float64)

    @staticmethod
    @once_differentiable
    def backward(ctx,grad):
        values = ctx.saved_tensors
        return (None, *((grad @ J).reshape_as(h).to(h) for h,J in zip(values[:4],values[4:])))


@dataclass(frozen=True)
class Record:
    x: torch.Tensor
    y: tuple
    logs: torch.Tensor       # log pi(X), log p(Y), log q(B|Y)
    entropy: torch.Tensor    # detached MC contributions, not a loss
    phi: torch.Tensor
    xi: torch.Tensor
    gamma: torch.Tensor

    def entropy_surrogate(self):
        # For on-policy samples only. The derivative estimates dH(X).
        lx = self.logs[0]
        return -(1+lx.detach())*lx


class Policy(torch.nn.Module):
    def __init__(self,kernel,*,ordered=False):
        super().__init__()
        self.kernel = kernel
        self.actor = Actor(kernel.catalog(),ordered=ordered)

    def forward(self,history,*,action=None,seed=None):
        return self.score(self.actor(history),action=action,seed=seed)

    @torch.no_grad()
    def infer(self,history,seed):
        return self.score(self.actor(history),seed=seed,fast=True)

    def score(self,sc,*,action=None,seed=None,fast=False):
        """Pass exactly one of a fresh draw seed or a fixed matrix for replay."""
        self.actor.require_current(sc)
        if (action is None)==(seed is None) or (fast and action is not None):
            raise ValueError("supply a draw seed or a fixed matrix")
        if sc.a.device.type!="cpu" or sc.a.dtype not in (torch.float32,torch.float64):
            raise ValueError("CPU float32/float64 required")
        s,n = self.actor.s,self.actor.n
        x = None
        if action is not None:
            if action.shape!=(s,n) or not ((action==0)|(action==1)).all():
                raise ValueError("expected a binary stage by node matrix")
            x = action.detach().to(torch.uint8).flatten().tolist()
        conditional = {}

        def identity(z,y):
            key = tuple(y)
            if not conditional:
                conditional[key] = self.actor.phi(sc,key)
            return conditional[key][z].detach().tolist()

        raw = self.kernel.call(sc.gate.detach().tolist(),sc.a.detach().flatten(1).tolist(),
                               sc.psi.detach().tolist(),identity,x,0 if seed is None else seed,fast)
        mat = torch.tensor(raw["x"],dtype=torch.uint8).reshape(s,n)
        if fast:
            return mat
        y = tuple(raw["y"])
        phi = conditional[y]
        logs = _Logs.apply(raw,sc.gate,sc.a,sc.psi,phi)
        return Record(mat,y,logs,torch.tensor(raw["entropy"],dtype=torch.float64),phi,
                      torch.tensor(raw["xi"],dtype=torch.float64),
                      torch.tensor(raw["gamma"],dtype=torch.float64))
