"""Ordered, masked AP/service histories, newest closed interval first."""
from dataclasses import dataclass, replace

import torch

from .network165 import History


@dataclass(frozen=True, kw_only=True)
class OrderedHistory(History):
    rates: torch.Tensor  # [24,32,8] requests/s. Missing payload is ignored.
    valid: torch.Tensor  # same axes, boolean


def from_observation(h, obs, count):
    if not 0 <= count <= 24:
        raise ValueError("history extent")
    r = torch.tensor(obs[:6144], dtype=h.cells.dtype).reshape(24,32,8)
    m = (torch.arange(24) < count)[:,None,None].expand_as(r)
    if not torch.isnan(r[~m]).all():
        raise ValueError("unexpected open or future history")
    return OrderedHistory(**vars(h), rates=r.masked_fill(~m,0), valid=m.clone())


def inputs(h, sid):
    """Derive both routes from one source so reverse-mode includes the summary path."""
    if not isinstance(h, OrderedHistory):
        raise ValueError("ordered history required")
    m,r = h.valid,h.rates
    if (m.dtype != torch.bool or r.dtype != h.cells.dtype or
            m.shape != (24,32,8) or r.shape != m.shape):
        raise ValueError("history mask or shape")
    r = r.masked_fill(~m,0)
    if not torch.isfinite(r).all() or (r<0).any():
        raise ValueError("invalid observed arrival rate")
    # Only the legacy summary is pooled. A single valid bucket has no older mean.
    mean = r[1:].sum(0)/m[1:].sum(0).clamp_min(1)
    summary = torch.stack((r[0],mean,m.any(0).to(r)),dim=-1)
    cells = torch.cat((summary.permute(1,0,2)[sid],h.cells[...,3:]),dim=-1)
    # 24 common valid bits previously added energy proportional to history length.
    # This fixed invertible change of units bounds their joint L2 norm by one.
    time = torch.cat((r,m.to(r)/(24**.5)),dim=0).permute(1,2,0)
    return replace(h,cells=cells),time


def state(cat,obs,n,b,prior,periods,dtype):
    from training.live166 import state as legacy
    return from_observation(legacy(cat,obs,n,b,prior,periods,dtype),obs,n)
