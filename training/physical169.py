"""Observed-event supervision. Scale versions are immutable batch inputs."""
from dataclasses import dataclass, asdict
import math
import torch


@dataclass(frozen=True)
class Scale:
    version: int = 0
    count: tuple = (0,)*4
    mean: tuple = (0.,)*4
    m2: tuple = (0.,)*4

    def units(self):
        # Population SD. With insufficient observations use unit scale.
        sd = [math.sqrt(v/n) if n>1 else 0. for v,n in zip(self.m2,self.count)]
        return tuple(x if x>=1e-8 else 1. for x in sd)

    def state(self):
        return dict(schema=16901,**asdict(self))

    @classmethod
    def restore(cls,s):
        if set(s)!={"schema","version","count","mean","m2"} or s["schema"]!=16901:
            raise ValueError("statistics format")
        fields = [tuple(s[k]) for k in ("count","mean","m2")]
        if (type(s["version"])!=int or s["version"]<0 or any(len(v)!=4 for v in fields)
                or any(type(n)!=int or n<0 for n in fields[0])
                or not all(math.isfinite(x) for x in fields[1]+fields[2]) or min(fields[2])<0):
            raise ValueError("statistics values")
        return cls(s["version"],*fields)

    def after(self,labels):
        """Call only after consuming the whole previous batch. No tail samples."""
        n,m,v = list(self.count),list(self.mean),list(self.m2)
        for label in labels:
            y,mask = observed(label)
            for k in range(4):
                valid = mask[...,k].any(2)
                vals = y[...,k]
                if k==1:  # one physical CPU reading per node and interval
                    vals,valid = vals[0],valid.any(0)
                a = vals[valid]
                if not a.numel():
                    continue
                j = a.numel()
                u = float(a.mean())
                delta = u-m[k]
                v[k] += float((a-u).square().sum()) + delta**2*n[k]*j/(n[k]+j)
                m[k] += delta*j/(n[k]+j)
                n[k] += j
        return Scale(self.version+1,tuple(n),tuple(m),tuple(v))


def observed(label):
    y = torch.as_tensor(label["y"],dtype=torch.float64).detach()
    mask = torch.as_tensor(label["mask"]).detach()
    if (y.shape!=(22,32,4) or mask.shape!=(22,32,2,4) or mask.dtype!=torch.bool
            or mask.all(2).any() or not torch.isfinite(y[mask.any(2)]).all()):
        raise ValueError("invalid targets")
    return y,mask


def denominators(labels):
    counts = torch.zeros(4,dtype=torch.long)
    for item in labels:
        counts += observed(item)[1].sum((0,1,2))
    return counts


def auxiliary(pred,label,scale,counts=None):
    """Batch contribution. Select before arithmetic so missing NaN never leaks."""
    y,mask = observed(label)
    if pred.shape!=mask.shape:
        raise ValueError("off/on forecast shape")
    local = mask.sum((0,1,2))
    count = local if counts is None else counts
    if (count<local).any():
        raise ValueError("invalid denominator")
    losses = []
    for k,unit in enumerate(scale.units()):
        if not local[k]:
            losses.append(None)
            continue
        take = mask[...,k]
        actual = y[...,k,None].expand_as(take)[take]
        target = (actual-scale.mean[k])/unit
        losses.append((pred[...,k][take]-target).square().sum()/count[k])
    valid = [v for v in losses if v is not None]
    return (sum(valid)/int((count>0).sum()) if valid else None),losses


def combine(main,aux,enabled=True):
    """Flat, same ordered Actor parameters. Never differentiate the cap."""
    if main.shape!=aux.shape or main.ndim!=1:
        raise ValueError("direction layout")
    main,aux = main.detach(),aux.detach()
    r,a = float(main.norm()),float(aux.norm())
    if not math.isfinite(r+a):
        raise ValueError("nonfinite directions")
    factor = min(1.,.1*r/a) if enabled and r and a else 0.
    limited = aux*factor
    cosine = float((main/r)@(aux/a)) if r and a else None
    return main+limited,dict(main=r,auxiliary=a,limited=float(limited.norm()),
                             factor=factor,cosine=cosine)
