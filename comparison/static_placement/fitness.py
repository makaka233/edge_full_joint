"""Explicit no-queue response-time surrogate, never a KKT performance oracle."""
from dataclasses import dataclass
import numpy as np


@dataclass
class Inputs:
    cpu: np.ndarray
    wireless: np.ndarray
    stages: np.ndarray
    paths: np.ndarray
    services: list
    spec: np.ndarray
    capacity: np.ndarray

    @classmethod
    def from_environment(cls,e):
        w=e.w
        return cls(w.nodes[:,0].copy(),w.nodes[:,3].copy(),w.stages.copy(),
                   w.path_seconds_per_mbit.copy(),[list(x) for x in e.c.services],
                   e.spec.copy(),e.capacity.copy())

    def serializable(self):
        return {k:v.tolist() if isinstance(v,np.ndarray) else v for k,v in vars(self).items()}


def response_table(inputs,x):
    """All access/service types, exact deterministic arithmetic for this surrogate.

    Paper equations (3),(5): closest hosting site, retaining the current site
    when possible. Replace uniform hop time by the frozen route's seconds/Mbit.
    Lowest node id breaks ties. CPU time = stage work / node capacity. Wireless
    entry counted once; no nonexistent final return transfer; no KKT queues.
    """
    n=len(inputs.cpu);out=np.empty((n,len(inputs.services)))
    for service,chain in enumerate(inputs.services):
        source=np.arange(n);total=inputs.stages[chain[0],1]/inputs.wireless
        for k in chain:
            if not x[k].any():raise ValueError('Missing edge stage; cloud fallback prohibited')
            transfer=inputs.paths[source]*inputs.stages[k,1]
            nodes=np.argmin(np.where(x[k][None,:],transfer,np.inf),axis=1)
            total=total+transfer[np.arange(n),nodes]+inputs.stages[k,0]/inputs.cpu[nodes]
            source=nodes
        out[:,service]=total
    if not np.isfinite(out).all() or not (out>0).all():raise ValueError('Invalid response surrogate')
    return out


class Fitness:
    def __init__(self,inputs,counts):
        self.inputs=inputs;self.counts=np.asarray(counts,dtype=np.int64);self.cache={};self.evaluations=0
        assert self.counts.shape==(len(inputs.cpu),len(inputs.services)) and self.counts.sum()>0
    def __call__(self,x):
        key=np.packbits(x).tobytes()
        if key not in self.cache:
            self.cache[key]=float(np.sum(response_table(self.inputs,x)*self.counts)/self.counts.sum())
            self.evaluations+=1
        return self.cache[key]
