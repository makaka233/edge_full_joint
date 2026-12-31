"""Causal marginal pricing for physical deployment comparisons only.

All costs here rank physical counterfactuals. They are never added to
request latencies and never exclude a deployment.
"""
import numpy as np
from simulation.joint200 import _Network


def expected_min(data):
    """Mean of min_k data_k U_k, U_k iid Uniform(.8,1.2), <=3 stages."""
    a=np.asarray(data)
    knots=np.unique(np.minimum(np.r_[0.,.8*a,1.2*a],1.2*a.min()))
    mid=.5*(knots[1:]+knots[:-1])
    half=.5*np.diff(knots)
    def prob(t):
        return np.clip((1.2-t[:,None]/a)/.4,0.,1.).prod(1)
    # Product of at most three affine functions in each interval.
    return half@(prob(mid+half/np.sqrt(3))+prob(mid-half/np.sqrt(3)))


class Shared(_Network):
    def __init__(self,w,whole):
        super().__init__(w,whole)
        self.mean=np.array([expected_min(w['data'][i:end])
            for start,end in zip(w['offset'][:-1],w['offset'][1:])
            for i in range(start,end)])
        self.last=np.repeat(w['offset'][1:],self.lengths)-1
        self.business=np.repeat(np.arange(len(self.rate)),self.lengths)

    def cut_floor(self,x):
        # Host sets equal to actual stage supports, no fixed neighbourhood.
        # Only work whose every replica is inside a set is indispensable.
        forced=(x@(1-x).T==0).T
        need=np.where(x,self.work,np.inf).min(1)
        cpu=np.add.reduceat(forced*need,self.lo,axis=1)
        demand=cpu@self.rate
        unmet=np.maximum(demand-x@self.w['cpu'],0.)
        cpu_floor=unmet/(1.725*cpu.max(1))
        # Every remote origin must receive at least the smallest remaining
        # product by traversing an outbound port. Count a request once per cut.
        volume=np.maximum.reduceat(forced*self.mean,self.lo,axis=1)
        upper=np.maximum.reduceat(forced*self.w['data'][self.last],self.lo,axis=1)
        inbound=(1-x)@self.w['demand']
        remote=(inbound*volume).sum(1)
        excess=np.maximum(remote-x@self.speed[:self.n],0.)
        wire_floor=excess/(1.8*upper.max(1))
        return 150.*max(cpu_floor.max(),wire_floor.max())

    def cost(self,x,steps=8):
        score,load,traffic=super().cost(x,steps)
        return max(score,self.cut_floor(x)),load,traffic

    def marginal(self,load,usage,volumes):
        times,tx=super().rates(load,usage)
        times+=self.share*((load-self.background)*(1.+2.*load))
        # A new MiB influences all the flows whose bottleneck is on this
        # route, even when their endpoints and their business differ.
        # Match rates() operation order exactly, including the inner sum.
        rate=(1.+(usage+usage*usage))/self.speed
        mask=rate[self.links]==tx.ravel()[self.rows]
        rows,links=self.rows[mask],self.links[mask]
        ties=np.bincount(rows,minlength=self.n**2)
        weights=volumes.ravel()[rows]/ties[rows]
        burden=np.bincount(links,weights=weights,minlength=len(usage))
        surcharge=burden*(1.+2.*usage)/self.speed**2
        np.add.at(tx.ravel(),self.rows,surcharge[self.links])
        return times,tx
