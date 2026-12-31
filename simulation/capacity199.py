"""Capacity-aware non-learning physical challengers."""
import numpy as np
from simulation.control199 import _Planner, verify


def balanced(w,split=False):
    # Full-chain placement, reusing the same initial legal coverage as topo.
    # Approximate a host's available shares by the first-frame CPU and
    # result TX pressure resident there. This is a score, never a constraint.
    plan=_Planner('topo',w)
    plan.cover()
    rate=plan.d.sum(0)
    lo=w['offset'][:-1]
    n=plan.n
    jobs=np.add.reduceat(plan.work,lo,axis=0)
    tx=w['data'][w['offset'][1:]-1]
    t=np.add.reduceat(plan.time,lo,axis=0)
    inv=plan.wire[:-1]
    weight=np.divide(plan.d.T,rate[:,None],out=np.zeros_like(plan.d.T,dtype=float),
                     where=rate[:,None]>0)
    tx_time=(weight@inv.T)*tx[:,None]
    burden=np.maximum(jobs/plan.cpu,tx[:,None]/w['bw'][:n])
    speed=1./burden
    whole=np.minimum.reduceat(plan.x,lo,axis=0)
    # Split coverage can be unavoidable. A partially resident chain
    # requires only its missing stages to open a whole copy here.
    rm=np.add.reduceat(plan.r[:,None]*(~plan.x),lo,axis=0)
    sm=np.add.reduceat(plan.s[:,None]*(~plan.x),lo,axis=0)
    while True:
        r,s=plan.room()
        feasible=(~whole)&(rm<=r)&(sm<=s)
        if not feasible.any():break
        # Load under capacity-proportional whole-chain assignment.
        den=np.maximum((whole*speed).sum(1),1.e-12)
        rho=rate/den
        b=int(np.argmax(np.where(feasible.any(1),rho,-np.inf)))
        load=(rho[:,None]*whole).sum(0)-rho[b]*whole[b]
        # Minimise completion proxy for this chain. Congested hosts and
        # contended result ports have lower effective service capacity.
        eta=(t[b]+tx_time[b])*(1+load)**2
        objective=speed[b]/eta
        j=int(np.argmax(np.where(feasible[b],objective,-np.inf)))
        plan.x[plan.parts[b],j]=True
        whole[b,j]=True
    if split:
        # The identical chain coverage and all residual opportunities.
        # Individual and multi-stage additions are scored on the full network.
        partial=_Planner('joint',w)
        partial.x[:]=plan.x
        partial.fill()
        plan=partial
    x=plan.x.astype(np.int32)
    verify(w,x)
    return x
