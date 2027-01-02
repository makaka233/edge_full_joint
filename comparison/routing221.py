"""Independent stable whole-replica controller with content-independent routing."""
import numpy as np
from scipy.optimize import linprog
from scipy.sparse import csr_matrix
from simulation.env221 import check


def dispatch(w,x):
    """Minimize a common sufficient load bound for nodes and shared path neighborhoods.

    Using content-independent draws gives the required expected first moments.
    At an AP, and across interior hops, charge conservative *known* quantities.
    Each remaining source of contention is the selected destination NIC.
    """
    check(w,x,True)
    use=x[w.off[:-1]].astype(bool)
    s,j=np.where(use)
    # Species rate parameter affects the bound, cancels in the argmin.
    offered=w.m*w.rate
    mb=w.base*.000768
    data_rate=mb*w.pop*offered*.008
    sources=(w.ap_share*mb).sum(1)*offered*.008
    port=w.port[w.n:]
    # Any actual AP has at least the maximum bottleneck across its destinations.
    ap_price=(sources*(1/(.752*port.max(1))-1/7.52)).max()
    base=data_rate.sum()/7.52+ap_price
    ind=np.arange(len(s))
    def flow_matrix(rows,values,count):
        return csr_matrix((values,(rows,ind)),shape=(count,len(s))).toarray()
    cpu=flow_matrix(j,offered*w.pop[s]*w.work[s]/(.90*w.rated[j]),w.n)
    nic=flow_matrix(j,data_rate[s]*(1/(.752*w.nic[j])-1/7.52),w.n)
    route=flow_matrix(s,np.ones(len(s)),w.s)
    load=np.vstack([cpu,nic])
    const=np.repeat([0.,base],w.n)
    result=linprog(np.r_[np.zeros(len(ind)),1],A_ub=np.c_[load,-np.ones(2*w.n)],b_ub=-const,
                   A_eq=np.c_[route,np.zeros(w.s)],b_eq=np.ones(w.s),method='highs')
    if not result.success:raise ArithmeticError(result.message)
    frac=np.maximum(0,result.x[:-1])
    frac/=(route@frac)[s]
    shares=np.zeros(use.shape)
    shares[s,j]=frac
    pressure=load@frac+const
    return shares,pressure[:w.n],pressure[w.n:]
