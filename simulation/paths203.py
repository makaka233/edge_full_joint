"""P15 physical comparators. Propose entire feasible paths, never direct S.
Only the time-zero observation enters the estimator. Flow tranches are
integration points for the estimator, not simulated packets or reservations.
"""
import numpy as np
from scipy.sparse import csr_matrix
from simulation.control203 import verify


def best_path(node, edges, fits):
    """Exact minimum additive price for 2/3 stages with collocation.

    In a three-stage path, condition on the middle host. Besides a diagonal
    restriction at each adjacent pair the only possible conflict left is
    first == last. If violated, either first or last must move.
    """
    n=node.shape[1]
    j=np.arange(n)
    a=node[0,:,None]+edges[0]
    a[j[~fits(0,1)],j[~fits(0,1)]]=np.inf
    if len(node)==2:
        q=a+node[1]
        return np.unravel_index(q.argmin(),q.shape) if np.isfinite(q.min()) else None
    b=edges[1]+node[2,None,:]
    bad=~fits(1,2)
    b[j[bad],j[bad]]=np.inf
    i=a.argmin(0)
    k=b.argmin(1)
    clash=(i==k) & ~np.where(i==j,fits(0,1,2)[j],fits(0,2)[i])
    if clash.any():
        t=j[clash]
        v=i[t]
        av=a[v,t].copy()
        bv=b[t,v].copy()
        a[v,t]=np.inf
        b[t,v]=np.inf
        ii=a[:,t].argmin(0)
        kk=b[t,:].argmin(1)
        use_i=a[ii,t]+bv<=av+b[t,kk]
        a[v,t]=av
        b[t,v]=bv
        # An alternative selected only because both prices were infinite
        # must remain infeasible even after restoring the two saved cells.
        i[t]=np.where(use_i,ii,v)
        k[t]=np.where(use_i,v,kk)
        node[1,t[i[t]==k[t]]]=np.inf
    score=a[i,j]+node[1]+b[j,k]
    h=score.argmin()
    if not np.isfinite(score[h]):return None
    return (int(i[h]),int(h),int(k[h]))


def paths(w,shared):
    """Six equal-probe candidates. Equal budgets and common deployment limits.

    In the separate estimate each service sees its own resource occupancy.
    In the shared estimate it also sees the other services using that exact
    processor, NIC or directed edge. The physical engine always sees all.
    """
    cpu=w['cpu']
    bw=w['bw']
    n=len(cpu)
    offset=w['offset']
    count=len(offset)-1
    rates=w['demand'].sum(0)
    times=w['work']/np.minimum(w['p'][:,None],cpu)
    work=w['work']/cpu
    routes=csr_matrix(w['routes'].reshape(n*n,-1),dtype=float)
    src,idx=routes.nonzero()
    inv=np.zeros(n*n)
    np.maximum.at(inv,src,1/bw[idx])
    inv=inv.reshape(n,n)
    prop=w['prop']
    req=np.stack((w['r'],w['s']),axis=1)
    cap=np.stack((w['ram'],w['ssd']))
    ingress=w['demand'].T/np.maximum(rates[:,None],1e-15)
    activity=rates*np.add.reduceat(times.min(1),offset[:-1])
    heavy=np.add.reduceat(req,offset[:-1],axis=0)/cap.mean(1)
    # Sweep provisioning pressure for future uncertainty, never scale real
    # traffic. Alternate largest demand and largest footprint first.
    candidates=[]
    for scale,order in [(s,k) for s in (1.,2.,4.) for k in (0,1)]:
        seq=np.argsort(-(activity if order==0 else heavy.max(1)))
        x=np.zeros_like(w['work'],np.int32)
        room=cap.copy()
        load=np.zeros((1 if shared else count,n))
        usage=np.zeros((len(load),len(bw)))
        slices=24
        for step in range(slices):
            for b in seq:
                l,h=offset[b:b+2]
                d=scale*rates[b]/slices
                j=0 if shared else b
                # Incremental compute cost grows smoothly as concurrency
                # approaches the supply of parallel execution. A score only.
                u=load[j]+d*.5*work[l:h]
                price=times[l:h]*(1+u**2+u**4)
                link=usage[j]
                # Sum of incremental waiting prices over all shared links.
                # Count uncontended serialization exactly once per transfer.
                wire=inv+(routes@((2*link+3*link**2)/bw)).reshape(n,n)
                price[0]+=ingress[b]@(prop+wire*w['inputs'][b])
                tx=[prop+w['data'][i]*wire for i in range(l,h-1)]
                extra=req[l:h,:,None]*(1-x[l:h,None,:])
                price[~(extra<=room+1e-10).all(1)]=np.inf
                def fits(*parts):
                    return (sum(extra[k] for k in parts)<=room+1e-10).all(0)
                path=best_path(price,tx,fits)
                if path is None:
                    raise ValueError("no feasible service path during diagnostic packing")
                for a,host in enumerate(path):
                    i=l+a
                    room[:,host]-=extra[a,:,host]
                    x[i,host]=1
                    load[j,host]+=d*work[i,host]
                    if a:
                        usage[j]+=d*w['data'][i-1]*w['routes'][path[a-1],host]/bw
                    else:
                        usage[j]+=d*w['inputs'][b]*(ingress[b]@w['routes'][:,host,:])/bw
        verify(w,x)
        candidates.append(x)
    return candidates
