"""Work envelopes for a frozen source distribution. No deployment labels."""
import numpy as np
from scipy.optimize import linprog
from .system197 import FIRST


def ledger(m, counts=None, up=None):
    c = {k:np.asarray(x) for k,x in m['catalogue'].items()}
    cpu = np.array(m['cpu'])
    idx = np.repeat(np.arange(8),np.diff(FIRST))
    n=m['n']
    rate=np.array(m['mean_rps']) if counts is None else np.array(counts)/(300*m['frames'])
    lam=rate[idx]
    host=np.array(m['size'])
    ram=np.array(m['ram_mib'])
    disk=np.array(m['disk_mib'])
    def budget(which, capacity):
        return c[which][:,None] <= capacity
    fits=budget('mem',ram)&budget('disk',disk)
    chain=np.asarray([fits[a:b].all(0) & (c['mem'][a:b].sum()<=ram) &
                      (c['disk'][a:b].sum()<=disk) for a,b in zip(FIRST,FIRST[1:])])
    def totals(t):
        return np.add.reduceat(t,FIRST[:-1])
    own=cpu/np.minimum(c['par'][:,None],host)
    def bound(mask):
        return totals(np.min(np.where(mask,own,np.inf),axis=1))
    low=bound(fits)
    grouped=bound(chain[idx])
    uplink=c['inputs']*8*(1/15-1/75)/np.log(5)
    external=float(rate@uplink/rate.sum()) if up is None else up/sum(counts)
    io=np.zeros(8)
    io[5]=float(c['tile'])/2000
    io[7]=float(c['archive'])/1200
    def ms(v):
        return float((external+rate@(v+io)/rate.sum())*1000)
    # Necessary *fluid* condition. Relax all joint placement, paths and
    # queueing. Allocate stage traffic fractionally among eligible hosts.
    ii,jj=np.where(fits)
    p=len(ii)
    eq=np.zeros((22,p+1))
    eq[ii,np.arange(p)]=1
    ub=np.zeros((2*n,p+1))
    ub[jj,np.arange(p)]=cpu[ii,jj]
    ub[:n,-1]=-np.array(m['average_cores'])
    ub[n+jj,np.arange(p)]=np.where(ii==7,1048576*384*4/1e6,0.)
    ub[n:,-1]=-51200
    sol=linprog(np.eye(1,p+1,p).ravel(),A_ub=ub,b_ub=np.zeros(2*n),A_eq=eq,b_eq=lam,method='highs')
    assert sol.success
    return dict(n=n,rps=rate.sum(),lambda_b=rate.tolist(),lower_ms=ms(low),
                chain_lower_ms=ms(grouped),upload_ms=external*1000,
                chain_rams=np.round(totals(c['mem']),1).tolist(),
                chain_disks=np.round(totals(c['disk']),1).tolist(),
                host_count=chain.sum(1).tolist(),fit_count=fits.sum(1).tolist(),
                optimistic_core_s_s=float(lam@np.min(np.where(fits,cpu,np.inf),axis=1)),
                available_core_s_s=sum(m['average_cores']),
                isolated_ms=(1000*low).tolist(),fluid_peak_lower=sol.fun,
                offered_vector_GBs=lam[7]*1048576*384*4/1e9,
                offered_tile_MBps=rate[5]*float(c['tile']),archive_MBps=rate[7]*float(c['archive']),
                intermediate_MBps=(rate*totals(c['out']*~np.isin(np.arange(22),np.array(FIRST[1:])-1))).tolist(),
                ram_total=float(c['mem'].sum()),disk_total=float(c['disk'].sum()))
