"""Offline universal bound without stability or zero-backlog assumptions."""
import argparse
import numpy as np
import scipy.sparse as sp
from scipy.optimize import linprog
from simulation.system197 import ROOT,FIRST
from training.audit197 import read
from training.run197 import save

def lower(m,r,chain=False,tail=30.):
    # Count only stages entirely finished by H+tail in the assignment.
    # A request with any late stage has residence >= tail. Allocate at most
    # that much over ALL its stages plus known access and relaxed I/O.
    c={k:np.asarray(v) for k,v in m['catalogue'].items()}
    b=np.repeat(np.arange(8),np.diff(FIRST))
    d=np.array(r['counts'])
    h=300*m['frames']
    host=np.array(m['size'])
    cpu=np.array(m['cpu'])
    n=m['n']
    io=np.zeros(8)
    io[5]=float(c['tile'])/2000
    io[7]=float(c['archive'])/1200
    own=cpu/np.minimum(host,c['par'][:,None])
    allowance=(tail-8*c['inputs']/15-io)/np.diff(FIRST)
    assert np.all(own<=allowance[b,None])
    budget=np.array([m['ram_mib'],m['disk_mib']])
    req=np.stack([c['mem'],c['disk']])
    if chain:
        eligible=np.logical_and.reduce([np.add.reduceat(v,FIRST[:-1])[b,None]<=a for a,v in zip(budget,req)])
    else:
        eligible=np.logical_and.reduce([v[:,None]<=a for a,v in zip(budget,req)])
    i,j=np.where(eligible); z=np.arange(len(j))
    def matrix(val,rows,num):
        return sp.csr_matrix((val,(rows,z)),shape=(num,len(j)))
    work=cpu[i,j]
    used=matrix(work,j,n)
    flow=matrix(np.ones(len(i)),i,22)
    # If X_ij(t) is resident, its instantaneous CPU allocation is <= host.
    # The one exception with a tighter physical cap is the exact full scan.
    cap=np.minimum(host[j],np.where(i==7,51200*work/(1048576*384*4/1.e6),np.inf))
    mem_time=matrix(work/cap*req[0,i],j,n)
    disk_time=matrix(work/cap*req[1,i],j,n)
    workspace=matrix(own[i,j]*c['scratch'][i],j,n)
    bus=matrix(np.where(i==7,1048576*384*4/1.e6,0),j,n)
    aub=sp.vstack([used,mem_time,disk_time,workspace,bus],format='csr')
    bub=np.r_[np.array(m['average_cores'])*h+tail*host,budget.ravel()*(h+tail),
              np.full(n,2048*(h+tail)),np.full(n,51200*(h+tail))]
    aub=sp.hstack([aub,sp.csr_matrix((5*n,22))])
    aeq=sp.hstack([flow,sp.eye(22)])
    cost=np.r_[own[i,j],allowance[b]]
    sol=linprog(cost,A_ub=aub,b_ub=bub,A_eq=aeq,b_eq=d[b],method='highs')
    assert sol.success
    # Repair roundoff in dual inequalities only, never change an action.
    p=np.minimum(sol.ineqlin.marginals,0)
    q=sol.eqlin.marginals.copy()
    q-=np.max(np.maximum(aub.T@p+aeq.T@q-cost,0))+1e-10
    assert np.max(aub.T@p+aeq.T@q-cost)<=0
    base=r['up']+io@d
    return dict(ms=1000*(base+p@bub+q@d[b])/r['N'],
                dual_bound_gap_ms=1000*(sol.fun-p@bub-q@d[b])/r['N'],
                later_relaxed=sol.x[-22:].sum(),tail=tail)
if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('folder')
    args=parser.parse_args()
    root=ROOT/args.folder
    out={}
    for s in [197001,*range(197100,197108),197120]:
        m=read(root/f'{s}.meta')
        r=read(next(root.glob(f'{s}_*.json')))
        d={k:lower(m,r,k=="chain") for k in ('free','chain')}
        for f in root.glob(f'{s}_*.json'):
            v=read(f)
            assert v['ms']>=d['chain' if v['mode']=='chain' else 'free']['ms']-1.e-6
        print(s,round(d['free']['ms'],3),round(d['chain']['ms'],3))
        out[s]=dict(**d,N=r['N'])
    save(root/'limits.json',out)
