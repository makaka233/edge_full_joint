"""Joint capacity audit. Flow relaxations never provide a deployment to a policy."""
import sys,json
from scipy.optimize import linprog
from scipy.sparse import coo_matrix
import numpy as np
from simulation.build206 import ROOT
from simulation.world206 import generate
from simulation.control206 import layout,observe
from training.physical203 import revision,save

def peak(mask,tau,rate):
    # Minimum possible maximum CPU load over fractional assignment,
    # ignoring all network and start-time constraints, for fixed sites.
    if not mask.any(1).all():return None
    m,n=mask.shape
    i,j=np.nonzero(mask)
    v=np.arange(len(i))
    cap=coo_matrix((np.r_[tau[i,j],-np.ones(n)],(np.r_[j,np.arange(n)],
                   np.r_[v,np.full(n,len(i))])),shape=(n,len(i)+1))
    serve=coo_matrix((np.ones(len(i)),(i,v)),shape=(m,len(i)+1))
    s=linprog(np.r_[np.zeros(len(i)),1],A_ub=cap,b_ub=np.zeros(n),
              A_eq=serve,b_eq=rate,method='highs')
    if not s.success:raise ArithmeticError(s.message)
    return float(s.fun)

def inventory(seed):
    w=generate(seed)
    o=observe(w,0)
    off=w['offset'][:-1]
    chain=lambda z:np.add.reduceat(z,off,axis=0)
    M,S=w['ram'],w['ssd']
    sizes=w['scale'][:16]
    demand=w['demand'][:16]
    f=(sizes*demand).sum(1).mean(0)
    a=w['cpu'][:48].mean(0)
    t=w['work']/a
    R=chain(w['r'])
    V=chain(w['s'])
    full=(R[:,None]<=M)&(V[:,None]<=S)
    allowed=(w['r'][:,None]<=M)&(w['s'][:,None]<=S)
    single=np.logical_and.reduceat(allowed,off,axis=0)
    cut=np.array([l+np.argmin(w['data'][l:u-1]) for l,u in zip(off,w['offset'][1:])])
    split=np.sort(np.r_[off,cut+1])
    lt=np.add.reduceat(t,split,axis=0)
    frac=np.median(lt[::2],axis=1)/np.median(chain(t),axis=1)
    fastest=(w['work']/w['cpu'][:48,None,:]).argmin(2)
    hz=demand.sum()/len(demand)
    x=dict(seed=seed,n=len(M),users=int(w['users'].sum()),b=len(R),stages=len(w['r']),
           units=len(M)*len(w['r']),hz=hz,ram_catalog=M.sum()/R.sum(),ssd_catalog=S.sum()/V.sum(),
           fits=int(full.sum()),pairs=int(full.size),split_only=int((single&~full).sum()),
           no_service=int((~full.any(0)).sum()),whole_sites=full.sum(1).tolist(),
           ram=R.tolist(),ssd=V.tolist(),demand=f.tolist(),
           potential_peak=peak(full,chain(t),f),stage_peak=peak(allowed,t,f[w['biz']]),
           share_same=float((fastest==fastest[:,:1]).all(1).mean()),
           fastest_per_stage=int(len(set(w['work'].argmin(1)))),
           common_min_cut=float(f@w['data'][cut])/hz,
           cut_balanced=f@((frac>=.3)&(frac<=.7))/f.sum(),
           logical=f@chain(w['data'])/hz,
           ingress=f@w['inputs']/hz,
           host_work=f@np.median(chain(w['work']),axis=1),supply=float(a.sum()),
           extra={})
    for name in ['whole','balance','cutbalance','alternate','cut']:
        y=layout(o,name,seed*100,protect=name=='whole')
        if y is None:
            x['extra'][name]=None
            continue
        united=np.logical_and.reduceat(y,off,axis=0)
        x['extra'][name]=dict(
            peak=peak(united,chain(t),f) if name=='whole' else peak(y,t,f[w['biz']]),
            co_peak=peak(united,chain(t),f),co4=f@(united.sum(1)>=4)/f.sum(),
            co1=f@united.any(1)/f.sum(),meanrep=f[w['biz']]@y.sum(1)/f[w['biz']].sum(),
            ram=w['r']@y.sum(1)/M.sum(),ssd=w['s']@y.sum(1)/S.sum())
    return x

def run(label):
    from training.physical206 import DEV,HOLD
    dest=ROOT/(label+'_supply')
    dest.mkdir()
    results=[inventory(s) for s in DEV+HOLD]
    for x in results:
        pick=lambda n:round(x['extra'][n]['peak'],2) if x['extra'][n] else None
        print(x['seed'],*[round(x[k],2) if x[k] is not None else None for k in
                ['ram_catalog','potential_peak','stage_peak','common_min_cut','share_same']],
                pick('whole'),pick('cutbalance'),round(x['extra']['cutbalance']['co4'],2))
    save(dest/'supply.json',dict(sha=revision(),rows=results))

if __name__=='__main__':run(sys.argv[1])
