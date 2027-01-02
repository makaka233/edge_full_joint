"""Independent whole and split comparators. No training answers or future observations."""
import numpy as np
from scipy.optimize import linear_sum_assignment
from simulation.world221 import groups
from simulation.env221 import check


def witness(w):
    """Recover a feasible flow packing from observable subscription and equipment data."""
    n,s=w.n,w.s
    kr=w.ref.sum()
    peak=.01+.0001*(s-8)
    # Procurement used reference units before the independent calibration.
    # A common multiplier for all R services cancels in the within-class split.
    demand=w.pop*(10+16*w.z)*w.m*peak
    for nr in dict.fromkeys([n//2+(n%2)*int(2*kr>s),n//2+(n%2)*int(2*kr>=s)]):
        slots=[]
        flow=np.zeros((s,n))
        for ref in [0,1]:
            parts=[z for z in groups(n,s,kr,nr) if z[0]==ref]
            d=parts[1][2] if len(parts)>1 else 0
            cap=170 if not d else np.floor(np.minimum(170,90+102.5*np.arange(d)/d).mean())
            budget={}
            for _,big,count,m,disk in parts:
                for f in 90+102.5*np.arange(count)/count:
                    budget[len(slots)]=.71*min(f,170 if big else cap)
                    slots.append((m,disk,f))
            tasks={i:demand[i] for i in np.flatnonzero(w.ref==ref)}
            if sum(tasks.values())>sum(budget.values())+1e-8:
                raise ArithmeticError('procurement inequality')
            if not d:
                for j,c in budget.items():
                    if not tasks:break
                    i=max(tasks,key=tasks.get)
                    flow[i,j]=min(tasks[i],c)
                    tasks[i]-=flow[i,j]
                    if tasks[i]<1e-9:del tasks[i]
                if tasks:raise ArithmeticError('single slot coverage')
            else:
                ratio=sum(tasks.values())/sum(budget.values())
                budget={j:c*ratio for j,c in budget.items()}
                for j in list(budget)[:-d]:
                    c=budget.pop(j)
                    i=max(tasks,key=tasks.get)
                    if tasks[i]<c-1e-8:raise ArithmeticError('packing')
                    flow[i,j]=c
                    tasks[i]=max(0,tasks[i]-c)
                while budget:
                    i=min(tasks,key=tasks.get)
                    p=tasks.pop(i)
                    j=min((j for j in budget if budget[j]>=p-1e-8),key=budget.get)
                    c=budget.pop(j)
                    b=max(tasks,key=tasks.get)
                    flow[i,j]=min(p,c)
                    flow[b,j]=max(0,c-p)
                    tasks[b]=max(0,tasks[b]-flow[b,j])
        slots=np.array(slots)
        floor=slots[:,2]
        if getattr(w,'variant',None) in ('field','reference'):
            floor=np.interp((floor-90)/102.5,np.linspace(0,1,8),
                            [62.4,98.,98.6,103.3,158.,158.6,190.2,192.5])
        ok=(w.stock[None,:,:]>=slots[:,None,:2]).all(2)&(w.rated[None,:]>=floor[:,None])
        mb=(flow.T@(w.base*.000768/w.work))
        cost=flow.sum(0)[:,None]*1000/(.9*w.rated)+8*mb[:,None]*np.maximum(.4,1/w.nic)/.752
        ix,j=linear_sum_assignment(np.where(ok,cost,1e15))
        if not ok[ix,j].all():continue
        f=flow[:,np.argsort(j)]
        assert np.allclose(f.sum(1),demand)
        if not hasattr(w,'variant'):
            assert np.all(f.sum(0)<=.71*w.rated+1e-8)
        x=(f[w.stage]>1e-10).astype(np.int8)
        f[f<=1e-10]=0
        check(w,x,True)
        return x,f/f.sum(1)[:,None]
    raise ArithmeticError('no feasible hardware matching')


def expand(w,x,whole=True,kind='balance',pinned=None,weights=None):
    """Fill genuine residual capacities, reprice marginal benefits at each step."""
    x=x.copy()
    left=check(w,x,whole,pinned)
    occ=(x>0) if pinned is None else ((x>0)|(pinned>0))
    blocks=w.off[:-1] if whole else np.arange(w.k)
    size=np.add.reduceat(w.size,blocks)
    svc=w.stage[blocks]
    act=x[blocks].copy()
    costs=w.size[:,None,:]*(~occ)[:,:,None]
    add=np.add.reduceat(costs,blocks,axis=0)
    dem=w.pop*w.work*w.m*w.rate
    need=dem[svc]*(1 if whole else w.spec[:,0])
    if weights is not None:need=need*weights
    net=w.ap_share.T@(1/w.port[w.n:])/w.pop[:,None]
    quality=w.rated/140
    price=(size[:,0]/2**30/16+size[:,1]/1e9/128)
    nn=np.arange(w.n)
    for iteration in range(w.k*w.n):
        valid=(act==0)&(add[:,:,0]<=left[:,0])&(add[:,:,1]<=left[:,1])
        if not valid.any():break
        count=act.sum(1)[:,None]
        supply=act@quality
        load=(act.T@(need/supply))/126
        score=(need/(supply*(supply+1)))[:,None]*quality/(.35+load)
        if kind=='pop':score=w.pop[svc,None]/count/(1+load)
        elif kind=='fast':score=quality[None,:]**3*need[:,None]/count
        elif kind=='spread':score=1/count/(1+act.sum(0))
        elif kind=='stripe':score=1/count/(1+(nn[None,:]-blocks[:,None])%w.n)
        elif kind=='fit':score=need[:,None]*quality**2/count**2/(.5+load)
        elif kind=='network':score=score/(.05+net[svc])
        elif kind=='joint':score=score/np.sqrt(price[:,None]*(.1+net[svc]))
        if not whole and kind in ('cut','cutbalance','network','joint'):
            gain=np.ones_like(score)
            same=svc[1:]==svc[:-1]
            links=w.spec[:-1,1,None]/12*same[:,None]
            gain[1:]+=links*act[:-1]
            gain[:-1]+=links*act[1:]
            score*=gain**(4 if kind=='cut' else 1.4)
        i,j=np.unravel_index(np.argmax(np.where(valid,score,-1)),valid.shape)
        left[j]-=add[i,j];act[i,j]=1
    y=act[w.stage] if whole else act
    check(w,y,whole,pinned)
    return y
