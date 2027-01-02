"""Online generator. RAM and persistent capacity in bytes, work in reference units."""
from types import SimpleNamespace
from math import comb, ceil
import numpy as np
from scipy.special import ndtr, ndtri, expit, softmax
from scipy.spatial.distance import cdist
from scipy.sparse.csgraph import minimum_spanning_tree, maximum_flow
from scipy.sparse import csr_matrix
from scipy.optimize import linprog
from scipy import sparse


SEMANTICS=('dense boundary keypoint regression count separation completion registration '
           'anomaly relations rank prototype duplicate correspondence constrained '
           'difference fusion vote shift calibration').split()


def choose(r, sequence, weights):
    w=np.asarray(weights,dtype=float)
    return int(r.choice(list(sequence),p=w/w.sum()))


def fold(x):
    return 1-abs(x%2-1)


def fleet(r,w):
    n,g=w.n,w.g
    names=np.arange(n)
    attraction=r.normal(size=g)
    w.build=.35*attraction+np.sqrt(.8775)*r.normal(size=g)
    w.center=r.random((g,2))
    w.ng=r.permutation(np.repeat(np.arange(g),1+r.multinomial(n-g,softmax(.45*attraction))))
    w.node=fold(w.center[w.ng]+r.normal(0,.045,(n,2)))
    w.popnode=r.integers(276,321,n)
    w.m=int(w.popnode.sum())
    w.ug=np.repeat(w.ng,w.popnode)
    w.user=fold(w.center[w.ug]+r.normal(0,.08,(w.m,2)))
    build=w.build[w.ng]
    z,rm,rd,rc=r.normal(size=(4,n))
    x=.35*build+np.sqrt(.8775)*z
    # Installed base, with more memory/storage options in larger markets.
    # Both compute and sustained byte throughput are properties of one device.
    w.rated=106+150*ndtr(x)**1.65
    mr=ndtr(.45*x+np.sqrt(.7975)*rm)
    dr=ndtr(.35*x+.4*rm+np.sqrt(.7175)*rd)
    ram=np.searchsorted([.35,.55,.77,.92,.985],mr)
    disk=np.searchsorted([.35,.64,.89,.98],dr)
    # Reference-data equipped hosts and the fleet's expansion configurations.
    order=np.argsort(-(.35*x+.30*build+.80*rm+.55*rd))
    for ref,idx,k in [(True,order[:w.h],w.kr),(False,order[w.h:],w.scope-w.kr)]:
        idx=idx[np.argsort(-(.65*x[idx]+.55*rm[idx]+.35*rd[idx]))]
        more=idx[:k-1]
        ram[idx]=np.maximum(ram[idx],3 if ref else 0)
        ram[more]=np.maximum(ram[more],5 if ref else 2)
        disk[idx]=np.maximum(disk[idx],2 if ref else 0)
        if ref:disk[more]=np.maximum(disk[more],3)
    # A brownfield fleet equips the planned market with capacity for single
    # reference collections. Additional configurations follow installed options.
    if w.installed:
        ram=np.searchsorted([.48,.67,.86,.96,.995],mr)
        disk=np.searchsorted([.50,.82,.96,.995],dr)
        for indexed,idx,k in [(True,order[:w.h],w.kr),(False,order[w.h:],w.scope-w.kr)]:
            idx=idx[np.argsort(-(.65*x[idx]+.55*rm[idx]+.35*rd[idx]))]
            primary=idx[:k]
            ram[idx]=np.maximum(ram[idx],(3 if w.installed=='coverage' else 2) if indexed else 0)
            ram[primary]=np.maximum(ram[primary],4 if indexed else (2 if w.installed=='coverage' else 1))
            disk[idx]=np.maximum(disk[idx],(2 if w.installed=='coverage' else 1) if indexed else 0)
            if indexed:disk[primary]=np.maximum(disk[primary],2)
    ram[order[-1]]=0
    w.capacity=np.column_stack((np.array([8,12,16,24,32,48])[ram]*2**30,
                                np.array([64,128,256,512,1024])[disk]*10**9))
    bus=np.where(ram>=4,204.8,np.where(ram<=1,51.2,102.4))
    w.gb_s=bus*(.65+.2*ndtr(.5*x+np.sqrt(.75)*rd))
    w.nic=np.array([1.,2.5,5,10])[np.searchsorted([.50,.84,.96],
        ndtr(.35*x+.25*rm+np.sqrt(.815)*rc))]


def access(r,pts):
    m=len(pts)
    count=ceil(m/r.integers(180,301))
    pos=[r.integers(m)]
    dist=np.full(m,np.inf)
    while len(pos)<count:
        dist=np.minimum(dist,np.square(pts-pts[pos[-1]]).sum(1))
        pos.append(dist.argmax())
    cost=cdist(pts,pts[pos])
    best=cost.argmin(1)
    if np.bincount(best).max()<=300:
        return best,count
    # Integral transportation polytope. Freeze nearest assignments only if all fit.
    eq=sparse.kron(sparse.eye(m),np.ones((1,count)),format='csr')
    ub=sparse.kron(np.ones((1,m)),sparse.eye(count),format='csr')
    opt=linprog(cost.ravel(),A_ub=ub,b_ub=np.full(count,300),A_eq=eq,b_eq=np.ones(m),
                method='highs-ds')
    if not opt.success or abs(opt.x-np.rint(opt.x)).max()>1e-7:
        raise RuntimeError(opt.message)
    return opt.x.reshape(m,count).argmax(1),count


def topology(r,w):
    n,g=w.n,w.g
    w.ap=np.zeros(w.m,int)
    ag=[]; devices=[]
    home=np.repeat(np.arange(n),w.popnode)
    for reg in range(g):
        loc=np.flatnonzero(w.ng==reg)
        loc=loc[np.lexsort(w.node[loc].T[::-1])]
        for start in range(0,len(loc),16):
            idx=loc[start:start+16]
            people=np.flatnonzero(np.isin(home,idx))
            ix,num=access(r,w.user[people])
            w.ap[people]=len(ag)+ix
            devices.append((reg,np.r_[idx,n+len(ag)+np.arange(num)]))
            ag.extend([reg]*num)
    w.ag=np.array(ag)
    w.na=len(ag)
    w.ap_count=np.bincount(w.ap,minlength=w.na)
    assert w.ap_count.max()<=300
    w.radio=.55*r.normal(size=w.na)[w.ap]+.50*r.normal(size=w.m)
    apnic=np.where((w.ap_count>240)|(ndtr(w.build[w.ag])>.8),5.,2.5)
    ports=np.r_[w.nic,apnic]
    hub=n+w.na+np.arange(g)
    owner=list(np.r_[w.ng,ag,np.arange(g)])
    totals=np.zeros(g)
    links=[]
    def link(i,j,c):
        links.extend([(i,j,c),(j,i,c)])
    for reg,group in devices:
        sw=len(owner)
        owner.append(reg)
        for i in group:
            link(i,sw,ports[i])
        uplink=max((group<n).sum(),ports[group].sum()/(4+4*(1-ndtr(w.build[reg]))))
        c=[1,2.5,5,10,25,40,100][np.searchsorted([1,2.5,5,10,25,40,100],uplink)]
        link(sw,hub[reg],c)
        totals[reg]+=c
    dist=cdist(w.center,w.center)
    cost=np.triu(dist*r.uniform(.85,1.15,(g,g)),1)
    tree=minimum_spanning_tree(cost+cost.T).toarray()
    for i in range(g):
        for j in range(i):
            if tree[i,j] or tree[j,i] or r.random()<.65*np.exp(-dist[i,j]/.38):
                link(hub[i],hub[j],next(v for v in (2.5,5,10,25,40,100,400) if v>=max(totals[i],totals[j])/2))
    w.links=np.array(links)
    w.edges=np.array([(owner[i],owner[j],c) for i,j,c in links])
    # Lexicographic Dijkstra, integer ticks for all reciprocal nominal rates.
    import heapq
    adj=[[] for _ in owner]
    for e,(i,j,c) in enumerate(links):
        adj[i].append((j,e,round(100/c),cost[min(owner[i],owner[j]),max(owner[i],owner[j])],r.random()))
    w.paths=[]
    for src in range(n+w.na):
        heap=[(0,0.,0.,src,[])]
        paths={}
        while heap and len(paths)<len(owner):
            tick,wire,tie,i,path=heapq.heappop(heap)
            if i in paths:continue
            paths[i]=path
            for j,e,t,d,z in adj[i]:
                if j not in paths:
                    heapq.heappush(heap,(tick+t,wire+d,tie+z,j,path+[e]))
        w.paths.extend(paths[j] for j in range(n))
    w.serial_paths=np.fromiter((i for path in w.paths for i in (len(path),*path)),float)
    w.port=np.array([min((links[e][2] for e in path),default=np.inf)
                     for path in w.paths]).reshape(-1,n)

def table(weights,rows,cols):
    """Biproportional fitting followed by integral bipartite residual flow."""
    a=weights.copy()
    for _ in range(500):
        a*=np.divide(rows,a.sum(1),out=np.zeros(len(rows)),where=rows>0)[:,None]
        a*=cols/a.sum(0)
        if np.max(abs(a.sum(1)-rows))<1.e-8:break
    else:raise ArithmeticError('IPF')
    base=np.floor(a).astype(int)
    g,s=base.shape
    flow=np.zeros((g+s+2,g+s+2),np.int32)
    flow[0,1:g+1]=rows-base.sum(1)
    flow[1:g+1,g+1:-1]=(a>base)
    flow[g+1:-1,-1]=cols-base.sum(0)
    res=maximum_flow(csr_matrix(flow),0,g+s+1)
    counts=base+res.flow.toarray()[1:g+1,g+1:-1]
    assert np.array_equal(counts.sum(1),rows) and np.array_equal(counts.sum(0),cols)
    return counts


def subscriptions(r,w):
    m,s=w.m,w.s
    groups=w.groups=ceil(m/(r.integers(300,601) if w.installed else r.integers(100,241)))
    cent=w.user[r.choice(m,groups,False)]
    scores=-.5*(cdist(w.user,cent)/r.uniform(.08,.22,groups))**2
    w.group=(scores+r.gumbel(size=scores.shape)).argmax(1)
    counts=np.bincount(w.group,minlength=groups)
    inds=w.group.argsort()
    p=w.popnode/w.m
    centers=w.node[r.choice(w.n,(2,s),p=p)]
    scale=r.uniform(.08,.28,s)
    region=.08+np.exp(-.5*(cdist(cent,centers[0])/scale)**2)
    region+=r.uniform(.2,.8,s)*np.exp(-.5*(cdist(cent,centers[1])/scale)**2)
    region*=np.exp(.65*r.normal(size=(groups,s)))
    rates=w.rates=.0126+.0009*(s-8)/12+.0005*r.random(m)
    w.rate=rates.mean()
    sector=.85*r.normal(size=groups)[w.group]+.75*r.normal(size=m)
    lo,hi=-40.,40.
    for _ in range(55):
        mid=(lo+hi)/2
        if (rates*expit(mid+sector)).sum()<w.p*rates.sum():lo=mid
        else:hi=mid
    q=expit(mid+sector)
    sub=np.zeros((m,4),int)
    shares=np.zeros_like(sub,float)
    for h,mask,total in [(0,w.ref,q),(2,~w.ref,1-q)]:
        ids=np.flatnonzero(mask)
        power=r.permutation(np.arange(1,len(ids)+1))**(-r.uniform(.65,1.10))
        theta=r.uniform(.25,.55)
        frac=(1-theta)/len(ids)+theta*power/power.sum()
        target=np.floor(frac*m).astype(int)
        target[np.argsort(target-frac*m)[:m-target.sum()]]+=1
        prob=region[:,ids]*frac
        cnt=table(prob,counts,target)
        labels=np.repeat(np.tile(ids,groups),cnt.ravel())
        shuf=np.argsort(w.group[inds]+r.random(m))
        sub[inds[shuf],h]=labels
        alt=np.log(prob[w.group])+r.gumbel(size=(m,len(ids)))
        alt[ids[None,:]==sub[:,h,None]]=-np.inf
        sub[:,h+1]=ids[alt.argmax(1)]
        first=np.where(r.random(m)<.5,r.uniform(.55,.80,m),1.)
        shares[:,h]=total*first
        shares[:,h+1]=total*(1-first)
    types=w.types=r.integers(3,7,s)
    weights=(.5*r.standard_normal((s,6))[sub]+
             .85*r.standard_normal((groups,s,6))[w.group[:,None],sub]+
             .65*r.standard_normal((w.na,s,6))[w.ap[:,None],sub])
    weights[np.arange(6)>=types[sub,None]]= -np.inf
    probs=softmax(weights,axis=2)
    w.sub,w.shares=sub,shares
    w.mass=np.bincount(sub.ravel(),weights=shares.ravel(),minlength=s)
    cdf=shares.cumsum(1);cdf[:,-1]=1
    ctype=probs.cumsum(2)
    ctype[np.arange(6)>=types[sub,None]-1]=1.
    w.members=np.column_stack((w.ug,w.ap,w.radio,w.group,rates/.014,
                              np.concatenate((sub[:,:,None],cdf[:,:,None],ctype),2).reshape(m,-1)))
    calls=rates[:,None,None]*shares[:,:,None]*probs
    w.ap_calls=np.zeros((w.na,s,6))
    w.group_calls=np.zeros((groups,s,6))
    np.add.at(w.ap_calls,(w.ap[:,None],sub),calls)
    np.add.at(w.group_calls,(w.group[:,None],sub),calls)
    w.logits=(.65*r.normal(size=(1,s,6))+.65*r.normal(size=(groups,s,1))
              +.55*r.normal(size=(groups,s,6)))
    size=groups+w.g
    w.recent=size*60+w.na*s*6
    w.intervals=np.concatenate([r.uniform(8,36,w.g*s)*3600,
       r.uniform(6,24,w.na*s*6)*3600,r.uniform(120,600,size),
       r.uniform(8,36,size)*3600,r.uniform(8,36,groups*s)*3600])


def catalogue(r,w):
    s=w.s
    z=r.normal(size=s)
    w.blocks=4352+np.rint(1536*ndtr(.5*z+.4*r.normal(size=(w.g,1))
                   +np.sqrt(.59)*r.normal(size=(w.g,s)))).astype(int)
    w.dens=.00385+.00150*ndtr(.45*z[:,None]+np.sqrt(.7975)*r.normal(size=(s,6)))
    weights=np.rint(1e9*np.where(w.ref,4.0+3.5*ndtr(z),1.8+1.65*ndtr(z))).astype(np.int64)
    library=r.integers(24_000_000,46_000_001,size=s)
    records=r.integers(14000,54001,size=s)*w.mass
    items=np.rint(24e6+8e6*ndtr(.4*z+np.sqrt(.84)*r.normal(size=s)))
    items+=np.rint(-library*np.expm1(np.rint(records)*np.log1p(-1/library)))
    items=w.items=(items*w.ref).astype(np.int64)
    dim=r.choice([768,1024,1280],s)
    off=[0]; profile=[];sizes=[];ops=[];traffic=[]
    for b,t in enumerate(w.kind):
        chance=([.85,.35,.65] if t in [1,2,8,13,15] else
                [.45,.85,.25] if t in [4,5,9,10,16,17,18] else [.55,.55,.45])
        kinds=np.r_[0,1+np.flatnonzero(r.random(3)<chance),4]
        h=len(kinds)
        ops.extend([['encode','local','context','refine',SEMANTICS[t]][i] for i in kinds])
        off.append(off[-1]+h)
        zz=r.normal(size=h)
        part=np.array([.9,.9,1.25,1.1,1])[kinds]*np.exp(.40*zz)
        pars=np.floor(weights[b]*part/part.sum()).astype(np.int64)
        pars[-1]+=weights[b]-pars.sum()
        index=np.zeros(h,np.int64)
        if h>2 and t in [13,14,16,17]:index[-2]=round(items[b]*r.uniform(.35,.65))
        index[-1]=items[b]-index[-2]
        resident=.16+.14*ndtr(.50*zz+np.sqrt(.75)*r.normal(size=h))
        traffic.extend(2*pars/1.e9)
        ram=2*pars+104*index+np.ceil(resident*2**30).astype(np.int64)
        sizes.extend(np.c_[ram,2*pars+(104+2*dim[b])*index])
        a=r.normal(size=(h,6))
        frac=softmax(np.log(pars[:,None])+.65*a,axis=0)
        keep=.50+.50*ndtr(.6*a+.8*r.normal(size=(h,6)))
        width=np.array([512,768,1024])[(ndtr(zz)*3).astype(int)]
        width*=1+(r.random(h)<.55+.30*ndtr(z[b]))
        width[-1]=0
        profile.extend(np.stack([frac,keep,np.broadcast_to(width[:,None],(h,6))],2))
    w.off=np.array(off);w.k=off[-1]
    w.operations=ops;w.size=np.array(sizes)
    w.profile=np.array(profile)
    w.stage=np.repeat(np.arange(s),np.diff(w.off))
    w.calls=w.ap_calls.sum((0,2))
    w.pop=w.calls/w.calls.sum()
    units=w.ap_calls*w.blocks[w.ag,:,None]
    w.base=units.sum((0,2))/w.calls
    mass=(units*w.dens).sum(0)
    w.work=mass.sum(1)/w.calls
    w.demand=(w.profile[:,:,0]*mass[w.stage]).sum(1)
    # Bytes per reference unit at nominal content size, not a second resource queue.
    w.model_gb=np.array(traffic)
    t=w.stage
    arithmetic=w.dens[t]*w.base[t,None]*w.profile[:,:,0]
    w.slow=np.maximum(1.,(w.model_gb[:,None]/arithmetic)[:,:,None]*
                      (w.rated/w.gb_s)[None,None,:])
    w.stage_cost=np.einsum('ik,ikj->ij',w.profile[:,:,0]*mass[t],w.slow)
    w.service_cost=np.add.reduceat(w.stage_cost,w.off[:-1],axis=0)
    w.out_mb=(w.profile[:,:,1]*w.profile[:,:,2]*units.sum(0)[w.stage]).sum(1)/1e6/w.calls[w.stage]
    w.spec=np.c_[w.demand/(w.work*w.calls)[w.stage],w.out_mb,w.size]
    assert np.isclose(w.calls.sum(),w.rates.sum()) and (w.calls>0).all()


def weight(k,s):
    return comb(20-s,k-s)*(1/3)**(k-s)*(2/3)**(20-k) if k>=s else 0


def generate(seed,n=None,s=None,*,catalog_seed=None,installed=False):
    """Fixed n,s invokes the same conditional law as natural draws, for diagnostics."""
    a,b,c=np.random.SeedSequence(seed).spawn(3)
    r=np.random.default_rng(a)
    n=int(n) if n is not None else int(r.integers(20,51))
    if not (20<=n<=50 and (s is None or 8<=s<=20)):raise ValueError('scale')
    options=range(8,21)
    scope=choose(r,options,[sum(weight(k,i) for i in options) if s is None else weight(k,s) for k in options])
    krange=range(max(2,scope-10),min(10,scope-2)+1)
    kr=choose(r,krange,[comb(10,i)*comb(10,scope-i) for i in krange])
    h=int(r.integers(max(kr,ceil(.38*n)),min(n-scope+kr,int(.62*n))+1))
    g=int(r.integers(ceil(n/4),n//2+1))
    w=SimpleNamespace(n=n,scope=scope,kr=kr,h=h,g=g,seed=seed,installed=installed)
    fleet(r,w)
    topology(np.random.default_rng(b),w)
    r=np.random.default_rng(c if catalog_seed is None else catalog_seed)
    w.p=(h+r.uniform(-.06,.06)*min(h,n-h))/n
    s=w.s=int(s) if s is not None else choose(r,options,[weight(scope,i) for i in options])
    interval=range(max(2,s-scope+kr),min(kr,s-2)+1)
    nr=choose(r,interval,[comb(s,i)*w.p**i*(1-w.p)**(s-i) for i in interval])
    w.kind=r.permutation(np.r_[r.choice(10,s-nr,False),10+r.choice(10,nr,False)])
    w.contract=[SEMANTICS[i] for i in w.kind];w.ref=w.kind>=10
    subscriptions(r,w)
    catalogue(r,w)
    return w
