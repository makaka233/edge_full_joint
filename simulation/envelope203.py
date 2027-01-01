"""Offline certificates for P203-15. No computed value enters deployment."""
import hashlib
import json
import numpy as np
from scipy.sparse import csr_matrix
from scipy.optimize import linprog
from training.physical203 import ROOT, KEYS, make, summary, save
from simulation.control203 import verify

SEEDS=tuple(range(2034401,2034409))+tuple(range(2034501,2034509))
ARMS=('whole_service','easy','layers','routed','pooled','separate')


def marks(seed, w, stats, observed):
    """Reconstruct only the independent external tape, not event processing.

    SplitMix64 consumption: one interval, slot, size, three pairs of work
    and output marks, and two upload draws. The overshoot still consumes
    one interval per 900 s. Compare with archived physical sufficient stats.
    """
    u64=np.uint64
    inc=u64(0x9e3779b97f4a7c15)
    def tape(first,batch):
        x=np.arange(first,first+11*batch,dtype=u64)
        x*=inc
        x+=u64(seed*29+17)
        x^=x>>30
        x*=u64(0xbf58476d1ce4e5b9)
        x^=x>>27
        x*=u64(0x94d049bb133111eb)
        x^=x>>31
        return ((x.reshape(batch,11)>>12)+.5)*2.**-52
    offset=w['offset']
    groups=len(offset)-1
    stages=np.diff(offset)
    floor=w['work'].min(1)/w['p']
    seen=np.zeros_like(observed)
    audit=np.zeros((groups,4))
    weights=[np.zeros((48,2**(2*k-1))) for k in stages]
    first=1
    for period,mu in enumerate(w['demand'][:16]):
        dist=mu.ravel().cumsum()
        hz=dist[-1]
        if hz<=0:continue
        count=int(900*hz+20*np.sqrt(900*hz)+100)
        while True:
            z=tape(first,count)
            times=np.cumsum(-np.log(z[:,0])/hz)
            n=np.searchsorted(times,900.)
            if n<count:break
            count*=2
        first+=11*n+1
        z=z[:n]
        idx=np.searchsorted(dist,hz*z[:,1],side='right')
        seen+=np.bincount(idx,minlength=seen.size).reshape(seen.shape)
        group=idx%groups
        size=np.where(z[:,2]<.5,.5+np.sqrt(.5*z[:,2]),1.5-np.sqrt(.5*(1-z[:,2])))
        packet=w['inputs'][group]*size
        ul=.004+.008*z[:,9]+packet*8*1048576.e-6/(40+80*z[:,10])
        for b,(l,h) in enumerate(zip(offset,offset[1:])):
            take=np.flatnonzero(group==b)
            k=h-l
            x=size[take]
            t=times[take]
            v=z[take,3:3+2*k-1]
            cpu=(.85+.3*v[:,::2])@floor[l:h]
            data=(.8+.4*v[:,1::2])@w['data'][l:h-1]
            audit[b]+=[ul[take].sum(),packet[take].sum(),x@data,x@cpu]
            # Certify only within the same 300 s supply frame. For a request
            # straddling the boundary, the remaining time to the boundary is
            # itself a lower bound. Omit arrivals within 1 ms of either end.
            age=t%300.
            mass=np.minimum(x,np.maximum(0.,300.-age-ul[take]-.001))
            mass[age<.001]=0.
            for j in range(3):
                mask=(age>=0)&(t>=300*j)&(t<300*(j+1))
                acc=mass[mask,None]
                for col in v[mask].T:
                    right=acc*col[:,None]
                    acc=np.concatenate((acc-right,right),axis=1)
                weights[b][3*period+j]=acc.sum(0)
    np.testing.assert_array_equal(seen,observed)
    truth=stats[:,[3,22,10,23]].copy()
    truth[:,3]-=truth[:,0]
    np.testing.assert_allclose(audit,truth,rtol=1e-9,atol=1.e-8)
    return weights


def static_prices(w,allowed,*,resident=False):
    """Average-frame relaxation. Only extract nonnegative dual prices.

    Each representative flow carries a stage at one node or an adjacent
    stage pair over one path. The LP has no deployment variables. Its value
    is never used as a bound. The independent marked replay evaluates the
    price vector even if this pricing surrogate is a poor fit.
    """
    from scipy.sparse import coo_matrix
    cpu=w['cpu'][:48].mean(0)
    bw=w['bw'][:48].mean(0)
    n=len(cpu)
    lo=w['offset']
    lam=w['demand'][:16].sum(1).mean(0)
    routes=csr_matrix(w['routes'].reshape(n*n,-1))
    dist=np.zeros(n*n)
    rid,lid=routes.nonzero()
    np.maximum.at(dist,rid,1./bw[lid])
    c=[]
    eqr=[]; eqk=[]; eqv=[]; rhs=[]
    ur=[]; uk=[]; uv=[]
    start=0
    for b,(l,h) in enumerate(zip(lo,lo[1:])):
        prev=None
        for i in range(l,h):
            ids=np.flatnonzero(allowed[i])
            q=len(ids)
            col=np.arange(start,start+q)
            start+=q
            work=w['work'][i,ids]
            c.extend(work/w['p'][i])
            ur.extend(ids); uk.extend(col); uv.extend(work/cpu[ids])
            if resident:
                activation=np.maximum(1./max(lam[b],1.e-12),work/cpu[ids])
                for qid,(resource,budget) in enumerate([('r','ram'),('s','ssd')]):
                    ur.extend(n+len(bw)+qid*n+ids)
                    uk.extend(col)
                    uv.extend(activation*w[resource][i]/w[budget][ids])
            if i==l:
                eqr.extend([len(rhs)]*q); eqk.extend(col); eqv.extend(np.ones(q))
                rhs.append(lam[b])
            else:
                old,source=prev
                a=np.repeat(np.arange(len(old)),q)
                d=np.tile(np.arange(q),len(old))
                flow=np.arange(start,start+len(a))
                start+=len(a)
                p=old[a]*n+ids[d]
                c.extend(dist[p]*w['data'][i-1])
                ii,jj=routes[p].nonzero()
                ur.extend(n+jj); uk.extend(flow[ii]); uv.extend(w['data'][i-1]/bw[jj])
                for columns,match in ((source,a),(col,d)):
                    eqr.extend(len(rhs)+np.arange(len(columns)))
                    eqr.extend(len(rhs)+match)
                    eqk.extend(columns);eqk.extend(flow)
                    eqv.extend(np.ones(len(columns)));eqv.extend(-np.ones(len(flow)))
                    rhs.extend(np.zeros(len(columns)))
            prev=(ids,col)
    size=n+len(bw)+(2*n if resident else 0)
    eq=coo_matrix((eqv,(eqr,eqk)),shape=(len(rhs),start)).tocsr()
    ub=coo_matrix((uv,(ur,uk)),shape=(size,start)).tocsr()
    res=linprog(c,A_ub=ub,b_ub=np.ones(size),A_eq=eq,b_eq=rhs,method='highs',options={'threads':1})
    if not res.success:raise ValueError(res.message)
    return np.maximum(0.,-res.ineqlin.marginals)


def floor(w,weights,layouts,price,arrival,*,resident=False,wire_discount=0.):
    """Lower bound on total cost in seconds, each frame priced separately.

    Enforce individual fits only in the free relaxation. Paths can use a
    different placement for every job, without spending RAM across jobs.
    Ignore ingress, propagation and make all actual marks known in advance.
    With resident=True, restore fractional occupancy limits and disallow
    adjacent stages at the same host if their combined footprint is too big.
    The caller handles the overall ratio constraint for a discounted wire term.
    """
    n=len(w['ram'])
    route=csr_matrix(w['routes'].reshape(n*n,-1))
    ids,links=route.nonzero()
    rate=1/w['bw'][:48]
    inverse=np.zeros((48,n*n))
    for z in range(48):
        np.maximum.at(inverse[z],ids,rate[z,links])
    raw=inverse.reshape(48,n,n)
    if not (0.<=wire_discount<=1. and np.all(price>=0) and np.isfinite(price).all()):
        raise ValueError('invalid bound prices')
    end=n+rate.shape[1]
    if price.shape!=(end+(2*n if resident else 0),):raise ValueError('wrong price dimensions')
    charge=(route@(rate*price[None,n:end]).T).T.reshape(48,n,n)
    core=w['work']/w['p'][:,None]
    add=w['work'][None,:,:]*price[None,None,:n]/w['cpu'][:48,None,:]
    if resident:
        # Make mass include the per-stage work mark, as in the compute term.
        # At one host the fraction of work routed to a copy is at most one
        # and the core-seconds there are at most the full frame's supply.
        mass=np.empty((48,len(core)))
        for b,(l,h) in enumerate(zip(w['offset'],w['offset'][1:])):
            bits=np.arange(weights[b].shape[1])[:,None]>>(2*np.arange(h-l))&1
            mass[:,l:h]=weights[b]@(.85+.3*bits)
        cost=(w['r'][:,None]*(price[end:end+n]/w['ram'])+
              w['s'][:,None]*(price[end+n:]/w['ssd']))
        fraction=np.maximum(300./np.maximum(mass[:,:,None],1.e-12),
                            w['work'][None,:,:]/w['cpu'][:48,None,:])
        add=add+cost[None,:,:]*fraction
    # Zero price is legal. Choose a stronger valid bound frame by frame.
    estimates=[]
    for scale in [0.,1.]:
        wc=core[None,:,:]+scale*add
        tc=raw*(1.-wire_discount)+scale*charge
        out=np.full((len(layouts),48),-scale*300*price.sum())
        for b,(l,h) in enumerate(zip(w['offset'],w['offset'][1:])):
            k=h-l
            corners=np.arange(2**(2*k-1))[:,None]>>np.arange(2*k-1)&1
            eps=.85+.3*corners[:,::2]
            factor=.8+.4*corners[:,1::2]
            for a,layout in enumerate(layouts):
                ix=np.flatnonzero(layout[l])
                prev=wc[:,l,ix][:,None,:]*eps[None,:,0,None]
                for v in range(1,k):
                    iy=np.flatnonzero(layout[l+v])
                    link=tc[:,ix,:][:,:,iy]*w['data'][l+v-1]
                    if resident:
                        bad=((w['r'][l+v-1:l+v+1].sum()>w['ram']+1.e-9)|
                             (w['s'][l+v-1:l+v+1].sum()>w['ssd']+1.e-9))
                        link[:,(ix[:,None]==iy)&bad[ix,None]]=np.inf
                    # Positive transfer rate for each path, zero for colocated.
                    best=np.empty((48,len(corners),len(iy)))
                    for side,scalar in enumerate([.8,1.2]):
                        mask=(corners[:,2*v-1]==side)
                        best[:,mask]=(prev[:,mask,:,None]+scalar*link[:,None]).min(2)
                    prev=best+wc[:,l+v,iy][:,None,:]*eps[None,:,v,None]
                    ix=iy
                # A crossing request has at least (1-discount) times its
                # remaining frame duration even if all of it is network.
                out[a]+=np.sum(np.minimum(1.-wire_discount,prev.min(2))*weights[b],axis=1)
        estimates.append(out)
    return np.maximum(*estimates).sum(1)+arrival,estimates[0].sum(1)+arrival

def ledger(seed,w,arm,label,profile='diverse'):
    folder=ROOT/label
    stem=folder/f'{seed}_{arm}'
    raw=json.loads(stem.with_suffix('.json').read_text())
    with np.load(stem.with_suffix('.npz')) as z:
        rec={k:(z[k] if k=='hist' else z[k][-1]) for k in z.files}
    x=rec['target']
    verify(w,x)
    a=summary(rec,14400,w)
    assert raw['profile']==profile and raw['seconds']==14400 and raw['seed']==seed
    assert raw['arm']==arm and raw['bound']==(arm=='whole_service')
    assert raw['catalogue_sha']==hashlib.sha256(b''.join(w[k].tobytes() for k in KEYS)).hexdigest()
    assert a['meta']['numeric_pass'] and abs(a['delay_ms']-raw['delay_ms'])<1.e-8
    assert not rec['visits'][x==0].any()
    if raw['bound']:
        np.testing.assert_array_equal(x,x[w['offset'][:-1]][w['biz']])
        np.testing.assert_array_equal(rec['visits'],rec['visits'][w['offset'][:-1]][w['biz']])
        assert not rec['stats'][:,20].any()
    ts=rec['stats'].sum(0)
    info=dict(ms=a['delay_ms'],**a['ms'],n=a['all_requests'],stable=a['stable'],
        boundary=a['meta']['boundary'],drain=a['meta']['drain_s'],wall=raw['wall_s'],
        plan=raw['elapsed_D_s'],peak=a['longest_s'],ge1=ts[16],ge10=ts[17],
        wait_cpu=a['ms']['cpu']-a['ms']['solo_cpu'],wait_net=a['ms']['wire']-a['ms']['solo_wire'],
        ram_pct=100*float(w['r']@x.sum(1))/w['ram'].sum(),
        cpu_pct=100*ts[8]/(300*w['cpu'][:48].sum()),
        copies=int(x.sum()),selected=raw['open_probe_ms']['selected'],
        gap=a['meta']['max_gap'],error=max(a['checks'].values()),sha=raw['sha'])
    return rec,info,raw['dll']


def evaluate(seed,arms,label,reference):
    w=make(seed,1,'diverse')
    allowed=(w['r'][:,None]<=w['ram']+1.e-9)&(w['s'][:,None]<=w['ssd']+1.e-9)
    xs=[allowed]
    result={}
    for ix,arm in enumerate(arms):
        rec,entry,dll=ledger(seed,w,arm,reference if arm in ARMS[:4] else label)
        if ix==0:
            base=rec
            lib=dll
        else:
            assert dll==lib
            np.testing.assert_array_equal(base['meta'][6:8],rec['meta'][6:8])
            np.testing.assert_array_equal(base['seen'],rec['seen'])
            np.testing.assert_array_equal(base['stats'][:,[0,3,22,23]],rec['stats'][:,[0,3,22,23]])
            np.testing.assert_allclose(base['stats'][:,10],rec['stats'][:,10],rtol=1.e-12)
        result[arm]=entry
        xs.append(rec['target'])
    weights=marks(seed,w,base['stats'],base['seen'])
    prices=static_prices(w,allowed)
    improved,plain=floor(w,weights,xs,prices,base['stats'][:,3].sum())
    n=int(base['seen'].sum())
    factor=1000/n
    for i,arm in enumerate(arms,1):
        a=result[arm]
        a.update(fixed_lb=factor*improved[i],fixed_unpriced=factor*plain[i])
        assert improved[i]+1.e-7>=improved[0] and a['ms']+1.e-5>=a['fixed_lb']
    return dict(seed=seed,requests=n,any_lb=factor*improved[0],unpriced=factor*plain[0],
                dll=lib,arms=result)


def aggregate(rows):
    n=np.array([r['requests'] for r in rows])
    def avg(a):return float(np.average(a,weights=n))
    out=dict(n=int(n.sum()),any_lb=avg([r['any_lb'] for r in rows]),
             unpriced=avg([r['unpriced'] for r in rows]),arms={},differences={})
    names=list(rows[0]['arms'])
    costs={}
    for name in names:
        items=[r['arms'][name] for r in rows]
        a={k:avg([s[k] for s in items]) for k in
           'ms cpu wire middle solo_cpu solo_wire wait_cpu wait_net ingress upload floor copies cpu_pct ram_pct fixed_lb fixed_unpriced'.split()}
        costs[name]=np.array([s['ms'] for s in items])
        a['share']=100*a['wire']/a['ms']
        for k in ['boundary','drain','peak','gap','error']:a[k]=max(s[k] for s in items)
        for k in ['wall','plan','stable','ge1','ge10']:a[k]=sum(s[k] for s in items)
        a['both']=int(sum(200<=s['ms']<=400 and 15<=100*s['wire']/s['ms']<=40 for s in items))
        a['room_ceiling']=a['ms']-out['any_lb']
        out['arms'][name]=a
    pick=np.random.default_rng(3203).integers(len(n),size=(20000,len(n)))
    for primary in ('layers','pooled','separate','search','row'):
        if primary not in names:continue
        for k in names:
            if k==primary:continue
            v=costs[k]-costs[primary]
            diff=(v*n)[pick].sum(1)
            boot=diff/n[pick].sum(1)
            frac=100*diff/(costs[k]*n)[pick].sum(1)
            out['differences'][primary+'_vs_'+k]=dict(ms=avg(v),pct=100*avg(v)/avg(costs[k]),
                wins=int(sum(v>1.e-7)),interval=np.percentile(boot,[2.5,97.5]).tolist(),
                pct_interval=np.percentile(frac,[2.5,97.5]).tolist())
    if 'pooled' in costs or 'search' in costs or 'row' in costs:
        key=next(k for k in ('search','row','pooled') if k in costs)
        a=out['arms'][key]
        out['basic']=bool(all(t['stable']==len(n) for t in out['arms'].values()) and
            200<=a['ms']<=400 and 15<=a['share']<=40 and
            out['differences'][key+'_vs_whole_service']['pct']>=20 and
            out['differences'][key+'_vs_easy']['ms']>0)
    return out


def report(label,reference,arms,name):
    folder=ROOT/label
    rows=[]
    for seed in SEEDS:
        item=evaluate(seed,arms,label,reference)
        save(folder/f'{name}_{seed}.json',item)
        print(seed,round(item['any_lb'],3),*[round(item['arms'][a]['ms'],3) for a in arms],flush=True)
        rows.append(item)
    groups={key:aggregate(part) for key,part in [('first',rows[:8]),('second',rows[8:]),('all',rows)]}
    save(folder/(name+'.json'),dict(summary=groups,systems=rows))
    print('complete',name,groups['all']['n'],flush=True)


if __name__=='__main__':
    import sys
    label,reference,mode=sys.argv[1:]
    panels={'reference':ARMS[:4],'full':ARMS,'search':ARMS[:4]+('search',),'row':ARMS[:4]+('row',)}
    report(label,reference,panels[mode],mode)
