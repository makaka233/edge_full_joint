"""REBUILD206. Generate a complete independent online system, no score conditioning."""
import numpy as np
from scipy.special import ndtr
from scipy.spatial.distance import cdist
from simulation.world203 import _network, _stream, _ou

MiB,GiB=2**20,2**30
# Distinct abstract services. Optional services are sampled without replacement.
CHAINS={
    'image':('project','match','rank'),
    'document':('parse','lookup','project','rank'),
    'retrieval':('lookup','match','rank'),
    'graph':('expand','aggregate','match'),
    'spatial':('range','filter','rank'),
    'spectrum':('fft','match'),
    'sequence':('lookup','temporal','project'),
    'recommend':('lookup','join','rank'),
    'translation':('parse','project','lookup','temporal'),
    'routing':('range','expand','aggregate','filter'),
    'fusion':('join','project','match','aggregate'),
    'text_search':('parse','lookup','filter'),
    'anomaly':('fft','lookup','rank'),
    'similarity':('match','join','filter'),
    'association':('lookup','expand','join','aggregate','rank'),
    'tracking':('range','match','temporal')
}

def catalog(seed):
    rng=_stream(seed,20610)
    names=list(CHAINS)
    chosen=names[:8]+list(rng.choice(names[8:],rng.binomial(8,.75),replace=False))
    offset=[0]
    items=[]
    shapes=[]
    for b,name in enumerate(chosen):
        chain=CHAINS[name]
        records=int(rng.integers(3_000_000,8_000_001))
        dim=int(rng.choice([512,768,1024]))
        n=int(round(2**rng.uniform(12,13)))
        mult=int(rng.integers(1,4))
        # One object can denote a compact lookup or a compressed signal.
        size=(n*rng.uniform(24,72) if chain[0] in ('project','parse','fft')
              else n*rng.uniform(4,24))
        shapes.append((records,dim,n,size))
        # Per-record fields belong to ONE operator. A query may touch the
        # same record via different fields, never duplicate a full index.
        # Two bank families per record: feature and relational fields.
        # Distinct private record slices are apportioned by requested width.
        budget=dim+int(rng.choice([1024,1280,1536]))
        banks=[k for k in chain if k in ('lookup','range','expand','aggregate','match','join','rank')]
        cols=rng.choice([512,768,1024],len(banks))
        edges=np.rint(budget*np.r_[0,cols.cumsum()]/cols.sum()).astype(int)
        split=iter(np.diff(edges))
        for pos,k in enumerate(chain):
            last=pos==len(chain)-1
            # Cardinality changes follow the operator and feed the next operation.
            fan=int(rng.integers(2,6))
            z=int(rng.choice([512,768,1024]))
            depth=int(rng.integers(1,mult+1))
            out=n
            read=0
            weights=0
            index=k in ('lookup','range','expand','aggregate','match','join','rank')
            if k in ('project','temporal','parse'):
                heads=3 if k=='temporal' else 1
                weights=4*dim*z*depth*heads
                ops=2*n*dim*z*depth*heads
                if k=='parse':out=round(n*rng.uniform(.7,1.25))
            elif k=='fft':
                ops=5*n*dim*np.log2(dim)
                z=dim
            elif k=='filter':
                ops=3*n*dim
                out=round(n*rng.uniform(.3,.8))
                z=dim
            else:
                # Per-operator hot record dimensions, not per-node affinities.
                if k=='range':
                    out=round(n*rng.uniform(.5,1.))
                    read=n*fan
                    ops=read*dim*2
                elif k=='lookup':
                    read=n*fan
                    ops=2*read*dim
                elif k=='expand':
                    out=round(n*rng.uniform(1.2,2.5))
                    read=out
                    ops=read*z
                elif k=='aggregate':
                    out=round(n*rng.uniform(.35,.8))
                    read=n*fan
                    ops=read*z*2
                elif k=='join':
                    read=2*n
                    out=round(n*rng.uniform(.8,1.5))
                    ops=n*dim*z*2
                elif k=='match':
                    read=n*fan
                    ops=3*read*dim+2*n*dim*z*depth
                    weights=4*dim*z*depth
                elif k=='rank':
                    read=n*fan
                    # Feed-forward scorer, hidden width 2z, two projections.
                    ops=2*n*(dim*2*z+2*z*z)*depth+read*dim
                    weights=4*(dim*2*z+2*z*z)*depth
                else:raise KeyError(k)
            rec=records if index else 0
            store_dim=next(split) if index else 0
            hot=4*rec*store_dim
            hit=min(read,rec)*4*store_dim
            # Persisted partitions contain both active and inactive records.
            resident_fraction=rng.uniform(.125,.8)
            output=(4*out*z if not last else 0.)
            r=(hot+weights)/GiB+.25
            s=(hot/resident_fraction+weights)/GiB+.25
            gb=(size+output+hit+weights)/1.e9
            items.append((b,k,n,dim,z,out,rec,hot,weights,hit,ops/1.e9,gb,
                          size/MiB,output/MiB,r,s))
            n,dim,size=out,z,output
        offset.append(len(items))
    keys='biz operator rows dim width out_rows records hot weights touched ops gb before data r s'.split()
    w={k:np.array(values) for k,values in zip(keys,zip(*items))}
    w['offset']=np.array(offset,np.int32)
    w['names']=np.asarray(chosen)
    w['inputs']=w['before'][w['offset'][:-1]].copy()
    w['transaction']=np.asarray(shapes)
    return w

def generate(seed,days=1):
    if days<1:raise ValueError(days)
    a=_stream(seed,20601)
    n=int(a.integers(24,49))
    g=int(a.integers(6,min(16,n//2)+1))
    centres=a.uniform(0,50,(g,2))
    region=np.r_[np.arange(g),a.integers(g,size=n-g)]
    xy=centres[region]+a.normal(0,2,(n,2))
    w=catalog(seed)
    b=len(w['inputs'])
    common,other,mem,disk,ports=a.standard_normal((5,n))
    def latent(x):
        return ndtr(.5*common+np.sqrt(.75)*x)
    # Log covariance of paired HPL/STREAM relative spreads, centered at
    # measured local operation rates. Not a claim of absolute edge calibration.
    anchor=np.array([[2559.1,283.0],[3923.4,332.6],[6601.6,674.8]])
    relative=np.log(anchor)
    L=np.linalg.cholesky(np.cov(relative.T,ddof=0))
    # Bounded joint draws, never impose a crossover or reorder stages.
    dp,db=L@(np.sqrt(3)*(2*ndtr(np.stack([common,other]))-1))
    pf=547.769498900196*np.exp(dp)
    bf=7.476352792688764*np.exp(db)
    # Log-scaled capacity with a continuous usable fraction on every host.
    phys=32.*2**np.floor(3.25*latent(mem))
    volume=480.*2**np.floor(4*latent(disk))
    ram=phys*a.uniform(.60,.90,n)
    ssd=volume*1e9/GiB*a.uniform(.60,.90,n)
    q=latent(ports)
    nic=np.select([q<.20,q<.55,q<.75,q<.95],[1.,2.5,5.,10.],default=25.)
    links=_network(seed,q,xy,nic)
    f=days*288
    h=f//3
    def capacity(key,m):
        z=_stream(seed,key)
        return .60+.35*ndtr(_ou(z,f,z.uniform(30.,180.,m),5.,m))
    cpu=capacity(20602,n)
    nominal=links['nominal_bw']
    bw=capacity(20603,len(nominal))*nominal
    work=w['ops'][:,None]/pf+w['gb'][:,None]/bf
    d=_stream(seed,20605)
    potential=d.integers(300,3001,g)
    affinity=np.exp(d.normal(0,.55,b)-cdist(centres,d.uniform(0,50,(b,2)))/d.uniform(12,45,b))
    breadth=d.uniform(1.,5.,g)
    lo=np.zeros(g)
    hi=1/affinity.min(1)
    for _ in range(48):
        mid=(lo+hi)/2
        large=np.minimum(1.,mid[:,None]*affinity).sum(1)>breadth
        hi=np.where(large,mid,hi)
        lo=np.where(large,lo,mid)
    p=np.minimum(1.,lo[:,None]*affinity)
    active=d.uniform(.05,.35,b)
    intervals=np.exp(d.uniform(np.log(15),np.log(120),b))
    offered=potential[:,None]*p*active/intervals
    per_service=np.add.reduceat(np.median(work,axis=1),w['offset'][:-1])
    plan=d.uniform(.40,.60)
    factor=min(1.,n*.775*plan/(offered.sum(0)@per_service))
    users=np.maximum(1,np.rint(potential*factor)).astype(int)
    subs=d.binomial(users[:,None],p)
    base=subs*active/intervals
    def series(k,m,tau):
        return _ou(_stream(seed,k),h,tau,.25,m)
    local=series(20606,g*b,8.).reshape(h,g,b)
    z=.18*series(20607,g,6.)[:,:,None]+.22*series(20608,b,12.)[:,None,:]+.38*local
    time=np.arange(h)[:,None,None]/4
    cycle=1+.18*np.cos(time*2*np.pi/24+d.uniform(0,2*np.pi,b))
    demand=np.zeros((h,n,b))
    demand[:,:g]=base*np.exp(z-.5*(.18**2+.22**2+.38**2))*cycle
    sizes=np.ones_like(demand)
    sizes[:,:g]=.70+.60*ndtr(.25*local+np.sqrt(1-.25**2)*series(20609,g*b,10.).reshape(h,g,b))
    return dict(**w,ram=ram,ssd=ssd,cpu=cpu,bw=bw,scale=sizes,work=work,
                demand=demand,physical_ram=phys,disk_gb=volume,nic=nic,xy=xy,
                region=region,pf=pf,bf=bf,users=users,plan=plan,population_factor=factor,
                subs=subs,active=active,intervals=intervals,base=base,**links)
