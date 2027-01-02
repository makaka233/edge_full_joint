"""B: coupled transaction shapes. Keep A host space, fabric and activity laws."""
import numpy as np
from scipy.special import ndtr
from scipy.spatial.distance import cdist
from simulation.world203 import _stream, _ou, _network

# Medians from ref1 on this workstation. Node-to-node transfer is a hypothesis.
GEMM=547.769498900196
SCAN=7.476352792688764
MIB=2**20
GIB=2**30

def generate(seed,days=1):
    a=_stream(seed,20501)
    n=int(a.integers(24,49))
    b=int(a.integers(8,17))
    g=int(a.integers(6,min(16,n//2)+1))
    f=days*288
    h=f//3
    centres=a.uniform(0,50,(g,2))
    region=np.r_[np.arange(g),a.integers(g,size=n-g)]
    xy=centres[region]+a.normal(0,2,(n,2))
    # Correlated effective equipment capabilities. No stage-specific affinity.
    common,comp,scan,mem,disk=a.standard_normal((5,n))
    def corr(z):
        return .65*common+np.sqrt(1-.65**2)*z
    # Sensitivity transfer of dimensionless paired ratios only, not the
    # absolute HPL/STREAM rates. Continuous interpolation without artificial
    # affinity or compulsory ranking reversal. Shared latent factor with RAM.
    u=ndtr(corr(comp))
    def relative(x):
        return np.exp(np.interp(u,[0.,.5,1.],np.log(np.array(x)/x[1])))
    pf=GEMM*relative([2559.1,3923.4,6601.6])
    bf=SCAN*relative([283.,332.6,674.8])
    phys=32.*2**np.floor(4*ndtr(corr(mem)))
    volume=480.*2**np.floor(4*ndtr(corr(disk)))
    ram=phys*a.uniform(.5,.90,n)
    ssd=volume*1.e9/GIB*a.uniform(.5,.90,n)
    q=ndtr(.35*common+np.sqrt(1-.35**2)*a.standard_normal(n))
    nic=np.select([q<.2,q<.55,q<.9],[1.,2.5,10.],default=25.)
    links=_network(seed,q,xy,nic)
    i,j=links['edge'].T
    fabric=np.where(region[i]!=region[j],np.where(q[i]+q[j]>1,25.,10.),
                     np.where(q[i]+q[j]>1,10.,2.5))
    nominal=links['nominal_bw']
    nominal[2*n:]=fabric*1.e9/(8*MIB)
    def capacity(key,m):
        z=_stream(seed,key)
        return .6+.35*ndtr(_ou(z,f,z.uniform(30.,180.,m),5.,m))
    cpu=capacity(20502,n)
    bw=capacity(20503,len(nominal))*nominal
    # Independent abstract pipelines. Each has a private asset, active portion,
    # operand cardinalities, transform depth and expansion/reduction profile.
    c=_stream(seed,20504)
    lengths=c.integers(2,6,b)
    off=np.r_[0,lengths.cumsum()].astype(np.int32)
    m=off[-1]
    biz=np.repeat(np.arange(b),lengths)
    inputs=2**c.uniform(-8,np.log2(.75),b)
    # Private catalogue of records. Analytic service chains can preserve,
    # filter, expand or aggregate cardinality. Different stages use their
    # own object dimensions and kernels; the next stage consumes that output.
    catalog=c.integers(1_000_000,10_000_001,b)
    columns=c.choice([256,512,768,1024,1536],b)
    base_rows=2.**c.uniform(10.,14.,b)
    depth=c.integers(1,9,b)
    resident=np.empty(m)
    private=np.empty(m)
    rows=np.empty(m)
    dim=np.empty(m)
    passes=np.empty(m)
    nread=np.empty(m)
    for k,(l,u) in enumerate(zip(off,off[1:])):
        z=u-l
        share=c.dirichlet(np.ones(z)*1.6)
        # Same data items can have multiple stage-specific fields. The
        # representation changes along the pipeline. No mandatory costly cut.
        dim[l:u]=c.choice([256,512,768,1024,1536],z)
        rows[l:u]=np.ceil(base_rows[k]*np.exp(c.normal(0,.48,z)))
        passes[l:u]=c.integers(1,depth[k]+1,z)
        # One FP32 field bank per service, divided across stages, plus
        # stage-specific fields present on their corresponding record partitions.
        fields=np.round(columns[k]*share)+np.ceil(dim[l:u]*share)
        resident[l:u]=.25+4.*catalog[k]*fields/GIB
        private[l:u]=resident[l:u]*(1+c.uniform(0,3,z))
        # Query expansion counts in records per output. No full scans of
        # entire persistent assets. Stop at the number of available records.
        fanout=c.integers(1,17,z)
        nread[l:u]=np.minimum(rows[l:u]*fanout,catalog[k])*fields
    payload=4*rows*dim/MIB
    data=payload.copy()
    data[off[1:]-1]=0.
    before=np.roll(data,1)
    before[off[:-1]]=inputs
    ops=2*rows*dim**2*passes/1.e9
    gb=(4*nread+(before+payload)*MIB)/1.e9
    work=ops[:,None]/pf+gb[:,None]/bf
    d=_stream(seed,20505)
    users=d.integers(300,3001,g)
    breadth=d.uniform(1.,5.,g)
    # Fractional expected subscriptions. Demand centres vary by service.
    affinity=np.exp(d.normal(0,.7,b)-cdist(centres,d.uniform(0,50,(b,2)))/
                    d.uniform(12,45,b))
    share=affinity/affinity.sum(1,keepdims=True)
    # Inclusion probabilities with exact expected breadth.
    low=np.zeros(g)
    high=1/share.min(1)
    for _ in range(48):
        mid=(low+high)*.5
        too=np.minimum(1.,mid[:,None]*share).sum(1)>breadth
        high=np.where(too,mid,high)
        low=np.where(too,low,mid)
    active=d.uniform(.05,.35,b)
    intervals=np.exp(d.uniform(np.log(15),np.log(120),b))
    subscription=np.minimum(1.,low[:,None]*share)
    # Dimension the population before drawing subscriptions, hot spots or events.
    # Limit nominal mean provisioning, never trim realized activity or retries.
    expected=users[:,None]*subscription*active/intervals
    seconds=np.add.reduceat(np.median(work,axis=1),off[:-1])
    planned=d.uniform(.40,.60)
    factor=min(1.,n*.775*planned/(expected.sum(0)@seconds))
    users=np.maximum(1,np.rint(users*factor)).astype(int)
    subs=d.binomial(users[:,None],subscription)
    base=subs*active/intervals
    time=np.arange(h)[:,None,None]/4
    phase=d.uniform(0,2*np.pi,b)
    def process(key,m,hrs):
        return _ou(_stream(seed,key),h,hrs,.25,m)
    local=process(20506,g*b,8.).reshape(h,g,b)
    changes=.18*process(20507,g,6.)[:,:,None]+.22*process(20508,b,12.)[:,None,:]+.38*local
    intensity=base*np.exp(changes-.5*(.18**2+.22**2+.38**2))*(1+.18*np.cos(time*2*np.pi/24+phase))
    content=.25*local+np.sqrt(1-.25**2)*process(20509,g*b,10.).reshape(h,g,b)
    scale=.70+.60*ndtr(content)
    # Ingress at the first member of each region. No radio contention.
    demand=np.zeros((h,n,b))
    demand[:,:g]=intensity
    sizes=np.ones_like(demand)
    sizes[:,:g]=scale
    return dict(ram=ram,ssd=ssd,cpu=cpu,bw=bw,r=resident,s=private,
                scale=sizes,work=work,data=data,inputs=inputs,offset=off,
                demand=demand,biz=biz,physical_ram=phys,disk_gb=volume,nic=nic,
                xy=xy,region=region,pf=pf,bf=bf,ops=ops,gb=gb,rows=rows,dim=dim,catalog=catalog,nread=nread,passes=passes,users=users,
                plan=planned,population_factor=factor,subs=subs,active=active,intervals=intervals,base=base,**links)
