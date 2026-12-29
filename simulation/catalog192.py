"""Independent synthetic multi-tenant edge systems for REBUILD192.

No policies, test fixtures, recorded traces, or preferred placements.
One block is 900 physical seconds. All state below is exogenous. Only
observations explicitly exported by the World are available to a policy.
"""
from dataclasses import dataclass
from functools import cached_property
import hashlib
import numpy as np
from scipy.sparse.csgraph import shortest_path, minimum_spanning_tree

AP, B, M, DAY = 32, 8, 22, 96
FIRST = np.array([0,2,5,8,11,14,17,20,22])
BUS = np.repeat(np.arange(B),np.diff(FIRST))
# (name, mean source count, nominal seconds per request, result kB,
#  stages: (million reference instructions, compute family, input kB,
#           resident reservation MiB, unique deployable image+data MiB))
# Families: scalar, SIMD, memory. Synthetic, see research/REBUILD192.
CATALOG = (
    ('telemetry', 160, 44, .25, ((37,0,12,96,64),(90,2,2,192,144))),
    ('speech', 78, 65, 1, ((75,1,85,160,136),(540,1,240,512,342),(62,0,4,160,128))),
    ('archive', 48, 80, 2, ((115,2,1550,192,120),(1735,0,1450,352,184),(180,2,420,288,640))),
    ('graph', 68, 55, 15, ((222,2,15,384,830),(794,2,860,608,960),(70,0,48,160,94))),
    ('retrieval', 136, 68, 85, ((115,0,23,128,72),(530,2,40,640,1330),(285,1,980,320,270))),
    ('inspection', 119, 86, 1, ((95,0,144,128,131),(621,1,1229,416,320),(94,0,8,128,110))),
    ('spectral', 64, 92, 63, ((404,1,460,256,122),(1280,1,2200,384,248),(254,0,640,256,189))),
    ('documents', 104, 74, 240, ((475,0,820,256,142),(670,2,1050,448,514))),
)
TABLE = np.asarray([a for b in CATALOG for a in b[4]],float)
MEAN, INTERVAL, RESULT = np.asarray([b[1:4] for b in CATALOG],float).T
DUTY=np.array([.70,.17,.10,.20,.14,.35,.12,.16])
# Explicit separation of simulator, stochastic actions and learning streams.
def key(split, index, purpose):
    if split not in ('physics','fit','dev','test','audit'):
        raise ValueError(split)
    digest=hashlib.sha256(f"192-v1/{split}/{index}/{purpose}".encode()).digest()
    return int.from_bytes(digest[:8],'little')

def smooth(rng, steps, dims, days):
    a=np.exp(-1/(days*DAY))
    e=rng.standard_normal((steps,*dims))
    e[1:]*=np.sqrt(1-a*a)
    for i in range(1,steps): e[i]+=a*e[i-1]
    return e

@dataclass(frozen=True)
class Estate:
    split: str
    index: int
    n: int
    xy: np.ndarray
    aps: np.ndarray
    src: np.ndarray
    dst: np.ndarray
    route: np.ndarray
    entry: np.ndarray
    ram: np.ndarray
    disk: np.ndarray
    work: np.ndarray
    mb: np.ndarray
    rates: np.ndarray
    sources: np.ndarray
    family: np.ndarray
    sessions: bool=False

    @property
    def edges(self):return len(self.dst)

    @cached_property
    def paths(self):
        a=np.zeros((self.n,self.n,self.edges),dtype=np.float32)
        for i in range(self.n):
            for j in range(self.n):
                z=i
                while z!=j:
                    e=self.route[z,j]
                    a[i,j,e]=1
                    z=self.dst[e]
        return a

    def exogenous(self, windows, *, density=1.):
        # External stream is independent of dispatch and deployment.
        # Generate in independent named domains. Prefixes do not depend on horizon.
        def rng(label):return np.random.default_rng(key(self.split,self.index,label))
        hours=np.arange(windows)/4
        phase=rng('start').uniform(0,168)
        day=(hours+phase)/24
        n,ne=self.n,self.edges
        # Smooth geographic exposure, no prescribed region or hot spot route.
        center=rng('geo').random((6,2))
        basis=np.exp(-np.sum((self.aps[:,None]-center[None])**2,axis=2)/.067)
        basis/=np.maximum(1.e-12,np.sqrt((basis*basis).sum(1,keepdims=True)))
        field=smooth(rng('area'),windows,(6,B),2.75)
        geo=np.einsum('wcb,ac->wab',field,basis)
        service=smooth(rng('trend'),windows,(B,),4.0)
        local=smooth(rng('burst'),windows,(AP,B),.045)
        acrophase=rng('chronotype').uniform(-np.pi,np.pi,(1,B))
        daily=np.cos(day[:,None]*2*np.pi+acrophase)
        weekend=np.cos(day[:,None]*2*np.pi/7+acrophase)
        # Bounded terminal activity around the reference rate, not aggregate renormalisation.
        signal=.8*geo+.44*service[:,None]+.40*local+.50*daily[:,None]+.28*weekend[:,None]
        rate=self.sources[None]/INTERVAL[None,None]*np.exp(1.14*np.tanh(signal)-.24)*density
        if self.sessions:
            # Active devices have independent exponential request clocks.
            # Under stationarity P(active) integrates to duty for each class:
            # E Phi(Z+c) = Phi(c / sqrt(1+var(Z))). No rate target or thinning.
            from scipy.special import ndtr, ndtri
            duty=DUTY
            daily_ab,weekly_ab=rng('periodic').normal(size=(2,2,B))
            angle=day[:,None]*2*np.pi
            circ=lambda ab,t:ab[0]*np.cos(t)+ab[1]*np.sin(t)
            z=.82*geo+.78*service[:,None]+.4*local
            z+=(.60*circ(daily_ab,angle)+.30*circ(weekly_ab,angle/7))[:,None]
            var=.82**2+.78**2+.40**2+.60**2+.30**2
            probability=ndtr(z+np.sqrt(1+var)*ndtri(duty))
            g=rng('sessions')
            refresh=1.-np.exp(-.25/np.array([4.,1.,2.,1.5,1.,3.,2.,1.5]))
            current=g.binomial(self.sources,probability[0])
            for t in range(windows):
                if t:
                    keep=g.binomial(current,1-refresh*(1-probability[t]))
                    current=keep+g.binomial(self.sources-current,refresh*probability[t])
                rate[t]=density*current/(duty*INTERVAL)
        cdf=np.cumsum(rate.reshape(windows,-1),axis=1)
        # Background supply is an external fluid share. Link directions have
        # separate queues, related background profiles on one physical segment.
        regional=smooth(rng('regional_supply'),windows,(6,),1.85)
        site=np.exp(-np.sum((self.xy[:,None]-center[None])**2,axis=2)/.067)
        site/=np.maximum(1.e-12,np.linalg.norm(site,axis=1,keepdims=True))
        common=regional@site.T
        cpu=.79+.19*np.tanh(.7*common+.75*smooth(rng('cpu'),windows,(n,),.07))
        net=.79+.18*np.tanh(.65*smooth(rng('trunk'),windows,(ne//2,),1.3).repeat(2,1)
                        +.85*smooth(rng('link'),windows,(ne,),.08))
        radio=.76+.21*np.tanh(smooth(rng('AP'),windows,(AP,),.15))
        caps=np.concatenate([cpu,net,radio],axis=1)*self.rates
        return np.ascontiguousarray(cdf),np.ascontiguousarray(caps)

def draw(split,index):
    r=np.random.default_rng(key(split,index,'estate'))
    # A regional estate of small general purpose edge hosts.
    n=int(20+r.poisson(12))
    xy=r.random((n,2));aps=r.random((AP,2))
    entry=np.argmin(((aps[:,None]-xy[None])**2).sum(-1),axis=1).astype('i')
    d=np.linalg.norm(xy[:,None]-xy[None],axis=-1)
    backbone=minimum_spanning_tree(d).toarray()>0
    links=np.triu(backbone|backbone.T|(r.random((n,n)) < np.exp(-d/(.86/np.sqrt(n)))),1)
    u,v=np.nonzero(links)
    src=np.stack([u,v],1).astype('i').ravel()
    dst=np.stack([v,u],1).astype('i').ravel()
    # Full-duplex 100/1000 Mbit/s access or trunk. Static routing minimises
    # nominal serialisation time. No policy sees a future utilisation.
    wire=r.choice([100.,1000.],size=len(u),p=[.43,.57]).repeat(2)
    graph=np.zeros((n,n))
    graph[src,dst]=1/wire
    _,pred=shortest_path(graph,directed=True,return_predecessors=True)
    edge=np.full((n,n),-1,dtype='i');edge[src,dst]=np.arange(len(src))
    route=np.ascontiguousarray(edge[np.arange(n)[:,None],np.maximum(0,pred.T)])
    np.fill_diagonal(route,-1)
    # Three independently varying operator efficiencies, same service catalog.
    speed=r.lognormal(np.log(2900.),.34,n)
    family=r.lognormal(-.5*.41**2,.41,(3,n))
    work=TABLE[:,0,None]/family[TABLE[:,1].astype(int)]
    mb=np.r_[TABLE[:,2],RESULT]*.008
    # These are application tenancy budgets. Node hardware includes other tenants.
    ram=np.r_[TABLE[:,3],r.choice([896,1152,1536,2048],n)].astype('i')
    disk=np.r_[TABLE[:,4],r.choice([1536,2048,3072,4096],n)].astype('i')
    rates=np.r_[speed,wire,r.choice([54.,144.,300.],AP)]
    log_pop=r.normal(0,.64,(AP,1))+r.normal(0,.8,(AP,B))
    weights=np.exp(log_pop)
    weights/=weights.sum(axis=0)
    sources=r.poisson(weights*MEAN*r.lognormal(-.5*.14**2,.14))
    return Estate(split,index,n,xy,aps,src,dst,route,entry,ram,disk,work,mb,rates,sources,family)

def provision(s):
    """192-C. Site service budget set once using the registered population.

    Rate tiers are nominal payload service envelopes before background use.
    No future arrival or environmental realisation is used for dimensioning.
    """
    from dataclasses import replace
    total=s.sources@((s.mb[FIRST[:-1]]+s.mb[M:])/(DUTY*INTERVAL))
    r=s.rates.copy()
    tiers=np.array([54.,144.,300.,600.,1200.])
    want=total/(.76-.21)
    cap=tiers[np.minimum(np.searchsorted(tiers,want),len(tiers)-1)]
    # Exceptionally dense sites require multiple independently provisioned
    # channels pooled as one access service. Never reject a population.
    cap=np.where(want>tiers[-1],np.ceil(want/tiers[-1])*tiers[-1],cap)
    r[-AP:]=np.maximum(r[-AP:],cap)
    return replace(s,rates=r,sessions=True)
