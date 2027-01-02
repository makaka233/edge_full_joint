"""REBUILD220 static joint distribution. SI bytes except RAM/SSD in integral bytes."""
from types import SimpleNamespace
import math
import numpy as np
from scipy.special import ndtr, expit
from scipy.spatial.distance import cdist
from scipy.sparse.csgraph import minimum_spanning_tree, shortest_path

# REBUILD220 §4.3.  Contract identifiers are independent of service numbering.
CONTRACTS = (
    'partition', 'keypoint', 'boundary', 'dense_attribute', 'local_anomaly', 'count',
    'classify', 'unmix', 'align', 'complete', 'multiscale_consistency', 'relation_graph',
    'rank_neighbors', 'prototype', 'duplicate', 'correspondence', 'constrained_match',
    'reference_difference', 'evidence_fusion', 'vote', 'stitch', 'distribution_shift',
    'confidence_calibration', 'conflict_detection',
)


def strata(r, n):
    return (np.arange(n)+r.random(n))/n


def fold(x):
    return 1-abs(x % 2-1)


def groups(n, s, kr, nr):
    """Procurement minima only. No placement is generated."""
    result = []
    for ref, k, size in [(0, s-kr, n-nr), (1, kr, nr)]:
        harmonic = np.cumsum(1/np.arange(1, s+1))
        b = (.65*k/s*(18+8/k)+.35*((26+16/k)*harmonic[k-1]-16)/harmonic[-1])
        peak = .01+.0001*(s-8)
        need = peak*(305*n*b+26*k/3)
        can = .71*((170-80**2/205)*size-51.25-170*(k-1))
        d = 0 if size >= 2*k and can >= need else k-1
        for big, count in enumerate([size-d, d]):
            if count:
                result.append((ref, big, count, [[8,16],[16,24]][ref][big],
                               [[64,64],[128,256]][ref][big]))
    return result


def catalogue(r, w):
    s = w.s
    kr = s//2 + (s%2)*r.integers(2)
    w.kind = r.permutation(np.r_[r.choice(12,s-kr,False), 12+r.choice(12,kr,False)])
    w.contract = tuple(CONTRACTS[i] for i in w.kind)
    w.ref = w.kind >= 12
    w.z = np.zeros(s)
    for mask in [w.ref, ~w.ref]:
        w.z[mask] = r.permutation(strata(r, mask.sum()))
    w.work = 10+16*w.z
    w.base = 2800+(800*w.z).astype(int)+r.integers(561,size=s)
    w.models = 1+.8*w.ref+1.2*w.z+.2*r.random(s)
    w.items = w.ref*(16+10*w.z+4*r.random(s))
    w.off = [0]
    w.operations = []
    rows = []
    for a, kind in enumerate(w.kind):
        widths = [r.integers(8,17)]
        w.operations.append('encode')
        for op,(lo, hi) in zip(('local','context','refine'),[(7,12),(12,17),(9,15)]):
            if r.random() < .45:
                widths.append(r.integers(lo,hi+1))
                w.operations.append(op)
        w.operations.append(w.contract[a])
        k = len(widths)+1
        v = np.zeros(k)
        v[-1] = w.items[a]
        if kind >= 18:
            w.operations[-2] += '+first_reference'
            mix = r.uniform(1,2,2)
            v[-2:] = w.items[a]*mix/mix.sum()
        h = r.uniform(.8,1.2,k)
        p = w.models[a]*h/h.sum()
        g = np.r_[12, widths, 12]/12
        t = p*r.uniform(.65,1.35,k)*(g[1:]+g[:-1])*(1+v/100)/2
        ram = np.ceil((2*p+.104*v)*1e9+(.25+.375*(h-.8))*2**30)
        ssd = np.ceil((2*p+3.176*v)*1e9)
        rows.extend(zip(t/t.sum(), widths+[0], ram, ssd))
        w.off.append(len(rows))
    w.off = np.array(w.off)
    w.k = len(rows)
    w.stage = np.repeat(np.arange(s), np.diff(w.off))
    w.spec = np.asarray(rows)
    w.size = w.spec[:,2:].astype(np.int64)


def machines(r,w):
    n, s, kr = w.n, w.s, w.ref.sum()
    nr = n//2 + (n%2)*int(2*kr > s or (2*kr == s and r.integers(2)))
    u,v,b,l = r.normal(size=(4,n))
    cpu = np.empty(n)
    ram = ndtr(v)
    disk = ndtr(.35*v+math.sqrt(1-.35**2)*b)
    nic = ndtr(.40*u+.24*v+.20*w.region_z[w.ng]+math.sqrt(.7424)*l)
    idx = r.permutation(n)
    minima = np.zeros((n,2),dtype=int)
    for ref,big,count,m,d in groups(n,s,kr,nr):
        sub,idx = idx[:count],idx[count:]
        if not ref and not big:
            ram[sub[0]] *= .5
        minima[sub] = (m,d)
        cpu[sub[u[sub].argsort()]] = 90+102.5*strata(r,count)
    ram = np.array([4,8,16,24,32,48,64])[np.searchsorted([.12,.5,.78,.90,.97,.99],ram)]
    disk = np.array([64,128,256,512,1024])[np.searchsorted([.35,.78,.95,.99],disk)]
    w.rated = cpu
    w.nic = np.array([1.,2.5,5,10])[np.searchsorted([.54,.86,.96],nic)]
    w.stock = np.maximum(minima,np.c_[ram,disk])
    w.capacity = w.stock.astype(np.int64)*[2**30,10**9]-[3*2**29,8300000000]


def subscribers(r,w):
    m,s = w.m,w.s
    a,theta = r.uniform(.55,1),r.uniform(.2,.35)
    power = r.permutation(np.arange(1,s+1))**(-a)
    x = 3*m*((1-theta)/s+theta*power/power.sum())
    count = x.astype(int)
    count[np.lexsort((r.random(s),count-x))[:3*m-count.sum()]] += 1
    w.pop = count/(3*m)
    centers = fold(w.center[r.choice(w.g,s,p=w.p)]+r.normal(0,.12,(s,2)))
    # Rejection from uniform remaining slots, with exact weighted fallback for the last slots.
    scale = r.uniform(.15,.50,s)
    weights = .15+np.exp(-.5*(cdist(centers,w.user)/scale[:,None])**2)
    labels = r.permutation(np.repeat(np.arange(s),count))
    slots = np.arange(3*m)
    sub = np.empty(3*m,dtype=int)
    random = r.random((3*m,8,2))
    for i,service in enumerate(labels):
        left = 3*m-i
        for f,u in random[i]:
            j = int(f*left)
            if 1.15*u < weights[service,slots[j]//3]:
                break
        else:
            p = weights[service,slots[:left]//3]
            j = r.choice(left,p=p/p.sum())
        sub[slots[j]] = service
        slots[j] = slots[left-1]
    assert np.array_equal(np.bincount(sub,minlength=s),count)
    w.sub = sub.reshape(m,3)


def topology(r,w):
    n,g = w.n,w.g
    apgroup = np.repeat(np.arange(g),np.maximum(1,np.ceil(np.bincount(w.ug,minlength=g)/r.integers(280,441,g)).astype(int)))
    aps = fold(w.center[apgroup]+r.normal(0,.10,(len(apgroup),2)))
    w.na = len(aps)
    w.ag = apgroup
    w.ap = np.empty(w.m,dtype=int)
    for i in range(g):
        users = r.permutation(np.flatnonzero(w.ug==i))
        ids = np.flatnonzero(apgroup==i)
        slots = np.full(len(ids),512)
        for u,order in zip(users,cdist(w.user[users],aps[ids]).argsort(axis=1)):
            for j in order:
                if slots[j]:
                    slots[j] -= 1
                    w.ap[u] = ids[j]
                    break
            else:
                raise ValueError("AP capacity")
    w.radio = (.55*r.normal(size=w.m)+.45*r.normal(size=w.na)[w.ap]
               -2*(np.linalg.norm(w.user-aps[w.ap],axis=1)-.12))
    apnic = np.where(ndtr(.45*w.region_z[apgroup]+math.sqrt(1-.45**2)*r.normal(size=w.na)) < .65,2.5,5.)
    rates = np.r_[w.nic,apnic]
    loc = np.vstack([w.node,aps])
    owner = list(np.r_[w.ng,apgroup])+list(range(g))
    hub = len(loc)+np.arange(g)
    links = []
    def link(a,b,c):
        links.extend([(a,b,c),(b,a,c)])
    dist = cdist(w.center,w.center)
    totals = np.zeros(g)
    for i in range(g):
        devices = np.flatnonzero(np.r_[w.ng,apgroup]==i)
        totals[i] = rates[devices].sum()
        ns = math.ceil(len(devices)/r.integers(5,11))
        first = len(owner)
        owner.extend([i]*ns)
        sw = fold(w.center[i]+r.normal(0,.10,(ns,2)))
        distances = cdist(loc[devices],sw)
        use = np.zeros(ns)
        total = np.zeros(ns)
        for a in (-distances.min(axis=1)).argsort():
            j = (distances[a]+np.where(use==12,np.inf,0)).argmin()
            use[j] += 1
            total[j] += rates[devices[a]]
            link(devices[a],first+j,rates[devices[a]])
        for j in range(ns):
            speed = 10 if total[j] <= 25 else 25
            link(first+j,hub[i],speed)
            if r.random()<.15+.25*expit(w.region_z[i]):
                link(first+j,hub[dist[i].argsort()[1]],speed)
    cost = np.triu(dist*r.uniform(.85,1.15,(g,g)),1)
    tree = minimum_spanning_tree(cost+cost.T).toarray()
    for i in range(g):
        for j in range(i):
            if tree[i,j] or tree[j,i] or r.random()<.65*np.exp(-dist[i,j]/.45):
                link(hub[i],hub[j],(10,25,40)[np.searchsorted([40,100],max(totals[i],totals[j]))])
    costs = np.zeros((len(owner),)*2)
    ids = {}
    for i,(a,b,c) in enumerate(links):
        costs[a,b] = 10/c+r.random()*1e-10
        ids[a,b] = i
    pred = shortest_path(costs,directed=True,return_predecessors=True)[1]
    w.edges = np.array(links)
    w.owners = np.asarray(owner)
    w.paths = []
    for a in range(n+w.na):
        for b in range(n):
            j,path = b,[]
            while j != a:
                prev = pred[a,j]
                path.append(ids[prev,j])
                j = prev
            w.paths.append(path[::-1])
    w.port = np.array([min([links[e][2] for e in path],default=np.inf) for path in w.paths]).reshape(-1,n)
    w.ap_share = np.zeros((w.na,w.s))
    np.add.at(w.ap_share,(np.repeat(w.ap,3),w.sub.ravel()),1/(3*w.m))


def generate(seed,n=None,s=None):
    r = np.random.default_rng(seed)
    n,s = int(n or r.integers(20,51)),int(s or r.integers(8,21))
    assert 20<=n<=50 and 8<=s<=20
    g = (n+5)//6
    w = SimpleNamespace(n=n,s=s,g=g,seed=seed,m=n*int(r.integers(270,306)),
                        rate=.0095+.0001*(s-8)+.0005*r.random())
    w.center = r.uniform(.12,.88,(g,2))
    w.p = r.dirichlet(np.full(g,4.))
    w.ng = r.permutation(np.repeat(np.arange(g),1+r.multinomial(n-g,.7*w.p+.3*r.dirichlet(np.full(g,4.)))))
    w.ug = r.permutation(np.repeat(np.arange(g),r.multinomial(w.m,w.p)))
    w.node = fold(w.center[w.ng]+r.normal(0,.10,(n,2)))
    w.user = fold(w.center[w.ug]+r.normal(0,.12,(w.m,2)))
    w.region_z = r.normal(size=g)
    catalogue(r,w)
    machines(r,w)
    subscribers(r,w)
    topology(r,w)
    return w
