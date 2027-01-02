"""Operator-level service time and demand-first capacity planning (DESIGN_D.md)."""
import numpy as np
from scipy.special import ndtr
from simulation.world203 import _network, _ou, _stream
from simulation.world207 import catalog as records, GIB

RELATIONS = dict(passage=1, recommend=0, neighbourhood=0, routing=0,
                 forecast=0, entity=0, fraud=0, translation=1, deduplication=0, point_cloud=0)
SCALE = .7+.6*ndtr(.28*.30/np.sqrt(2.))
HEADROOM = np.exp(.25*1.281551565545-.25**2/2)


def catalog(seed):
    w = records(seed)
    rng = _stream(seed, 801)
    idx = [i+RELATIONS[name] for i, name in zip(w['offset'],w['names']) if name in RELATIONS]
    vertices = np.zeros_like(w['entries'])
    vertices[idx] = w['entries'][idx]
    if not (vertices[idx]>0).all():
        raise ArithmeticError('missing relation table')
    edges = np.rint(vertices*rng.uniform(1615685872/111059956,61859140/2449029,len(vertices))).astype(np.int64)
    csr = 8*(vertices+(vertices>0))+12*edges
    shards = np.maximum(1,np.ceil(vertices/2449029)).astype(int)
    w['s'] += csr/GIB
    w['r'] += (csr+24*vertices)/GIB
    row_bytes = 2*w['width']*w['views']
    selected = w['out_rows']*(w['entries']>0)
    read = selected*row_bytes
    scan = w['touched']*w['views']*(w['width']//8+8)
    # Only dense projection / interaction kernels change backend. Non-matrix
    # local transforms count as host work on either architecture.
    host = np.zeros_like(w['ops'])
    d, n = w['width'], w['rows']
    for kind, count in [('fft',5*n*d*np.log2(d)),('range',2*w['touched']*d),
                        ('expand',w['out_rows']*d),('lookup',w['touched']*d),
                        ('reduce',n*d),('align',3*n*d),('cross',n*d)]:
        mask = w['op']==kind
        host[mask] = count[mask]/1e9
    dense = w['ops']-host
    if np.min(dense)<-1.e-10:
        raise ArithmeticError('operator accounting')
    w.pop('reference_seconds')
    w.update(vertices=vertices,edges=edges,csr=csr,shards=shards,
             graph_gflop=20*edges/shards/1.e9, dense_gflop=np.maximum(0.,dense),
             host_gflop=host, pages=selected*((row_bytes+4095)//4096),
             local_bytes=read, memory_s=2*read*1.1235e-10+scan*1.6007e-10)
    return w


def devices(seed, count):
    rng = _stream(seed,802)
    z = rng.standard_normal((count,8))
    feature = ndtr(.7*z[:,:1]+np.sqrt(.51)*z[:,1:])
    t, memory, disk, port, free, space, kernel = feature.T
    accel = rng.random(count)<.5
    physical = np.where(accel,8.*2**np.floor(memory*2),16.*2**np.floor(memory*3))
    drive = np.floor(disk*3).astype(int)
    volume = 250.*2**drive
    dram = np.where(accel,34.,53.1*(81.8/53.1)**t)
    host = np.where(accel,109.,699.*(1001/699)**t)
    graph = np.minimum(dram/10,np.where(accel,3.12,14.6*(23.3/14.6)**t))
    return dict(accelerated=accel,physical_ram=physical,disk_gb=volume,
                ram=physical*(.68+.22*free),ssd=volume*(1e9/GIB)*(.65+.25*space),
                nic=np.array([1.,2.5,5.,10.])[np.floor(4*port).astype(int)],
                port=port,host_rate=host,graph_rate=graph,dram=dram,
                matrix_rate=np.where(accel,6700.*(7900/6700)**kernel,host),
                iops=1000.*np.array([230.,400.,500.])[drive],
                sequential=1e6*np.array([2900.,3100.,3500.])[drive])


def work(w,h):
    read = np.maximum(w['pages'][:,None]/h['iops'],w['local_bytes'][:,None]/h['sequential'])
    return (w['memory_s'][:,None]+read+w['graph_gflop'][:,None]/h['graph_rate']+
            w['dense_gflop'][:,None]/h['matrix_rate']+w['host_gflop'][:,None]/h['host_rate'])


def provision(seed, w, base):
    """Count each host once, never use its notional tenant as a policy input."""
    off = w['offset'][:-1]
    R, S = [np.add.reduceat(w[k],off) for k in ('r','s')]
    need = base.sum(0)*SCALE*HEADROOM
    h = devices(seed, len(base))
    def block(h):
        cost = np.add.reduceat(work(w,h),off,axis=0)
        fit = (R[:,None]<=h['ram']) & (S[:,None]<=h['ssd'])
        return cost,fit
    cost,fit = block(h)
    typical = np.median(cost,axis=1)
    left = need.copy()
    def account(cost,fit):
        for t,f in zip(cost.T,fit.T):
            candidates = (left>0)&f
            if candidates.any():
                k = np.argmax(np.where(candidates,left*typical**2/t,-1.))
                left[k] = max(0.,left[k]-.775/t[k])
            if not left.any():
                break
    # Largest common-capacity hosts last, to preserve scarce options.
    order = np.argsort(fit.sum(0),kind='stable')
    account(cost[:,order],fit[:,order])
    if np.any(R>=64*.90) or np.any(S>=1000.*1e9/GIB*.90):
        raise ValueError('catalog exceeds support of host capacity')
    extra = _stream(seed,803)
    while left.any():
        unit = devices(int(extra.integers(0,2**63)),1)
        account(*block(unit))
        h = {k:np.r_[v,unit[k]] for k,v in h.items()}
    return h


def generate(seed, days=1):
    if not isinstance(days,int) or days<1:
        raise ValueError(days)
    from simulation.world207 import generate as source
    # Reuse the complete external draw at the access sites, including the
    # demand history. Extra supply sites inject no new subscriber traffic.
    access = source(seed,days)
    w = catalog(seed)
    h = provision(seed,w,access['base'])
    n0,n = len(access['ram']),len(h['ram'])
    rng = _stream(seed,804)
    parent = rng.integers(n0,size=n-n0)
    region = np.r_[access['region'],access['region'][parent]]
    xy = np.vstack([access['xy'],access['xy'][parent]+rng.normal(0,2,(len(parent),2))])
    fabric = _network(seed,h['port'],xy,h['nic'])
    frames = 288*days
    regional = _ou(_stream(seed,703),frames,90.,5.,int(region.max())+1)
    cpu = .60+.35*ndtr(.6*regional[:,region]+.8*_ou(_stream(seed,805),frames,60.,5.,n))
    links = region[np.r_[np.arange(n),np.arange(n),fabric['edge'][:,0]]]
    bw = (.60+.35*ndtr(.6*regional[:,links]+.8*_ou(_stream(seed,806),frames,45.,5.,len(links))))*fabric['nominal_bw']
    for k in ('active','periods'):
        w[k] = access[k]
    for k,axis in [('users',0),('subs',0),('base',0),('demand',1),('scale',1)]:
        value = access[k]
        pads = [(0,0)]*value.ndim
        pads[axis]=(0,n-n0)
        w[k] = np.pad(value,pads,constant_values=int(k=='scale'))
    return dict(**w,**h,**fabric,region=region,xy=xy,work=np.ascontiguousarray(work(w,h)),
                cpu=np.ascontiguousarray(cpu),bw=np.ascontiguousarray(bw))
