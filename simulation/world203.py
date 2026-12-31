"""Online generator for the REBUILD203 physical comparison.

All streams start afresh for an independent system. A longer observation
horizon appends frames without drawing new static capacities or modifying
the earlier frames. Future frames are simulator inputs, not policy inputs.
"""
from __future__ import annotations

import numpy as np
from scipy.sparse.csgraph import dijkstra
from scipy.spatial import Delaunay
from scipy.spatial.distance import cdist
from scipy.special import ndtr


# Reference transactions, in stage order. The table specifies distribution
# centres, not pre-generated environments or measurements of a specific SKU.
# (core-ms, parallelism, RAM GiB, private SSD GiB, compute fraction centre)
_OPERATIONS = (
    (420, 3, 3, 2, .75), (80, 2, 12, 16, .25),                        # A
    (260, 2, .5, .25, .75), (720, 4, 1, .5, .75), (160, 2, 2, 1.5, .75),  # B
    (400, 4, 1, .5, .75), (64, 2, 20, 148, .25), (176, 2, 16, 112, .5),  # C
    (56, 2, 1, .5, .75), (20, 2, 16, 48, .25), (100, 2, 20, 160, .5),    # D
    (80, 2, 16, 164, .25), (424, 4, 12, 12, .5), (100, 2, 10, 72, .25),  # E
    (60, 2, 18, 152, .25), (320, 4, 20, 20, .75),                   # F
    (110, 2, 6, 176, .25), (832, 4, 2, 1, .75), (170, 2, 3, 12, .5),     # G
    (80, 2, 8, 160, .25), (200, 2, 2, 1, .75), (400, 4, 4, 3, .75),     # H
)


def _stream(seed, key):
    return np.random.Generator(np.random.PCG64(np.random.SeedSequence(seed, spawn_key=(key,))))


def _ou(rng, steps, tau, dt, width):
    """Stationary unit-variance Gaussian process, even on the first frame."""
    a = np.exp(-dt / tau)
    z = rng.standard_normal((steps, width))
    z[1:] *= np.sqrt(1.0 - a * a)
    for k in range(1, steps):
        z[k] += a * z[k - 1]
    return z


def _demand(seed, days, xy, span):
    n = len(xy)
    r = _stream(seed, 40)
    sources = r.integers(320, 641, n)
    day_amp, week_amp = r.uniform(.1, .3), r.uniform(.03, .12)
    day_phase, week_phase = r.uniform(0., 2 * np.pi, 2)
    sigma = r.uniform(.3, .8)
    tau = r.uniform(2., 36.)  # hours
    ell = span * r.uniform(.05, .30)  # km
    spatial = np.linalg.cholesky(np.exp(-cdist(xy, xy) / ell))
    frames = 96 * days
    hours = (np.arange(frames) + .5) / 4
    cycle = ((1. + day_amp * np.cos(2 * np.pi * hours / 24 + day_phase))
             * (1. + week_amp * np.cos(2 * np.pi * hours / 168 + week_phase)))
    z = _ou(_stream(seed, 41), frames, tau, .25, n) @ spatial.T
    return dict(sources=sources, regional_activity=cycle[:,None]*(1+.25*np.tanh(z)),
                demand_hours=tau, demand_km=ell, day_amp=day_amp, week_amp=week_amp,
                day_phase=day_phase, week_phase=week_phase,demand_sd=sigma)


def _network(seed, q, xy, nic):
    """Rows 0:n = outbound NICs, n:2n = inbound NICs, then directed
    links in edge order.
    Each row of routes is a resource incidence vector, not a hop counter.
    """
    n = len(xy)
    rng = _stream(seed, 20)
    triangles = Delaunay(xy).simplices
    adjacent = np.stack([triangles, np.roll(triangles, 1, axis=1)], axis=2)
    edges = np.unique(np.sort(adjacent.reshape(-1, 2), axis=1), axis=0)
    a, b = edges.T
    km = np.linalg.norm(xy[a] - xy[b], axis=1) * rng.uniform(1.1, 1.5, len(edges))
    backbone = np.where(rng.random(len(edges)) < (q[a] + q[b]) / 2, 10., 2.5)
    # Paired directions have the same nominal capacity but their own
    # time-varying background traffic. GB/s and GiB/s are never conflated.
    gbps = np.r_[nic, nic, backbone, backbone]
    edge = np.vstack([edges, edges[:, ::-1]])
    link = np.full((n, n), -1, dtype=np.int32)
    link[tuple(edge.T)] = 2 * n + np.arange(len(edge))
    length = np.zeros((n, n))
    length[a, b] = length[b, a] = km
    dist, prev = dijkstra(length, directed=True, return_predecessors=True)
    if not np.isfinite(dist).all():
        raise ValueError("Delaunay graph disconnected")

    routes = np.zeros((n, n, len(gbps)), dtype=np.int32)
    for src in range(n):
        start = src
        for dst in range(n):
            if src == dst:
                continue
            routes[src, dst, src] = 1
            routes[src, dst, n + dst] = 1
            j = dst
            while j != start:
                k = prev[start, j]
                if k < 0 or link[k, j] < 0:
                    raise ValueError("invalid shortest path")
                routes[src, dst, link[k, j]] = 1
                j = k
    prop = dist * (1000. / 2.0e8)
    return dict(edge=edge, edge_km=np.r_[km, km], nominal_bw=gbps * (1.e9 / (8 * 2**20)),
                routes=routes, prop=prop)


# I point registration, J volume segmentation, K route and map,
# L sensor-array processing. Reference transaction payloads in MiB.
# Work in reference core-ms, cap in cores, working set and installed
# data in GiB. Independent compute/memory mixture and tensor operation.
def _more():
    points=65536
    desc=points*(33+3)*4/2**20
    vox=128**3/2**20
    cube=256*128*16/2**20
    return (
        (.375, ((215,3,1,.75,.65,0,desc),
                (182,2,desc*1536/1024,desc*12288/1024,.25,0,points*6*4/2**20),
                (128,2,1,.5,.65,0,0))),
        (.008, ((74,2,vox*2*2048/1024,vox*2*32768/1024,.25,0,vox*2),
                (608,4,3,1.5,.85,1,vox*3*2),
                (92,2,1,.5,.35,0,0))),
        (.004, ((120,2,24,24,.25,0,4096*4*4/2**20),
                (205,3,8,96,.55,0,0))),
        (.008, ((132,2,cube*4*4096/1024,cube*4*32768/1024,.35,0,cube*8),
                (316,4,2,1,.75,0,256*128*64*4/2**20),
                (104,2,1,.25,.4,0,0))),
    )



# Physical cores, channels, MT/s, base GHz. Frequency is a relative
# arithmetic index only. Tensor kernels have a separate scenario factor.
DEVICES = np.array([
    [10,3,2667,2.0], [8,3,2933,2.2], [8,3,2667,1.9],
    [4,3,2667,2.4], [4,3,2400,2.0], [20,4,2933,2.0],
    [16,4,2933,2.0], [12,4,2667,1.8], [8,4,2667,2.1],
    [4,4,2667,1.9], [12,8,4000,2.0], [10,8,4000,2.7],
    [24,8,4400,2.0], [32,8,4400,2.1]
])


def _archive(rows):
    """Reference data products. Bytes converted once to GiB resident/MiB sent.

    Cold partitions are installed but not transmitted. The request selects
    only from indexed hot data. No fixed affinity, added wait or buffer.
    """
    Gi=2**30
    Mi=2**20
    # Document fields, text windows, keypoints, page tokens, graph, ANN,
    # imagery, forecast, registration, voxel, route, array. One slice shape
    # per interface. API fields consumed by distinct successor operations.
    arrays = {
        0: (8192,768,4), 2:(2048,2048,2), 3:(2048,2048,2),
        5:(65536,36,4), 6:(4,65536,36,4),
        8:(4096,128,2), 9:(128,1030,128,2),
        11:(32768,128,4), 12:(32768,128,4), 14:(8192,768,4),
        16:(2048,2048,4,2), 17:(2048,2048,3,2),
        19:(8,256,256,13,4), 20:(16,256,256,4,4),
        22:(65536,36,4), 23:(65536,6,4),
        25:(128,128,128,2), 26:(128,128,128,3,2),
        28:(1024,1024,4,4), 30:(256,128,16,8), 31:(256,128,64,4)
    }
    payload=np.array([np.prod(arrays[i]) if i in arrays else 0 for i in range(len(rows))])
    rows[:,6]=payload/Mi
    # Records resident in distinct operators. Sizes based on table rows
    # times precision and dimensions. Hot keys and full installed corpus
    # are not two copies in storage.
    assets = {
        0: (8_000_000,768*2), 1:(8_000_000,768*4),
        2: (2048,2048*2048*2), 4:(16_000_000,1024),
        5: (2048,65536*36*4),6:(20_000_000,512),7:(8192,65536*6*4),
        9: (65536,1030*128*2),10:(10_000_000,1024*2),
        22:(4096,65536*6*4),24:(8192,65536*6*4),
        25:(4096,128**3*2),27:(8192,128**3),
        29:(1024,1024*1024*4*4),32:(2048,256*128*64*2)
    }
    for i,(count,size) in assets.items():
        rows[i,2]=count*size/Gi
        rows[i,3]=max(rows[i,3],rows[i,2])


def _materialized(w, rows, indices, size):
    """Native (uncompressed) application assets, explicit per-call kernels.

    The processor service time is an estimate from operation counts. Never
    use a deployment, a latency target, or a rollout to construct products.
    """
    # One hot and one installed array per operator. E already holds its
    # CSR, attributes and label vectors. G already contains two dates.
    Gi=2**30
    # A unquantised front index, B paired real/imaginary coefficients,
    # C keypoint descriptors, D page embeddings, F BF16 search codes,
    # H 3-hourly inputs, I FP32 spatial descriptors, J volume and label,
    # K vertex costs, L complex sensor cubes and calibration maps.
    store={
        0:8_000_000*768*4,
        2:2048*2048*2048*2*2,
        6:20_000_000*512*2,
        9:65536*1030*128*4,
        19:90*8*1440*721*13*4,
        22:2048*65536*36*4,
        25:4096*128**3*4,
        27:8192*128**3*2,
        29:1536*1024*1024*4*4,
        30:4096*256*128*16*8,
        32:2048*256*128*64*4,
    }
    # F uses a secondary table of independent 128-dimensional ranking
    # features. Partition by item identity over a 20M-item hot catalogue.
    store[14]=20_000_000*768*2
    store[15]=20_000_000*2*128*4
    for i,b in store.items():
        rows[i,2]=b/Gi
        rows[i,3]=max(rows[i,3],rows[i,2])
    # Representation at the API follows the selected precision.
    rows[2,6]=2048*2048*2*2/2**20
    rows[9,6]=128*1030*128*4/2**20
    rows[25,6]=128**3*4/2**20
    # Kernel signature: sequential MiB touched, matrix multiply in
    # units of 2*1024**3 operations, scalar work (reference core ms).
    # Operators on different products do not have a common split point.
    spec=np.array([
        [128,24,60],[1024,0,32],
        [1024,0,32],[128,32,64],[128,0,40],
        [512,0,80],[512,0,48],[128,24,60],
        [64,2,20],[1024,0,32],[192,20,60],
        [1024,0,40],[192,32,60],[128,0,32],
        [1536,0,60],[256,24,72],
        [1024,0,36],[256,32,64],[256,0,40],
        [1024,0,40],[256,16,36],[128,16,40],
        [192,24,48],[1024,0,32],[128,0,64],
        [1024,0,40],[256,32,64],[192,0,48],
        [1024,0,48],[192,16,60],
        [512,0,64],[192,24,56],[256,0,44]
    ],dtype=float)
    read,ops,cost=spec[indices].T
    # Projection of the per-core streaming bandwidth at populated-channel
    # throughput. Matrix speed scale relative to CPU FP32 effective throughput.
    bw=4*2933*8.e-3/16*w['v_mem']*.65
    arithmetic=64.0*w['v_cpu']*np.where(w['sku']>=12,8.,1.)
    reads=(read*size*2**20)[:,None]/(bw*1e9)
    multiply=(ops*2*1024**3)[:,None]/(arithmetic*1e9)
    scalar=cost[:,None]*.001/w['v_cpu']
    w.update(scan_mib=read*size,mat_gflop=ops*2*1024**3/1.e9,scalar_ms=cost)
    ref=read*2**20/(4*2933*8.e-3/16*.65*1e9)+ops*2*1024**3/64e9+cost*.001
    rows[indices,0]=ref*1000
    rows[indices,4]=1-read*2**20/(4*2933*8.e-3/16*.65*1e9)/ref
    rows[indices,5]=ops>0
    return reads+multiply+scalar


def _services(seed, w, ids, profile):
    more = _more()
    desc = 2048*520/2**20
    pages = 20*128*2/2**20
    mid = [.5,0,4,4,0,desc,9*desc,0,pages,pages+64*1030*128*2/2**20,0,
           16,16,0,12,0,32,24,0,26,4,0]
    tensor = np.isin(np.arange(22),[0,3,5,8,10,12,15,17,20,21])
    rows = np.vstack([np.c_[_OPERATIONS,tensor,mid],
                      [stage for _,chain in more for stage in chain]])
    cuts = np.r_[0,2,5,8,11,14,16,19,22,22+np.cumsum([len(c) for _,c in more])]
    v,e=111059956,1615685872
    items=40_000_000
    rows[11:16,2]=np.array([v*128+4*e+8*(v+1),v*128*2,v*64,
                            items*768,items*2*128*2])/2**30
    if profile in ('distributed','archive','hybrid','native'):
        # Two dates of co-registered multispectral scenes, one per endpoint.
        tile=10980**2*4*2/2**30
        rows[[16,18],2]=25*tile
        rows[[16,18],3]=200*tile
        # 90 days at 6h intervals and an independent daily climatology.
        grid=1440*721*13*4/2**30
        rows[[19,21],2]=[360*grid,365*grid]
        rows[[19,21],3]=[1460*grid,365*grid]
    base=rows[:,6].copy()
    if profile in ('archive','hybrid','native'):
        _archive(rows)
    extra=np.maximum(0.,rows[:,6]-base)
    extra=extra+np.r_[0.,extra[:-1]]
    rows[:,3]=np.maximum(rows[:,3],rows[:,2])
    indices=np.concatenate([np.arange(cuts[b],cuts[b+1]) for b in ids])
    work,p,r,s,alpha,kernel,mid=rows[indices].T
    inputs=np.r_[np.array([48,256,320,4,8,8,8,32])/1024.,[a for a,_ in more]]
    lengths=np.diff(cuts)[ids]
    scale=_stream(seed,30).uniform(.8,1.2,12)[ids]
    size=np.repeat(scale,lengths)
    factor=1+3*kernel[:,None]*(w['sku']>=10)
    latency=.001*work[:,None]*(alpha[:,None]/(factor*w['v_cpu'])+
                            ((1-alpha)*size)[:,None]/w['v_mem'])
    latency+=extra[indices,None]*2**20/(w["v_mem"]*(4*2933*8.e-3/16)*1e9)
    if profile=='hybrid':
        # Uncompressed block search in the selected partition. A descriptor
        # request probes one partition, not the complete resident index.
        # Traffic inside DRAM is separate from the API payload on the wire.
        scan=np.zeros(len(rows))
        scan[[1,6,9,14,23]]=rows[[1,6,9,14,23],2]/16
        latency+=scan[indices,None]*size[:,None]*2**30/(w['v_mem']*(4*2933*8.e-3/16)*1e9)
    if profile=='native':
        latency=_materialized(w,rows,indices,size)
        work,p,r,s,alpha,kernel,mid=rows[indices].T
    w.update(offset=np.r_[0,np.cumsum(lengths)].astype(np.int32),
             biz=np.repeat(np.arange(len(ids)),lengths), scale=scale,
             ref_work=.001*work,work=latency,p=p,r=r*size,s=s*size,
             data=mid,inputs=inputs[ids],family=ids,alpha=alpha,tensor=kernel)


def make(seed: int, days: int = 1, profile="distributed") -> dict:
    """Generate a system. Units: seconds, core-seconds, GiB of installed
    data, MiB of traffic, MiB/s, km and requests/s. nominal_cpu is cores,
    physical_ram GiB and disk_gb decimal GB. Scalars are length-one arrays.
    The external arrival clock uses 900 s frames. Resource frames last 300 s.
    """
    if not isinstance(days, (int, np.integer)) or days <= 0:
        raise ValueError("days must be a positive integer")
    if profile=='association':
        from simulation.association203 import associated
        return associated(seed,days)
    if profile in ('fabric0','fabric1'):
        from simulation.fabric203 import fabric
        return fabric(seed,days,int(profile[-1]))
    if profile in ("sized","diverse"):
        from simulation.fleet203 import sized
        return sized(seed,days,diverse=profile=="diverse")
    if profile in ("abstract","separated"):
        from simulation.fleet203 import abstract
        return abstract(seed,days,profile=="separated")
    if profile=="products":
        from simulation.fleet203 import products
        return products(make(seed,days,"portfolio"))
    if profile=="matched":
        from simulation.fleet203 import calibrated
        return calibrated(make(seed,days,"portfolio"))
    if profile=="portfolio":
        from simulation.fleet203 import portfolio
        return portfolio(seed,days,make(seed,days,'native'))
    rng = _stream(seed, 10)
    n = int(rng.integers(22, 43))
    density = rng.uniform(.04, .25)
    span = np.sqrt(n / density)
    xy = rng.uniform(0., span, (n, 2))
    q = rng.uniform(.25, .75, n)
    if profile not in ("distributed","clean","archive","hybrid","native"): raise ValueError(profile)
    memory = 16. * (2 + rng.binomial(4, q))
    disk = 240. * 2**rng.binomial(3, q)
    nic = np.array([1., 2.5, 10.])[rng.binomial(2, q)]
    ram_fraction = rng.uniform(.8, .9, n)
    sku=_stream(seed,11).integers(12,size=n)
    if profile in ('hybrid','native'):
        # Two procurement families. No device is tied to a stage.
        fleet=_stream(seed,13)
        fast=fleet.random(n)<fleet.uniform(.35,.65)
        sku=fleet.integers(10,size=n)
        sku[fast]=fleet.integers(12,14,size=fast.sum())
    cores,channels,rate,clock=DEVICES[sku].T
    mem=np.minimum(channels,memory/16.)*rate/cores
    w=dict(q=q,density=density,xy=xy,span=span,nominal_cpu=cores,sku=sku,
           physical_ram=memory,ram_fraction=ram_fraction,ram=ram_fraction*memory,
           disk_gb=disk,ssd=disk*(1.e9/2**30),nic_gbps=nic,
           v_cpu=clock/2.,v_mem=mem/(4*2933/16))
    w.update(_network(seed,q,xy,nic))
    catalogue=_stream(seed,301)
    ids=catalogue.permutation(12)[:catalogue.integers(9,13)]
    _services(seed,w,ids,profile)
    w.update(_demand(seed,days,xy,span))
    t=96*days
    terminals=w['sources']
    r=_stream(seed,401)
    take=r.uniform(1/8,1/4,12)
    frequency=r.uniform(.008,.012,12)
    contracts=np.stack([_stream(seed,410+b).binomial(terminals,take[b]) for b in range(12)],1)
    baseline=contracts*frequency
    activity=w['regional_activity']
    spatial=np.linalg.cholesky(np.exp(-cdist(w['xy'],w['xy'])/w['demand_km']))
    field=np.stack([_ou(_stream(seed,430+int(b)),t,w['demand_hours'],.25,n)@spatial.T
                    for b in ids],axis=-1)
    rates=baseline[:,ids][None,:,:]*activity[:,:,None]*(1+w['demand_sd']*np.tanh(field))
    w.update(terminals=terminals,subscriptions=contracts[:,ids].astype(np.int32),
             subscribe_p=take[ids],call_hz=frequency[ids],baseline=baseline[:,ids],
             demand=np.ascontiguousarray(rates))
    cpu_tau = rng.uniform(30., 180., n)
    bw_tau = rng.uniform(15., 120., len(w["nominal_bw"]))
    frames = 288 * days
    w.update(cpu_minutes=cpu_tau, bw_minutes=bw_tau,
             cpu=cores * (.7 + .2 * ndtr(_ou(_stream(seed, 51), frames, cpu_tau, 5., n))),
             bw=w["nominal_bw"] * (.6 + .4 * ndtr(
                 _ou(_stream(seed, 52), frames, bw_tau, 5., len(bw_tau)))))
    result = {key: np.ascontiguousarray(value, dtype=np.int32 if np.asarray(value).dtype.kind in "iu"
                                      else np.float64) for key, value in w.items()}

    result['names']=np.array(list('ABCDEFGHIJKL'))[ids]
    return result
