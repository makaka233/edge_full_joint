"""Generate one new, independent abstract system. All units are explicit."""
from pathlib import Path
import hashlib
import json
import numpy as np
from scipy.sparse.csgraph import minimum_spanning_tree, shortest_path
from scipy.spatial.distance import cdist

ROOT = Path("runs/results/REBUILD197")
CAL = Path("configs/REBUILD197")
MI = 2**20
FIRST = [0,3,6,9,12,15,18,20,22]


def catalogue():
    tx = json.loads((CAL/'domain/local.json').read_text())
    cores = json.loads((CAL/'domain/corepair.json').read_text())
    stages, pair = tx["stages"], cores["stages"]
    assert len(stages)==len(pair)==22
    assert all(m["name"]==p["name"] for m,p in zip(stages,pair))
    def col(key):
        return np.array([x[key] for x in stages])
    # Fixed deployment binaries plus nonshared resident working data.
    # Data scales describe independent partitions, not repeated work per query.
    resident = col("resident_mib").astype(float)
    resident[7] *= 16          # one named collection per exact full search
    resident[[9,11]] *= 64    # each ID selects a separate full graph
    local = resident.copy()
    local[15] *= 512*256      # 2:1 raster extent, one non-overlapping 2x2 tile group
    resident[15] = 0
    engine = np.full(22,128.)  # uncompressed private runtime per stage, MiB
    image = local + engine
    wall = np.array([[c['wallE'], c['wallP']] for c in pair])
    # Charge measured CPU consumption when parallel. Clock ratio represents
    # platform performance, not a different pre-selected placement order.
    speed=col('wall1')/col('wall4')
    par=np.where(speed>1,np.clip(col('cpu4')/col('wall4'),1,4),1.)
    wall*=np.maximum(1,par/np.maximum(1,speed))[:,None]
    out=col('out_bytes')/1e6
    wall[15:18]*=4
    out[15:18]*=4
    scratch=col('working_mib').astype(float)
    scratch[15:18]+=out[15:18]*1e6/MI
    return dict(mem=resident+engine, disk=image, image=image, par=par,
                scratch=scratch, out=out,
                inputs=np.array(tx['inputs'])/1e6, wall=wall,
                archive=stages[21]['persist_bytes']/1e6, tile=4*local[15]*MI/(512*256)/1e6)


def generate(filename, seed, frames, n=None, intensity=1., wired=1., samecpu=False,
             *, hardware_law="joint"):
    topology, hardware, users, motion, jitter, warm = [
        np.random.default_rng(s) for s in np.random.SeedSequence(seed).spawn(6)]
    if n is None:
        n=int(hardware.integers(24,41))
    c=catalogue()
    # Do not use system identity, performance or action quality to select
    # a machine. V3 is only for exact reproduction of the rejected panel.
    if hardware_law=="joint":
        size=hardware.integers(4,17,n)
        family=hardware.integers(0,2,n)
        # Virtual edge allocations. Vary memory and NVMe per vCPU across and
        # within deployments. Interpolate in log-space, not between three SKUs.
        ram_ratio=np.exp(hardware.uniform(np.log(2.),np.log(8.),n))
        disk_ratio=np.exp(hardware.uniform(np.log(37.5),np.log(59.375),n))
        ram=np.floor(size*ram_ratio*1024)-4096
        disk=np.floor(size*disk_ratio*1e9/MI)-24576
        # Discrete Ethernet ports, not continuous PHY categories or CPU tiers.
        # Wired payload is an independently provisioned share of line rate.
        port=hardware.choice([125.,312.5,1250.,3125.],n)
        nic=port*hardware.uniform(.70,.97,n)*wired
    elif hardware_law=="v3":
        count=hardware.multinomial(n-8,[.4,.4,.2]);count[2]+=8
        size=hardware.permutation(np.repeat([4,8,16],count))
        family=hardware.integers(0,2,n)
        ram=size*4096-4096
        disk=size*37500*1e6/MI-24576
        nic=np.select([size==4,size==8],[312.5,1250.],default=3125.)*wired
    else:
        raise ValueError("unknown hardware law")
    if samecpu: family[:]=1
    cpu=c["wall"][:,family]
    # Connected spatial fabric. Each host has an on-site ingress and egress.
    xy=topology.uniform(0,140,(n,2))
    km=cdist(xy,xy)
    graph=minimum_spanning_tree(km).toarray()>0
    for j in range(n):
        graph[j,km[j].argsort()[1:int(topology.integers(3,6))]]=True
    graph |= graph.T.copy()
    delays,pred=shortest_path((.00004+km/200000.)*graph,return_predecessors=True)
    capacities=list(nic)+list(nic)
    idx={};edges=[]
    for j,k in zip(*np.where(np.triu(graph,1))):
        cap=(topology.choice([312.5,1250.,3125.])*topology.uniform(.70,.97)*wired
             if hardware_law=="joint" else max(nic[j],nic[k]))
        idx[j,k]=len(capacities);idx[k,j]=len(capacities)+1
        capacities.extend([cap,cap]);edges.append([int(j),int(k),cap])
    # Persistent population, variable registered service sources per area.
    # Active sessions are a fraction of registrations, with service-specific
    # intensity. Source ids for different services need not be disjoint people.
    nominal=np.array([400,320,600,540,410,360,72,48])
    per_active=np.array([.04,.03,.04,.035,.04,.04,.08,.05])
    daily_phase=motion.uniform(0,2*np.pi,(8,1))
    center=users.uniform(0,140,(8,2))
    density=users.normal(0,.42,n)
    city=users.lognormal(0,.28,(8,1))
    spatial=density-.5*(cdist(center,xy)/65.)**2
    volume=nominal[:,None]*np.exp(spatial)/np.exp(spatial).mean(axis=1,keepdims=True)
    population=users.poisson(intensity*volume*city)
    state=motion.normal(size=(8,n));common=motion.normal(size=(1,n))
    bg=jitter.normal(size=n)
    observed=[];future=[];supply=[]
    for f in range(-24,frames):
        state=.96*state+np.sqrt(1-.96**2)*motion.normal(size=(8,n))
        common=.97*common+np.sqrt(1-.97**2)*motion.normal(size=(1,n))
        logits=-2.45+.6*np.sin(2*np.pi*f/288+daily_phase)+.58*state+.35*common
        active=motion.binomial(population,1/(1+np.exp(-logits)))
        rates=active*per_active[:,None]
        bg=.94*bg+np.sqrt(1-.94**2)*jitter.normal(size=n)
        if f<0:
            observed.append(warm.poisson(300*rates))
        else:
            future.append(rates);supply.append(size*(.5+.5/(1+np.exp(-bg))))
    with filename.open('w',encoding='ascii',newline='\n') as out:
        def emit(*args):
            out.write(" ".join(str(x) for x in args)+"\n")
        emit(seed,n,frames)
        for key in ('mem','disk','image','par','out','inputs','scratch'):
            emit(*c[key])
        for vec in (ram,disk,size,family,nic,*cpu):
            emit(*vec)
        emit(len(capacities));emit(*capacities)
        for j in range(n):
            for k in range(n):
                route=[];m=k
                while m!=j:
                    p=pred[j,m]
                    route.append(idx[p,m]);m=p
                if j!=k:route=[j]+route[::-1]+[n+k]
                emit(delays[j,k],len(route),*route)
        for v in observed: emit(*v.ravel())
        for cap,rates in zip(supply,future):
            emit(*cap);emit(*rates.ravel())
        emit(c["archive"],c["tile"])
    total=np.sum(future,axis=(0,2))/frames
    meta=dict(seed=seed,n=n,frames=frames,intensity=intensity,wired=wired,
              size=size.tolist(),class_id=family.tolist(),ram_mib=ram.tolist(),
              disk_mib=disk.tolist(),registered=population.tolist(),xy_km=xy.tolist(),
              edges=edges,mean_rps=total.tolist(),per_active=per_active.tolist(),
              average_cores=np.mean(supply,axis=0).tolist(),
              nominal=nominal.tolist(),cpu=cpu.tolist(),cap_MBps=capacities,
              catalogue={k:np.asarray(v).tolist() for k,v in c.items()},
              sha256=hashlib.sha256(filename.read_bytes()).hexdigest())
    meta.update(hardware_law=hardware_law,nic_MBps=nic.tolist())
    if hardware_law=="joint":meta['port_MBps']=port.tolist()
    filename.with_suffix('.meta').write_text(json.dumps(meta),encoding='utf8')
    return meta
