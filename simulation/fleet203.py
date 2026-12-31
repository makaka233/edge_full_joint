"""Resource and subscription model of a heterogeneous analytics portfolio.

All arrays use the units of world203. Execution time is a scenario model,
not a throughput claim for a production device.
"""
import numpy as np
from scipy.spatial.distance import cdist
from simulation.world203 import _stream, _ou, _network


def portfolio(seed, days, w, generated=False):
    n=len(w['ram'])
    devices=_stream(seed,601)
    # A random mix of servers with two different compute/memory ratios.
    # No stage is bound to an architecture. Both support all workflows.
    wide=devices.random(n)<devices.uniform(.35,.65)
    lanes=np.where(wide,12,devices.choice([4,8],n))
    core=np.where(wide,16.,32.)
    clock=np.where(wide,3.,2.1)
    nominal=lanes*np.where(wide,4800.,4400.)*8e-3
    gbps=nominal*.65/core
    # Same 16 GiB module population per active channel. Both fleet
    # families have independent storage and a full-duplex access port.
    memory=16.*lanes
    disk=480.*2**devices.binomial(2,w['q'])
    nic=devices.choice([2.5,10.],n)
    fabric=_network(seed,w['q'],w['xy'],nic)
    w['bw']*=fabric['nominal_bw']/w['nominal_bw']
    w.update(fabric)
    w['cpu']*=core/w['nominal_cpu']
    w.update(physical_ram=memory,ram=memory*w['ram_fraction'],disk_gb=disk,
             ssd=disk*(1.e9/2**30),nic_gbps=nic,nominal_cpu=core,
             sku=np.where(wide,9124,6430),channels=lanes,v_cpu=clock/2.,
             v_mem=nominal/core/(4*2933*8.e-3/16),gbps_core=gbps)

    # Independently drawn subscriptions. Product penetration, active users,
    # and service intensity are separate random variables. No fixed total,
    # no coupling to whether a product fits an individual host.
    r=_stream(seed,602)
    ids=w['family']
    take=r.beta(3,13,12)[ids]
    preference=r.beta(take*32,(1-take)*32,(n,len(ids)))
    contracts=r.binomial(w['terminals'][:,None],preference)
    baseline=contracts*w['call_hz']
    regional=w['regional_activity']
    innovation=np.linalg.cholesky(np.exp(-cdist(w['xy'],w['xy'])/w['demand_km']))
    field=np.stack([_ou(_stream(seed,430+int(b)),96*days,w['demand_hours'],.25,n)@innovation.T
                    for b in ids],axis=-1)
    demand=baseline[None,:,:]*regional[:,:,None]*(1+w['demand_sd']*np.tanh(field))
    w.update(subscribe_p=take,local_p=preference,subscriptions=contracts,
             baseline=baseline,demand=demand)

    if generated:
        out=calibrated(w)
        out={k:np.ascontiguousarray(v,dtype=np.int32 if np.asarray(v).dtype.kind in 'iu' else np.float64)
             for k,v in out.items()}
        out['names']=np.array([f'S{j:02d}' for j in ids])
        return out

    # Size of the indexed population relative to a 10k-terminal domain.
    # Only data assets scale with the covered population. Query tensors
    # and number of candidate records returned by each search stay fixed.
    # Compute a search block from a fraction of the actual resident index.
    pop=w['terminals'].sum()/10000.
    idx=np.repeat(ids,np.diff(w['offset']))
    stage=np.arange(len(idx))-w['offset'][w['biz']]
    # Catalogues vs constant-size transforms, identified by product API.
    records=~np.isin(10*idx+stage,[11,30,61,71,91,111])
    expansion=np.where(records,pop,1.)
    w['r']*=expansion
    w['s']=np.maximum(w['s']*expansion,w['r'])
    w['ref_r']=w['r']/w['scale'][w['biz']]
    w['ref_s']=w['s']/w['scale'][w['biz']]
    # For an index scan, probes grow with sqrt(number of records). For
    # fixed-size windows and checkpoint weights only the hot assets vary.
    search=np.isin(10*idx+stage,[1,21,31,50,81])
    w['scan_mib'][search]*=np.sqrt(pop)
    # AVX arithmetic scenario and AMX kernels only. 50% of 32 FP32 ops/cycle
    # for the former and 25% of 1024 BF16 ops/cycle for the latter.
    arithmetic=clock*np.where(wide,16.,256.)
    read=w['scan_mib'][:,None]*2**20/(gbps*1e9)
    mat=w['mat_gflop'][:,None]/arithmetic
    scalar=w['scalar_ms'][:,None]*.001/w['v_cpu']
    w.update(work=read+mat+scalar)
    return {k:np.ascontiguousarray(v,dtype=np.int32 if v.dtype.kind in 'iu' else v.dtype)
            for k,v in w.items()}


def calibrated(w):
    """Common BF16 1024-cube kernel and published streaming throughput.

    Per-core sustained rates are architecture transfers, not local timings.
    See P203-9 for the figure coordinates, units and transfer limitations.
    """
    zen = w['sku'] == 9124
    # Fig. 2, solid oneDNN bars. Axis lengths in source PDF coordinates.
    gflops = np.where(zen, (371.6451-245.5454)*5000/(370.2364-245.5454),
                      (755.2213-651.1454)*60000/(767.7636-651.1454))
    measured = gflops / np.where(zen,16.,56.)
    clock = np.where(zen,3.,2.1)
    chip = measured * clock / np.where(zen,4.5,2.0)
    arithmetic = np.minimum(chip, clock*np.where(zen,64.,1024.))
    # STREAM Triad socket GB/s. The 4-channel configuration is a projection.
    bw = np.where(zen,266.,419./2 * w['channels']/8) / w['nominal_cpu']
    read = w['scan_mib'][:,None]*2**20/(bw*1.e9)
    multiply = w['mat_gflop'][:,None]/arithmetic
    scalar = w['scalar_ms'][:,None]*.001/w['v_cpu']
    w.update(gbps_core=bw,mat_rate=arithmetic,work=np.ascontiguousarray(read+multiply+scalar))
    return w


def products(w):
    """Dense work of a request from the shapes of its application tensors.

    Only replaces the ungrounded count of independent 1024-cube calls.
    Resident data, scan work, link payloads and demand do not depend on D.
    """
    def encoder(tokens):
        # 12 layers, q/k/v/out and two expansion projections, two attention products.
        d=768
        return 12*(24*tokens*d*d + 4*tokens*tokens*d)

    def block(points,d):
        return 4*points*d*(4*d)  # d -> 4d -> d

    def residual(side,channels):
        return 2*2*side**2*9*channels**2  # pair of 3x3 convolutions

    # Family, local stage -> multiply/add FLOPs per nominal request.
    ops={
        (0,0):2*encoder(512),                  # two text windows
        (1,1):residual(2048//2,64),           # spectral maps
        (2,2):block(4*65536,192),             # four sets of matching features
        (3,0):encoder(512),                   # page query
        (3,2):block(128*1030,128),            # page token scoring
        (4,1):block(32768*10,128),           # neighbourhood messages
        (5,1):block(8192,768),                # reranking
        (6,1):encoder((512//16)**2),          # fused multispectral crop
        (7,1):8*residual(256,64),             # time slices
        (7,2):residual(256,128),              # field refinement
        (8,0):block(65536,384),               # point descriptors
        (9,1):encoder((128//16)**3),          # volume patches
        (10,1):residual(1024,64),             # spatial cost map
        (11,1):2*256*128*64*27*32*32,         # 3D array convolution
    }
    values=[ops.get((int(b),j),0) for b,count in zip(w['family'],np.diff(w['offset']))
            for j in range(count)]
    assert np.array_equal(np.array(values)>0, w['mat_gflop']>0)
    w['mat_gflop']=np.asarray(values,dtype=float)/1.e9
    # Process a physical block of records rather than a fixed scan cost for
    # unrelated data products. The rates and all resource supplies stay fixed.
    family=w['family'][w['biz']]
    stage=np.arange(len(family))-w['offset'][w['biz']]
    ids=10*family+stage
    pop=w['terminals'].sum()/10000.
    scale=w['scale'][w['biz']]
    # A fixed document corpus and a fixed FFT grid are not per-user records.
    # Their counts are independent of the number of client terminals.
    for key, hot in [(1,21015324*768*4), (10,2048**3*8)]:
        pick=ids==key
        w['r'][pick]=hot/2**30
        w['s'][pick]=w['r'][pick]
    w['data'][ids==10]=2048**2*8/2**20
    # A fixed index and a tenant index; only the latter scales with the
    # population. E reads sampled neighbours, H reads a week.
    for key, partitions in [(1,64),(50,16*np.sqrt(pop))]:
        pick=ids==key
        w['scan_mib'][pick]=w['r'][pick]*1024/partitions
    blocks={
        10:64*2048**2*8, 21:2**20*512*2, 31:4096*1030*128*4,
        40:32768*25*10*128*2, 60:16*1024**2*13*2*2,
        70:7*8*1440*721*13*4, 81:256*65536*36*4,
        90:64*128**3*4, 100:64*1024**2*4*4, 110:32*256*128*16*8
    }
    for key, size in blocks.items():
        w['scan_mib'][ids==key]=size/2**20
    w['ref_r']=w['r']/scale
    w['ref_s']=w['s']/scale
    return calibrated(w)


def abstract(seed, days, separated=False):
    """One random system. No catalogue, application identifiers or outcome filter."""
    from simulation.world203 import _demand
    from scipy.special import ndtr as ndtr_local
    rng=_stream(seed,10)
    n=int(rng.integers(22,43))
    span=np.sqrt(n/rng.uniform(.04,.25))
    xy=rng.uniform(0.,span,(n,2))
    q=rng.uniform(.25,.75,n)
    rng.binomial(4,q)
    rng.binomial(3,q)
    rng.binomial(2,q)
    share=rng.uniform(.8,.9,n)
    # Preserve the original demand, hardware and background streams by key.
    cpu_tau=rng.uniform(30.,180.,n)
    net=_network(seed,q,xy,np.ones(n))
    bw_tau=rng.uniform(15.,120.,len(net['nominal_bw']))
    frames=288*days
    d=_stream(seed,301)
    ids=d.permutation(12)[:d.integers(9,13)]
    b=len(ids)
    g=_stream(seed,720)
    counts=g.integers(2,4,b)
    off=np.r_[0,np.cumsum(counts)]
    biz=np.repeat(np.arange(b),counts)
    # Randomised stratified marginal for the range of tenant footprints.
    # No host, demand or solution information is consulted here.
    ram=24.+88.*(g.permutation(b)+g.random(b))/b
    storage=ram*g.uniform(2.,6.,b)
    # Latent reference data volume. Neither operation type binds to a host.
    block=g.uniform(1.,3.,b)
    dense=g.uniform(64.,224.,b)
    entry=g.uniform(16.,256.,b)/1024
    stage_ram=[]; stage_disk=[]; read=[]; mat=[]; scalar=[]; widths=[]; data=[]
    for i,count in enumerate(counts):
        # Each service has an ordering of data and arithmetic work.
        # Assign each share independently. The maxima can coincide.
        stream=g.dirichlet(np.full(count,.5))
        math=g.dirichlet(np.full(count,.5))
        assets=g.dirichlet(np.ones(count))
        resident=(stream+assets)/2
        stage_ram.extend(ram[i]*resident)
        stage_disk.extend(ram[i]*resident+(storage[i]-ram[i])*assets)
        read.extend(block[i]*1024*stream)
        mat.extend(dense[i]*math)
        scalar.extend(g.uniform(24.,64.,count))
        widths.extend(g.integers(2,5,count))
        data.extend(block[i]*g.uniform(4.,16.,count-1))
        data.append(0.)
    if separated:
        # Deployment units follow the access and transform boundaries of
        # the abstract API. Either order is possible. No hardware IDs enter.
        role=_stream(seed,721)
        for i,count in enumerate(counts):
            s=slice(off[i],off[i+1])
            access=role.permutation(count)<role.integers(1,count)
            # Reduce or transform a working block, transferring its interface
            # representation. Dense input/output processing is part of GEMM.
            def fractions(mask):
                weights=role.uniform(.5,1.5,count)*mask
                return weights/weights.sum()
            chunks=fractions(access)
            transforms=fractions(~access)
            cold=role.dirichlet(np.full(count,2.))
            hot=(chunks+cold)/2
            stage_ram[s]=ram[i]*hot
            stage_disk[s]=ram[i]*hot+(storage[i]-ram[i])*cold
            # One 2--4 GiB working block including both inputs of a binary
            # aggregate. Access code also has scalar work. Transform stages
            # access their local objects, including the interface arrays.
            tiles=block[i]+1.
            read[s]=(tiles*1024*chunks+128*transforms)
            mat[s]=dense[i]*transforms
            widths[s]=np.where(access,2,role.integers(2,5,count))
            data[off[i]:off[i+1]-1]=tiles*role.uniform(4.,12.,count-1)
    w=dict(q=q,xy=xy,ram_fraction=share,nominal_cpu=np.ones(n),ram=share.copy(),
           cpu=.7+.2*ndtr_local(_ou(_stream(seed,51),frames,cpu_tau,5.,n)),
           bw=net['nominal_bw']*(.6+.4*ndtr_local(_ou(_stream(seed,52),frames,bw_tau,5.,len(bw_tau)))),
           nominal_bw=net['nominal_bw'],offset=off,biz=biz,inputs=entry,
           p=np.asarray(widths,float),data=np.asarray(data),r=np.asarray(stage_ram),
           s=np.asarray(stage_disk),scan_mib=np.asarray(read),mat_gflop=np.asarray(mat),
           scalar_ms=np.asarray(scalar),family=ids)
    r=_stream(seed,401)
    r.uniform(1/8,1/4,12)
    w['call_hz']=r.uniform(.008,.012,12)[ids]
    w.update(_demand(seed,days,xy,span))
    w['terminals']=w['sources']
    return portfolio(seed,days,w,generated=True)


def sized(seed,days,*,diverse=False):
    """Dimension the random infrastructure before drawing a scored trace.

    The catalogue and regional demand law are independent of hardware sizing.
    No future arrival, trial placement score, delay or learning signal is read.
    """
    from scipy.special import ndtr
    w=abstract(seed,days,True)
    lo=w['offset'][:-1]
    regions=len(w['ram'])
    # BF16 payload for a batch undergoing one or more square transforms.
    # F=2*n*k*k per transform and B=2*n*k. Rounded to a whole number of rows.
    g=_stream(seed,722)
    widths=16*g.integers(128,257,len(lo))
    for b,(start,end) in enumerate(zip(lo,w['offset'][1:])):
        ids=start+np.flatnonzero(w['mat_gflop'][start:end])
        k=int(widths[b])
        rows=max(1,round(1e9*w['mat_gflop'][ids].sum()/(2*k*k*len(ids))))
        data=2*rows*k/2**20
        w['data'][start:end-1]=data
        w['mat_gflop'][ids]=2*rows*k*k/1.e9
        w['scan_mib'][ids]=2*data+2*k*k/2**20
    if diverse:
        # Vary hot-asset composition, not total RAM, disk, or work. The
        # streaming and transform steps both serve independent active data.
        # Cold data remain attached to their original stages.
        mix_rng=_stream(seed,741)
        for b,(l,h) in enumerate(zip(lo,w['offset'][1:])):
            ops=w['mat_gflop'][l:h]
            stream=np.where(ops==0.,w['scan_mib'][l:h],0.)
            alpha=mix_rng.uniform(.25,.75)
            shares=alpha*stream/stream.sum()+(1.-alpha)*ops/ops.sum()
            hot=w['r'][l:h].sum()*shares
            w['s'][l:h]+=hot-w['r'][l:h]
            w['r'][l:h]=hot
    # Absolute envelope of the conditional intensity, not of Poisson counts.
    peak=w['baseline'].sum(0)*(1+w['day_amp'])*(1+w['week_amp'])*1.25*(1+w['demand_sd'])
    ingress=float(peak@w['inputs'])*8*2**20/1.e9
    access=next(speed for speed in (10.,25.,50.) if speed*.6>ingress)
    # Initial sites and additional service hosts are generated without
    # consulting request marks, hotspots, or the results of either policy.
    supply=_stream(seed,723)
    ram=np.add.reduceat(w['r'],lo)
    disk=np.add.reduceat(w['s'],lo)
    xy=w['xy'].tolist()
    q=w['q'].tolist()
    hardware=list(zip(w['sku'],w['channels'],w['ram_fraction'],w['disk_gb']))
    mix=supply.uniform(.35,.65)
    # Provisioning proof only. Occupancy is never installed in the simulator.
    # Each service gets a positive fraction of capacity on one or more
    # complete instances in this packing. Unrelated services can share a host.
    def size():
        sku,ch,frac,gb=map(np.array,zip(*hardware))
        zen=sku==9124
        core=np.where(zen,16.,32.)
        w.update(sku=sku,channels=ch,nominal_cpu=core,physical_ram=16.*ch,
          ram_fraction=frac,ram=16.*ch*frac,disk_gb=gb,ssd=gb*1e9/2**30,
          v_cpu=np.where(zen,3.,2.1)/2.,v_mem=ch*np.where(zen,4800.,4400.)*8e-3/core/(4*2933*8.e-3/16))
        calibrated(w)
        if diverse:
            # Analyst-specified heterogeneity sensitivity, not per-service
            # preferences. All stages share the same three host measurements.
            # Reset the stream to retain each earlier host when sizing grows.
            eff=_stream(seed,742).uniform(.8,1.2,(len(core),3))
            clock=np.where(zen,3.,2.1)
            w['gbps_core']=np.minimum(w['gbps_core']*eff[:,0],
                                      ch*np.where(zen,4800.,4400.)*.008/core)
            w['mat_rate']=np.minimum(w['mat_rate']*eff[:,1],clock*np.where(zen,64.,1024.))
            w['v_cpu']=w['v_cpu']*eff[:,2]
            w['work']=np.ascontiguousarray(
                w['scan_mib'][:,None]*2**20/(w['gbps_core']*1.e9)
                +w['mat_gflop'][:,None]/w['mat_rate']
                +w['scalar_ms'][:,None]*.001/w['v_cpu'])
        cpu=.7*core
        mem=w['ram'].copy()
        vol=w['ssd'].copy()
        work=np.add.reduceat(w['work'],lo,axis=0)
        support=np.zeros_like(work)
        for b in np.argsort(-np.maximum(ram/np.median(mem),disk/np.median(vol))):
            left=max(peak[b],1.e-12)
            fit=(ram[b]<=mem)&(disk[b]<=vol)
            for j in np.argsort(-cpu/work[b]):
                if not fit[j] or cpu[j]<=0:continue
                served=min(left,cpu[j]/work[b,j])
                mem[j]-=ram[b]
                vol[j]-=disk[b]
                cpu[j]=max(0.,cpu[j]-served*work[b,j])
                support[b,j]=served
                left-=served
                if left<=1.e-10:break
            else:return None
        return support
    support=size()
    while support is None:
        site=supply.integers(regions)
        xy.append((w['xy'][site]+supply.normal(0.,.02,2)).tolist())
        q.append(supply.uniform(.25,.75))
        zen=supply.random()<mix
        hardware.append((9124 if zen else 6430,12 if zen else 8,
                         supply.uniform(.8,.9),480.*2**supply.binomial(2,q[-1])))
        support=size()
    n=len(xy)
    # Verify the proof independently of the incremental residual counters.
    footprint=support>0
    work=np.add.reduceat(w['work'],lo,axis=0)
    if not (np.all(footprint.any(1)) and np.all(ram@footprint<=w['ram']+1e-8)
            and np.all(disk@footprint<=w['ssd']+1e-8)
            and np.all((support*work).sum(0)<=.7*w['nominal_cpu']+1e-8)
            and np.allclose(support.sum(1),peak,atol=1e-8,rtol=0)):
        raise ValueError('whole-service sizing certificate failed')
    xy=np.array(xy)
    q=np.array(q)
    nic=np.full(n,access)
    if diverse:
        # Locally provisioned optics. Same site factor as link equipment,
        # independent endpoint draws. No hardware or demand matching.
        nic=np.maximum(nic,np.where(_stream(seed,743).random(n)<q,25.,10.))
    net=_network(seed,q,xy,nic)
    speed=net['nominal_bw']*8*2**20/1e9
    speed[2*n:]=np.maximum(access,np.where(speed[2*n:]<5,10.,25.))
    net['nominal_bw']=speed*(1e9/(8*2**20))
    w.update(net)
    frames=288*days
    tau=_stream(seed,724)
    w.update(xy=xy,q=q,nic_gbps=nic,
        cpu=w['nominal_cpu']*(.7+.2*ndtr(_ou(_stream(seed,51),frames,tau.uniform(30,180,n),5.,n))),
        bw=w['nominal_bw']*(.6+.4*ndtr(_ou(_stream(seed,52),frames,tau.uniform(15,120,len(speed)),5.,len(speed)))))
    w['demand']=np.pad(w['demand'],((0,0),(0,n-regions),(0,0)))
    w['supply_audit']=dict(regions=regions,hosts=n,peak_rps=float(peak.sum()),
        peak_core_s=float((support*work).sum()),min_core_s=float(.7*w['nominal_cpu'].sum()),
        ingress_upper_gbps=ingress,min_link_gbps=float(.6*speed.min()),whole_cover=True)
    return w
