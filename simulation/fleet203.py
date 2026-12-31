"""Resource and subscription model of a heterogeneous analytics portfolio.

All arrays use the units of world203. Execution time is a scenario model,
not a throughput claim for a production device.
"""
import numpy as np
from scipy.spatial.distance import cdist
from simulation.world203 import _stream, _ou, _network


def portfolio(seed, days, w):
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
