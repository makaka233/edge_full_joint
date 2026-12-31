"""Distinct, sampled service families. No stored systems, fitted policies or traces."""
from __future__ import annotations
import numpy as np
from scipy.spatial.distance import cdist
from scipy.special import softmax
from simulation.mixed200 import make as substrate
from simulation.world199 import _stream, _ou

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
                (128,2,1,.5,.65,0,16*4/2**20))),
        (.008, ((74,2,vox*2*2048/1024,vox*2*32768/1024,.25,0,vox*2),
                (608,4,3,1.5,.85,1,vox*3*2),
                (92,2,1,.5,.35,0,vox))),
        (.004, ((120,2,24,24,.25,0,4096*4*4/2**20),
                (205,3,8,96,.55,0,1024**2*4/2**20))),
        (.008, ((132,2,cube*4*4096/1024,cube*4*32768/1024,.35,0,cube*8),
                (316,4,2,1,.75,0,256*128*64*4/2**20),
                (104,2,1,.25,.4,0,256*128*4/2**20))),
    )


def _select(seed,profile):
    rng=_stream(seed,301)
    order=rng.permutation(12)
    expanded=int(rng.integers(9,13))
    if profile not in ('eight','diversity'):
        raise ValueError(profile)
    return order[:8 if profile=='eight' else expanded]


def make(seed,days=1,profile='diversity'):
    # Physical draws independent of the sampled service identities.
    w=substrate(seed,days)
    old_result=w['data'][w['offset'][1:]-1]
    extra=_more()
    rows=np.asarray([stage for _,chain in extra for stage in chain])
    work,cap,ram,disk,frac,tensor,output=rows.T
    rng=_stream(seed,302)
    new_scale=rng.uniform(.8,1.2,len(extra))
    scale=np.r_[w['scale'],new_scale]
    sizes=np.repeat(new_scale,[len(chain) for _,chain in extra])
    alpha=frac+rng.uniform(-.1,.1,len(frac))
    factor=1.+3.*(tensor[:,None]*(w['sku']>=10))
    seconds=.001*work[:,None]*(alpha[:,None]/(factor*w['v_cpu'])+
                  ((1.-alpha)*sizes)[:,None]/w['v_mem'])
    reference=dict(ref_work=.001*work,p=cap,ref_r=ram,ref_s=disk,
                   r=ram*sizes,s=disk*sizes,alpha=alpha,
                   data=output,tensor=tensor.astype(np.int32),work=seconds)
    inputs=np.r_[w['inputs'],[a for a,_ in extra]]
    cuts=np.r_[w['offset'],len(w['p'])+np.cumsum([len(c) for _,c in extra])]
    ids=_select(seed,profile)
    ix=np.concatenate([np.arange(cuts[b],cuts[b+1]) for b in ids])
    for key,values in reference.items():
        w[key]=np.ascontiguousarray(np.concatenate((w[key],values))[ix])
    lengths=np.diff(cuts)[ids]
    w.update(offset=np.r_[0,np.cumsum(lengths)].astype(np.int32),
             biz=np.repeat(np.arange(len(ids),dtype=np.int32),lengths),
             scale=scale[ids],inputs=inputs[ids],family=ids.astype(np.int32),
             names=np.array(list('ABCDEFGHIJKL'))[ids])

    # Preserve all regional intensity draws, using disjoint random streams
    # per service. Conditional relative odds between common services are
    # identical across the matched catalogue sizes.
    totals=w['demand'].sum(2)
    t,n=totals.shape
    bias=_stream(seed,303).normal(0.,.5,12)
    spatial=np.linalg.cholesky(np.exp(-cdist(w['xy'],w['xy'])/w['demand_km']))
    z=np.stack([_ou(_stream(seed,310+int(b)),t,w['demand_hours'],.25,n)@spatial.T
                for b in ids],axis=-1)
    share=softmax(bias[ids]+w['demand_sd']*z,axis=-1)
    w['bias']=bias[ids]
    w['demand']=np.ascontiguousarray(totals[:,:,None]*share)

    # Site contracting uses expected mix of the twelve supported products,
    # before drawing which are active. Both comparisons have identical NICs.
    # Last product sizes A..H as defined in the full substrate.
    final=np.r_[old_result,[chain[-1][-1] for _,chain in extra]]
    peak=w['base']*w['sources']*(1+w['week_amp'])*(1+w['day_amp'])*1.25
    need=peak*(softmax(bias)@final)*(8.*2**20/1e9)/.6
    speeds=np.array([1.,2.5,10.])
    selected=np.maximum(w['initial_nic'],speeds[np.searchsorted(speeds,need)])
    mult=np.tile(selected/w['nic_gbps'],2)
    w['bw'][:,:2*n]*=mult
    w['nominal_bw'][:2*n]*=mult
    w.update(nic_gbps=selected,contract=need)
    return w


def eight(seed,days=1):
    return make(seed,days,'eight')
