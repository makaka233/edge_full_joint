"""REBUILD199 materialised data products, matched to the same random system.

Product dimensions are reference means, before the existing marks for the
extent X and field density xi. Binary sizes for arrays and local data.
No new queues, queues outside the optimisation domain, or polling delays.
"""
import numpy as np
from simulation.world199 import make as base


def unprovisioned(seed, days=14):
    w=base(seed,days)
    # Each reference is a private asset. Hot subsets are included in disk.
    # Triple (stage, MiB per archival block, hot blocks, installed blocks).
    # E: graph feature tables and distinct representation dictionaries.
    # G: raw, calibration and reference layers. H: observations, history, maps.
    blocks = [(12,16,1024,8192), (13,8,2048,16384),
              (16,32,512,5632), (17,32,512,4096), (18,16,1024,8192),
              (19,26,512,6144), (20,26,512,4096), (21,13,1024,8192)]
    for i,size,hot,stored in blocks:
        w['ref_r'][i]=size*hot/1024
        w['ref_s'][i]=size*stored/1024
    scale=w['scale'][w['biz']]
    w['r']=scale*w['ref_r']
    w['s']=scale*w['ref_s']
    # A, F remain small-result workloads. B delivers one dense page.
    # C forwards eight candidates. D retrieves 64 full page vectors
    # and renders eight pages. E returns a 64-dimensional representation.
    # G uses four 16-bit bands, three 16-bit planes, one float32 surface.
    # H covers 13 levels, 8 time slices and a 4-step local forecast.
    mib=2**20
    products={
        3:2048**2,4:2048**2*2,
        6:8*4096*256*2,
        9:64*1030*128*2,10:8*1024**2,
        11:32768*128*4,12:32768*128*4,13:32768*64*4,
        16:2048**2*4*2,17:2048**2*3*2,18:2048**2*4,
        19:8*256**2*13*4,20:16*256**2*4,21:4*256**2*13*4,
    }
    for i,amount in products.items():
        w['data'][i]=amount/mib
    # Core demand is conditional on processing the product. The reference
    # operations and their caps stay fixed to isolate materialisation effects.
    # Recheck their implied in-memory bandwidth and supply in the same audit.
    return w


def make(seed,days=14):
    w=unprovisioned(seed,days)
    # Site engineering, before drawing any request. Use contracted business
    # proportions and a fully remote result, with the minimum available share.
    # Hotspot composition is unknown and can still violate this estimate.
    weight=np.exp(w['bias']-w['bias'].max())
    mean=(weight/weight.sum())@w['data'][w['offset'][1:]-1]
    peak=w['base']*w['sources']*(1+w['week_amp'])*(1+w['day_amp'])*1.25
    required=peak*mean*(8.*2**20/1e9)/.6
    nominal=w['nic_gbps'].copy()
    rates=np.array([1.,2.5,10.])
    line=np.maximum(nominal,rates[np.searchsorted(rates,required)])
    w['initial_nic']=nominal
    w['nic_gbps']=line
    w['contract']=required
    multiplicative=np.tile(line/nominal,2)
    w['bw'][:,:len(multiplicative)]*=multiplicative
    w['nominal_bw'][:len(multiplicative)]*=multiplicative
    return w


def interfaces(seed,days=14):
    """Control for the simultaneous change in hot assets and output formats."""
    w=make(seed,days)
    raw=base(seed,days)
    for k in ('r','s','ref_r','ref_s'):
        w[k]=raw[k]
    return w
