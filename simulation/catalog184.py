"""Measured operator cost ratios with explicit synthetic workload assumptions.

A node runs one of eight library builds. A build can have a specialized
descriptor kernel, an auto-vectorized one, or a portable scalar fallback.
The assignment is randomized once independently of every deployment.
"""
import json
from pathlib import Path

import numpy as np

MEASUREMENT = Path(__file__).resolve().parent/'edge184'/'operators.json'


def library_support(seed=184331):
    rng=np.random.default_rng(seed)
    data=np.zeros((32,8),dtype=int)
    for first in (8,16,24):
        # A crossed experiment: equal marginal support per build and version.
        # IDs do not encode a quality order. The unoptimized backend is 0.
        rows,cols=rng.permutation(8),rng.permutation(8)
        pattern=rng.permutation([0,0,0,0,1,1,2,2])
        data[first:first+8]=pattern[(rows[:,None]+cols[None,:])%8]
    return data


def table184(fraction=.8,seed=184331):
    if not 0<=fraction<=1:
        raise ValueError('invalid accelerated work share')
    if fraction==0.:
        return np.ones((32,8),dtype=float)
    report=json.loads(MEASUREMENT.read_text('utf8'))
    support=library_support(seed)
    output=np.ones_like(support,dtype=np.float64)
    for i in range(8,32):
        d=16 << (i%4)
        timings=np.asarray(report['median_cycles'][str(d)],dtype=float)
        if timings.shape!=(3,) or not np.isfinite(timings).all() or not (timings>0.).all():
            raise ValueError('invalid measured operator timings')
        ratio=timings[support[i]]/timings[0]
        # Geometric standardization is unchanged, including the 720 cycles
        # embedded in the fused 2920-cycle P+I phase.
        share=fraction*(2200./2920. if i<16 else 1.)
        output[i]=1.-share+share*ratio
    return output
