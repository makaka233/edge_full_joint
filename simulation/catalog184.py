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


def table184(fraction=1.,seed=184331):
    """Effective cost / reference work. Fraction selects eligible calls.

    Use CPU-time medians, never convert QueryThreadCycleTime to elapsed
    time. A normalized worker at 2.10 has the measured host's throughput
    by definition. Using this rate for other hardware is an assumption.
    """
    if not 0<=fraction<=1:
        raise ValueError('invalid eligible fraction')
    report=json.loads(MEASUREMENT.read_text('utf8'))
    support=library_support(seed)
    output=np.ones_like(support,dtype=np.float64)
    for i in range(8,32):
        d=16 << (i%4)
        timings=np.array([report['statistics'][str(d)][b]['cpu_ns_per_distance']['median']
                          for b in report['backends']])
        if timings.shape!=(3,) or not np.isfinite(timings).all() or not (timings>0.).all():
            raise ValueError('invalid measured operator timings')
        # A descriptor concatenates d/16 adjacent cell vectors. The 128
        # candidate distances per descriptor use the same inner loop as
        # the microbenchmark. Fusing P must not accelerate P.
        latency=(1.-fraction)*timings[0]+fraction*timings[support[i]]
        op_work=2.10*latency*128*(16./d)
        fixed=768.+(720. if i<16 else 0.)
        output[i]=(fixed+op_work)/(fixed+3072.)
    return output
