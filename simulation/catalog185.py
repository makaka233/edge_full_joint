"""Work accounting for a hierarchical visual search and verification study.

Training never reads the measurements as action scores. The table maps
service code and runtime to *work*; continuous resource sharing is in C++.
"""
import json
import numpy as np

from simulation.catalog184 import MEASUREMENT, library_support


def table185(*, quantile='median', eligibility=1., depth=3, candidates=4):
    if not 0.<=eligibility<=1. or not 1<=depth<=128 or not 1<=candidates<=128:
        raise ValueError('invalid workload')
    if quantile not in ('median','p25','p75'):
        raise ValueError('invalid statistic')
    data=json.loads(MEASUREMENT.read_text('utf-8'))
    support=library_support(seed=185331)
    output=np.ones((32,8),dtype=float)
    for i in range(8,32):
        d=16<<(i%4)
        ns=np.asarray([data['statistics'][str(d)][b]['cpu_ns_per_distance'][quantile]
                       for b in data['backends']])
        if len(ns)!=3 or not np.isfinite(ns).all() or ns.min()<=0.:
            raise ValueError('invalid benchmark data')
        duration=ns[0]*(1.-eligibility)+eligibility*ns[support[i]]
        # Normalized core-second demand at a 2.1 reference. The reference
        # 3072 cancels exactly, and is never a speed class.
        actual=2.10*128*16/d*duration
        fixed=768.+(720. if i<16 else 0.)
        searches=depth if i<24 else candidates
        output[i]=(fixed+searches*actual)/(fixed+3072.*(3 if i<24 else 4))
    return output
