"""REBUILD200 coupled processor, operand and hot data model.
Fabric, deployment capacities and external streams stay paired to the current
physical reference.  No throughput, placement or delay filter on a system.
"""
import numpy as np
from simulation.world199 import _stream
from simulation.products199 import interfaces

# Cores, channels, MT/s, base GHz, all-core turbo GHz. One row per base
# SKU in Intel's Ice Lake D overview, not an empirical frequency histogram.
SPECS = np.array([
    [10,3,2667,2.0,2.5], [8,3,2933,2.2,2.7], [8,3,2667,1.9,2.4],
    [4,3,2667,2.4,2.9], [4,3,2400,2.0,2.5], [20,4,2933,2.0,2.4],
    [16,4,2933,2.0,2.4], [12,4,2667,1.8,2.1], [8,4,2667,2.1,2.6],
    [4,4,2667,1.9,2.4],
])


def make(seed, days=1):
    w = interfaces(seed, days)
    rng = _stream(seed, 201)
    n = len(w['ram'])
    sku = rng.integers(len(SPECS), size=n, dtype=np.int32)
    cores, channels, rate, base, turbo = SPECS[sku].T
    # 16 GiB modules or fully populated channels. Linear scaling of
    # compute and streaming portions separately. Matched reference
    # 2.0 GHz, 4x2933/16 lanes per core, not a GHz to instructions mapping.
    lanes = np.minimum(channels, w['physical_ram']/16.)
    clock = rng.uniform(base, turbo)
    cpu_index = clock / 2.
    bandwidth = lanes * rate * 8.e-3 / cores  # decimal GB/s/core
    mem_index = bandwidth / (4*2933*8.e-3/16)
    w['cpu'] *= cores / w['nominal_cpu']
    w.update(sku=sku, nominal_cpu=cores.copy(), clock=clock, channels=lanes,
             v_cpu=cpu_index, v_mem=mem_index, gbps_core=bandwidth)
    a = w['alpha'][:,None]
    size = w['scale'][w['biz']]
    seconds = w['ref_work'][:,None] * (a/cpu_index+(1-a)*size[:,None]/mem_index)
    w['work'] = np.ascontiguousarray(seconds)

    # A downstream matcher requires both the query and the candidate
    # records. Reference feature counts are means, not upper limits.
    query = 2048*(256*2+2*4)
    w['data'][5] = query/2**20
    w['data'][6] = (query+8*2048*(256*2+2*4))/2**20
    w['data'][8] = 20*128*2/2**20
    w['data'][9] = w['data'][8]+64*1030*128*2/2**20
    # Materialised raw regional products, distinct from inference weights.
    # Both services store a set of raw tiles. A 512-tile active footprint
    # is a workload hypothesis. Private copies on SSD include the hot data.
    for stage, tiles in ((16,5632),(19,6144)):
        w['ref_r'][stage] = 512*w['data'][stage]/1024
        w['ref_s'][stage] = tiles*w['data'][stage]/1024
        w['r'][stage] = w['ref_r'][stage]*size[stage]
        w['s'][stage] = w['ref_s'][stage]*size[stage]
    return w
