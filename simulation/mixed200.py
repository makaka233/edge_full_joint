"""Paired archive and operator contracts for the mixed-fleet comparison.

Only the complete system is scored. Inputs, outputs, fabric, offered
transactions and clocks match the initial REBUILD200 reference.
"""
import numpy as np
from simulation.world199 import _stream
from simulation.world200 import make as reference, SPECS

# Documented base clocks, current DDR population limited by installed DIMMs.
SILVER = np.array([[12, 8, 4000, 2.0], [10, 8, 4000, 2.7]])


def make(seed, days=1):
    w=reference(seed,days)
    rng=_stream(seed,202)
    n=len(w['ram'])
    # Twelve CPU models with equal marginal probability. Reuse the original
    # Ice Lake D draw unless the additional draw selects a Silver system.
    flag=rng.integers(len(SPECS)+len(SILVER),size=n)
    amx=flag>=len(SPECS)
    w['sku'][amx]=flag[amx]
    count,channels,rate,base=SILVER[flag[amx]-len(SPECS)].T
    lanes=np.minimum(channels,w['physical_ram'][amx]/16.)
    bw=lanes*rate*8.e-3/count
    w['cpu'][:,amx]*=count/w['nominal_cpu'][amx]
    for k,v in [('nominal_cpu',count),('channels',lanes),('clock',base),
                ('v_cpu',base/2.),('gbps_core',bw),('v_mem',bw/(4*2933*8.e-3/16))]:
        w[k][amx]=v
    # C: eight descriptor sets and the observed query, passed with keypoints.
    # D: page tensors for late interaction. E: two distinct graph fields.
    # F: 4096 candidate vectors x 768 FP32. SSD and RAM are held
    # on the retrieval side; the ranking stage hosts its own model.
    size=w['scale'][w['biz']]
    w['data'][14]=4096*768*4/2**20
    # Reading the extra fields contributes memory traffic, not free FLOPs.
    extra=np.zeros(22)
    extra[[14,15]]=w['data'][14]-1.
    # G and H report change/anomaly against a second aligned field.
    # Independent immutable reference tiles are local to the last operator.
    # Contrary to replicating the raw archive at each stage, only the first
    # and last stage need data libraries. Intermediate operators use weights.
    for stage,blocks,block_mib in [(18,8192,2048**2*4/2**20),
                                   (21,8192,4*256**2*13*4/2**20)]:
        # Co-registered anchors for the same 512 spatial keys as raw data.
        w['ref_r'][stage] += 512*block_mib/1024
        w['ref_s'][stage] += blocks*block_mib/1024
        w['r'][stage]=w['ref_r'][stage]*size[stage]
        w['s'][stage]=w['ref_s'][stage]*size[stage]
        extra[stage]=block_mib
    # E: separate source and target features in the graph aggregation.
    # Both are read by stage 12. Only the source travels from stage 11.
    # No duplicate transfer, single 64-d output.
    w['ref_r'][12]=32768*128*4*1024/2**30
    w['ref_s'][12]=32768*128*4*8192/2**30
    w['r'][12]=w['ref_r'][12]*size[12]
    w['s'][12]=w['ref_s'][12]*size[12]
    extra[12]=w['data'][11]
    # BF16 tensor kernels only, not scalar transforms, index lookups, or
    # whole applications. 4x arithmetic speed-up is a scenario assumption.
    # The scalar/memory fraction, per-job parallel caps and water filling
    # still apply. Every stage can execute on any CPU.
    matrix=np.zeros(22,dtype=bool)
    matrix[[0,3,5,8,10,12,15,17,20,21]]=True
    factor=1.+3.*(matrix[:,None] & amx)
    a=w['alpha'][:,None]
    ref=w['ref_work'][:,None]
    w['work']=np.ascontiguousarray(ref*(a/(factor*w['v_cpu'])+
                      (1.-a)*size[:,None]/w['v_mem'])+
                      extra[:,None]*2**20/(w['gbps_core']*1.e9))
    w['tensor']=matrix.astype(np.int32)
    return w
