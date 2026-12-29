"""Uniform production build versus a mixed-runtime sensitivity study."""
import json
import numpy as np
from simulation.catalog185 import MEASUREMENT, table185


def table187(*,runtime="compiler",quantile="median",candidates=2):
    if runtime=="mixed":
        return table185(quantile=quantile,candidates=candidates)
    if runtime not in ("compiler","avx2") or quantile not in ("median","p25","p75") or not 1<=candidates<=128:
        raise ValueError("invalid production operator profile")
    report=json.loads(MEASUREMENT.read_text("utf8"))
    backend=report["backends"][1 if runtime=="compiler" else 2]
    result=np.ones((32,8),dtype=float)
    for k in range(8,32):
        dim=16<<(k%4)
        unit_ns=report["statistics"][str(dim)][backend]["cpu_ns_per_distance"][quantile]
        fixed=768.+(720. if k<16 else 0.)
        count=3 if k<24 else candidates
        reference=fixed+3072.*(3 if k<24 else 2)
        result[k,:]=(fixed+count*unit_ns*2.10*128*16/dim)/reference
    if not np.isfinite(result).all() or result.min()<=0 or np.any(np.ptp(result,axis=1)!=0.):
        raise ArithmeticError("inconsistent operator build")
    return result
