"""Full working-set benchmark. No class-specific node eligibility.
All operations run identically on every eligible host, independently
of whether another stage of the same chain is present.
"""
import numpy as np
from simulation.mixed200 import make as generate

GIB=2**30


def make(seed, days=1):
    w=generate(seed,days)
    def install(i, active, disk):
        # Resident data are included in the installed footprint.
        if not (0 < active <= disk):
            raise ValueError("invalid service asset")
        size=w["scale"][w["biz"][i]]
        w["ref_r"][i]=active
        w["ref_s"][i]=disk
        w["r"][i]=active*size
        w["s"][i]=disk*size

    # Graph, independently addressable source, propagation and label data.
    # CSR uint32 targets + uint64 offsets. Quantised keys, half precision
    # downstream features and 64d class keys. Each operator owns its table.
    v,edges=111059956,1615685872
    csr=(4*edges+8*(v+1))/GIB
    src=v*128/GIB
    install(11,csr+src,csr+src)
    install(12,2*src,2*src)
    install(13,src/2,src/2)
    # Retrieval: int8 768d vectors, reranking: two distinct 128d FP16 tables.
    # Full records at rest. No carbon copies or extra archive multiplier.
    items=40000000
    install(14,items*768/GIB,items*768/GIB)
    install(15,items*2*128*2/GIB,items*2*128*2/GIB)
    # G is a two-date change query. Equal geographic support for raw and
    # reference layers; different dates. One active epoch, eight on disk.
    # A request reads one crop only. Stages share neither RAM nor SSD.
    mosaic=5*5*10980**2*4*2/GIB
    install(16,mosaic,8*mosaic)
    install(18,3+mosaic,12+8*mosaic)
    # Four bands from the reference crop instead of a one-plane float.
    w['work'][18] += 16*2**20/(w['gbps_core']*1.e9)
    # H uses 6-hourly fields and a day-of-year reference. One variable.
    # Use an actual grid, not the count of overlapping query windows.
    grid=1440*721*13*4/GIB
    install(19,180*4*grid,365*4*grid)
    install(21,4+365*grid,3+365*4*grid)
    return w
