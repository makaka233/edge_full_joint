"""Synthetic native-shape computational benchmark, NOT an EXP112/114 evaluation.

Run from repository root with: python -m research.MULTISCALE.benchmark_synthetic
"""
import json
import resource
import time
import numpy as np
from edge_joint.multiscale.native_sparse import NativeSparseFluid
from edge_joint.multiscale.state_projection import project_partial_progress
from tests.test_realistic_shape import make_world


def run(*, periods=168, age_mode='moments', dt=900.):
    w=make_world()
    s=NativeSparseFluid(w)
    s.set_dispatch(np.ones((28,32),bool),np.full((28,32,32),1./32))
    if age_mode=='moments':s.enable_age_moments()
    elif age_mode=='bands':s.enable_age_tracking()
    elif age_mode!='none':raise ValueError('Unknown age tracking mode')
    t=time.perf_counter()
    worst=0.
    for k in range(periods):
        scale=1.+.3*np.sin(2*np.pi*(k%12)/12)
        r=s.advance(7200.,np.full((32,10),.001*scale),dt=dt)
        if (k+1)%24==0 or k+1==periods:
            projection=project_partial_progress(s)
            err=abs(s.admitted-s.completed-projection.pending_total)
            worst=max(worst,err)
            if err>1e-7*max(1.,s.admitted):raise ArithmeticError('Long-period continuity failed')
            print(f'period={k+1}/{periods}, elapsed_s={time.perf_counter()-t:.2f}, pending={projection.pending_total:.6f}, mass_error={err:.3e}',flush=True)
    return dict(kind='synthetic_native_shape_only',periods=periods,elapsed_simulated_s=s.time,
                execution_s=time.perf_counter()-t,max_mass_residual=worst,
                rss_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024,
                age_mode=age_mode,age_state_bytes=s.age_ledger.nbytes if s.age_ledger is not None else 0,
                operation_count=s.operation_count,transition_edges=s._kernel.nnz)


if __name__=='__main__':
    import argparse
    ap=argparse.ArgumentParser()
    ap.add_argument('--periods',type=int,default=168)
    ap.add_argument('--age',choices=['none','moments','bands'],default='moments')
    ap.add_argument('--dt',type=float,default=900.)
    a=ap.parse_args()
    print(json.dumps(run(periods=a.periods,age_mode=a.age,dt=a.dt),indent=2),flush=True)
