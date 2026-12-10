"""Differential physical audit: legacy piecewise-fixed vs analytic continuous-KKT.

Both receive the same arrivals, routes, deployment and scheduler. Differences
are PHYSICAL MODEL DIFFERENCES, not numeric errors of an identical engine.
"""
from __future__ import annotations
from dataclasses import asdict
import argparse
import json
from pathlib import Path
from time import perf_counter
import numpy as np

from .exact_native_macro_smoke import make_world,generate
from edge_joint.multiscale.virtual_kkt import convert_empty_native_resources


def compare(seed:int, *, duration:float=30., rate:float=.5):
    from edge_joint.adaptive_physics import PeriodSimulator
    layout=np.ones((2,2),dtype=bool)
    nodes={}
    arrivals=generate(seed,0,duration,rate)
    for mode in ('original_piecewise_fixed','continuous_analytic_KKT'):
        env=make_world()
        sim=PeriodSimulator(env,layout,lambda obs,mask:0,1,0,False)
        if mode=='continuous_analytic_KKT':convert_empty_native_resources(sim)
        sim.add_arrivals(arrivals)
        t=perf_counter()
        sim.run_until(duration)
        elapsed=perf_counter()-t
        err,cap=sim.verify()
        arrivals_by_cohort=[r for r in sim.requests if r.arrival.time<duration]
        completed=[r.finish-r.arrival.time for r in arrivals_by_cohort if r.finish is not None]
        nodes[mode]=dict(events=sim.events,active=sim.active_requests,arrivals=len(arrivals),
           completed=len(completed),mean_completed_e2e_seconds=float(np.mean(completed)) if completed else None,
           p99_completed_e2e_seconds=float(np.quantile(completed,.99)) if completed else None,
           max_work_error=err,max_capacity_error=cap,wall_seconds=elapsed,
           work_pending=[r.outstanding() for r in sim.resources])
    return dict(seed=seed,rate=rate,duration=duration,
      original=nodes['original_piecewise_fixed'],
      continuous=nodes['continuous_analytic_KKT'],
      original_model_unchanged=True,analytic_model_is_physically_distinct=True,
      comparable_claim='same exogenous inputs; not an equivalence certification')


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--seeds',nargs='+',type=int,default=[13,17])
    p.add_argument('--rate',type=float,default=.5)
    p.add_argument('--duration',type=float,default=30.)
    p.add_argument('--output',type=Path,required=True)
    a=p.parse_args()
    rows=[compare(seed,duration=a.duration,rate=a.rate) for seed in a.seeds]
    result=dict(kind='new_KKT_analytic_vs_legacy_physical_model_comparison',rows=rows,
                promotion_to_historical_same_physics=False,
                warning='Do not silently compare continuous KKT to historical results as identical physics.')
    a.output.parent.mkdir(parents=True,exist_ok=True)
    a.output.write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    print(json.dumps({r['seed']:dict(original_ms=r['original']['mean_completed_e2e_seconds'],
                 continuous_ms=r['continuous']['mean_completed_e2e_seconds']) for r in rows},indent=2))

if __name__=='__main__':main()
