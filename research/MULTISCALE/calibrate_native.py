"""Original KKT event-engine vs sparse-fluid empirical calibration, not macro certification."""
from argparse import ArgumentParser
from dataclasses import asdict
from pathlib import Path
from types import SimpleNamespace
import json
import numpy as np
from edge_joint.multiscale.native_pair import PairedNativeFluidReference
from edge_joint.multiscale.native_sparse import NativeSparseFluid
from edge_joint.multiscale.latency_calibration import (
    MeanAccuracyGate, score_finished_cold_trajectory, report_json)
from edge_joint.multiscale.validation_gate import WorkloadErrorGate


def make_native_pair(seed: int, *, shape: str = "synthetic32"):
    if shape not in ("synthetic32","small2"):
        raise ValueError("Unknown reference shape")
    from edge_d._engine.edge_rl.model import World
    from edge_joint.adaptive_physics import PeriodSimulator
    config = SimpleNamespace(
        n=2,k=3,users=40,physical_node_ids=[],
        nodes=[[12.,12.,64.,300.,0],[12.,12.,64.,300.,0]],
        links=[[0,1,160.,1.]],services=[[0,1,2]],
        stages=[[1.,.24,.24,1.,1.],[1.2,.24,.24,1.,1.],[1.,.24,.24,1.,1.]],
        region_phases=[0.],preferences=[[1.]],user_rate=.1,
        daily_amplitude=0.,day_seconds=86400.,period_seconds=7200.,
        latency_ref_seconds=1.,censor_penalty_seconds=10.)
    if shape == "synthetic32":
        n=32
        edge_pairs=[(i,(i+1)%n) for i in range(n)]
        edge_pairs += [(i,(i+7)%n) for i in range(20)]
        if len({tuple(sorted(x)) for x in edge_pairs}) != 52:
            raise AssertionError("Invalid synthetic graph")
        services=[];index=0
        for size in [3]*8+[2]*2:
            services.append(list(range(index,index+size)));index+=size
        config = SimpleNamespace(
            n=n,k=28,users=3500,physical_node_ids=[],
            nodes=[[120.,128.,256.,300.,i//8] for i in range(n)],
            links=[[a,b,200.,1.] for a,b in edge_pairs],services=services,
            stages=[[1.,.24,.24,.3,.4] for _ in range(28)],
            region_phases=[0.,.8,1.5,2.3],
            preferences=[[1.]*10 for _ in range(4)],user_rate=.01,
            daily_amplitude=0.,day_seconds=86400.,period_seconds=7200.,
            latency_ref_seconds=1.,censor_penalty_seconds=10.)
    world=World(config);world.t=0.
    env=SimpleNamespace(w=world,N=config.n,K=config.k,
        spec=world.stages[:,3:5],capacity=world.nodes[:,1:3],
        cost=dict(holding_weight=.01,resource_normalizer=1.,
                  switch_weight=.01,removal_ratio=.25))
    layout=np.zeros((config.k,config.n),dtype=bool)
    for stage in range(config.k):
        layout[stage,stage%config.n]=True
    scheduler=lambda obs,mask:int(np.flatnonzero(mask)[0])
    sim=PeriodSimulator(env,layout,scheduler,1,0,True)
    approx=NativeSparseFluid(world)
    probabilities=np.zeros((config.k,config.n,config.n))
    for stage in range(config.k):
        probabilities[stage,:,stage%config.n]=1.
    approx.set_dispatch(layout,probabilities)
    return PairedNativeFluidReference(sim,approx,
        study_id='original_kkt_synthetic_reference',
        trajectory_id=f'seed-{seed}',policy_version=0)


def run(*,seeds=(13,17,19),duration=36.,arrival_rate=.8,dt=.25,
        shape='synthetic32',max_abs_seconds=.020,max_relative=.20):
    from edge_d._engine.edge_rl.model import Arrival
    acc=MeanAccuracyGate(min_independent=len(seeds),
        max_abs_seconds=max_abs_seconds,max_relative=max_relative)
    workload=WorkloadErrorGate(min_trajectories=len(seeds),
        max_active_abs=2.,max_resource_seconds=1.,max_completion_abs=2.)
    samples=[];windows=[]
    for seed in seeds:
        pair=make_native_pair(seed,shape=shape)
        rng=np.random.default_rng(seed)
        bounds=np.linspace(0,duration,4)
        for low,high in zip(bounds[:-1],bounds[1:]):
            n=int(rng.poisson(arrival_rate*(high-low)))
            times=np.sort(rng.uniform(low,high,size=n))
            arrivals=[Arrival(float(t),int(rng.integers(0,3500 if shape=='synthetic32' else 40)),
                int(rng.integers(0,pair.fluid.nodes)),
                int(rng.integers(0,len(pair.fluid.services)))) for t in times]
            record=pair.advance(arrivals,end=float(high),dt=dt,max_requests=10000)
            windows.append(dict(seed=seed,start=low,end=high,arrivals=n,
                native_active=record.error.native_active,
                fluid_active=record.error.approximate_active,
                work_seconds_error=record.error.max_capacity_normalized_work_seconds))
        record=pair.advance([],end=float(duration+30.),dt=dt,max_requests=10000)
        outcome=score_finished_cold_trajectory(pair)
        acc.add(outcome)
        workload.add(record.error)
        samples.append(outcome)
    report=report_json(samples,acc.decision())
    report.update(workload_gate=asdict(workload.decision()),windows=windows,
        original_native_engine='edge_joint.adaptive_physics.PeriodSimulator',
        scenario=('32-node 52-link 28-stage synthetic original physics' if shape=='synthetic32'
                  else '2-node synthetic original physics')+'; not frozen EXP114',
        duration_seconds=duration,drain_seconds=30.,dt_seconds=dt,
        pre_registered_abs_seconds=max_abs_seconds,
        pre_registered_relative=max_relative,seed_list=list(seeds),num_training_updates=0)
    return report


def main():
    a=ArgumentParser(description=__doc__)
    a.add_argument('--out',type=Path,required=True)
    a.add_argument('--seeds',nargs='+',type=int,default=[13,17,19])
    a.add_argument('--dt',type=float,default=.25)
    a.add_argument('--shape',choices=['synthetic32','small2'],default='synthetic32')
    a.add_argument('--require-pass',action='store_true')
    args=a.parse_args()
    result=run(seeds=args.seeds,dt=args.dt,shape=args.shape)
    args.out.parent.mkdir(parents=True,exist_ok=True)
    args.out.write_text(json.dumps(result,ensure_ascii=False,indent=2,allow_nan=False)+'\n')
    print(json.dumps(dict(out=str(args.out),gate=result['gate'],
                          workload_gate=result['workload_gate']),indent=2))
    if args.require_pass and (not result['gate']['accepted_for_mean_diagnostics'] or
                              not result['workload_gate']['accepted_for_workload_diagnostics']):
        raise SystemExit(2)

if __name__=='__main__':main()
