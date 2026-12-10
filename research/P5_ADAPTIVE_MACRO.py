"""P5 controlled 7200-second calibration of short probes against FULL physics.

Never use holdout labels to tune the model after declaring acceptance. Outputs
one provenance-rich row per NEW deployment + NEW stateless scheduler scenario.
"""
from __future__ import annotations
import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import time
import numpy as np

from edge_d.world import make_world
from edge_d.placement import decode
from research.PHYSICAL_REBUILD_P0.smoke import make_legal_layout, pick
from research.PHYSICAL_REBUILD_P3.exact_benchmark import tape_for
from edge_joint.physical_rebuild.p4_streaming import StreamingFastPeriodSimulator
from edge_joint.physical_rebuild.p4_runner import BoundedMacroRunner
from edge_joint.physical_rebuild.p5_surrogate import run_fast_probe, summarize_boundary


def spread_layout(env, seed=1, target=140):
    rng=np.random.default_rng(seed)
    base=decode(env,np.zeros(8),seed,inventory_routing=True,link_priced=True).matrix.copy()
    remaining=env.capacity-base.T@env.spec
    for _ in range(max(0,target-int(base.sum()))):
        options=[]
        for k in range(env.K):
            legal=np.flatnonzero(~base[k] & np.all(remaining>=env.spec[k],axis=1))
            for n in legal:
                # Stage balance + normalized node storage + physical locality.
                penalty=(base[k].sum()**1.5)+(env.spec[k]/remaining[n]).sum()
                diversity=env.w.hops[n,np.flatnonzero(base[k])].min() if np.any(base[k]) else 0
                score=-penalty + .18*diversity + .5*rng.random()
                options.append((score,k,int(n)))
        if not options:break
        _,k,n=max(options)
        base[k,n]=True;remaining[n]-=env.spec[k]
    assert (base.T@env.spec<=env.capacity+1e-8).all() and base.any(axis=1).all()
    return base


def busy_route(obs, mask):
    """Deterministic stateless alternate S: queue, network and next-stage time."""
    cpu=obs[:,2]/np.maximum(obs[:,0],.05)
    wired=obs[:,5]+obs[:,4]/10
    downstream=obs[:,14] if obs.shape[1]>14 else 0.
    score=cpu+wired+.1*downstream
    return int(np.argmin(np.where(mask,score,np.inf)))


def evaluate_case(out,*,demand_seed,layout_seed,traffic_seed,rps,scheduler_name,
                  replicas=140,samples=2,warmup=12.,timeout=1.5,full=True,sampling_mode='time'):
    out=Path(out);out.mkdir(parents=True,exist_ok=True)
    env=make_world(demand_seed,0,'holdout')
    layout=spread_layout(env,layout_seed,target=replicas) if replicas>28 else make_legal_layout(env)
    scheduler={'first':pick,'queue':busy_route}[scheduler_name]
    tape=tape_for(7200.,rps,traffic_seed)
    approximate=run_fast_probe(env,layout,scheduler,tape,samples_per_stratum=samples,
                               warmup_seconds=warmup,short_boundary_warmup=warmup,
                               long_boundary_warmup=2*warmup,
                               sample_seed=traffic_seed+791,timeout=timeout,
                               sampling_mode=sampling_mode)
    (out/'estimate.json').write_text(json.dumps(approximate,indent=2)+'\n')
    ans=dict(kind='P5_POLICY_SPECIFIC_FULL_VS_PROBES',model_seed=demand_seed,
             layout_seed=layout_seed,traffic_seed=traffic_seed,requested_rps=rps,
             scheduler=scheduler_name,replicas=int(layout.sum()),tape_size=len(tape),
             approx={k:approximate[k] for k in ('penalized_e2e_seconds','p99_penalized_seconds','timeout_fraction',
                'elapsed_wall_seconds','tail_warmup_match','proposed_boundary','sample_count','p99_risk_gate')},
             p5_is_approximate=True,learning_updates=0)
    if full:
        # Original P4 complete reference, no partial traffic or shorter event horizon.
        exact_env=make_world(demand_seed,0,'holdout')
        sim=StreamingFastPeriodSimulator(exact_env,layout,scheduler,1,0,False,request_timeout_seconds=timeout)
        runner=BoundedMacroRunner(sim,archive_root=out/'full_archive',
                                  scheduler_identity=f'frozen-{scheduler_name}',environment_identity='P5-original-28')
        t=time.perf_counter()
        result=runner.step_macro(tape,tape_complete=True,decision_identity='KEEP')
        # Capture the ACTUAL successor at the exact 7200s boundary, BEFORE
        # advancing an additional empty macro to settle late scoring requests.
        boundary=dict(active=sim.active_requests,cpu_work=sum(r.outstanding() for r in sim.cpu),
                      wired_work=sum(r.outstanding() for r in sim.wired),
                      wireless_work=sum(r.outstanding() for r in sim.wireless))
        second=runner.step_macro([],tape_complete=True,decision_identity='finish-request-tail')
        cost=time.perf_counter()-t
        rec=next(x for x in result['released_rewards']+second['released_rewards'] if x['period']==0)
        ans['full']=dict(penalized_e2e_seconds=rec['penalized_e2e_seconds'],
                         p99_lower_seconds=rec['p99_lower_seconds'],p99_upper_seconds=rec['p99_upper_seconds'],
                         timeout_fraction=rec['timeout_fraction'],completed=rec['completed'],
                         timed_out=rec['timed_out'],reward_raw=rec['reward_raw'],
                         physical_wall_seconds=cost,events=sim.events,
                         requests=len(tape),boundary=boundary)
        ans['errors']=dict(mean_seconds=abs(ans['full']['penalized_e2e_seconds']-approximate['penalized_e2e_seconds']),
            timeout_fraction=abs(ans['full']['timeout_fraction']-approximate['timeout_fraction']),
            p99_seconds=max(0.,approximate['p99_penalized_seconds']-rec['p99_upper_seconds'],
                            rec['p99_lower_seconds']-approximate['p99_penalized_seconds']),
            active_count=abs(boundary['active']-approximate['proposed_boundary']['active']),
            cpu_work=abs(boundary['cpu_work']-approximate['proposed_boundary']['cpu_work']),
            link_work=abs(boundary['wired_work']-approximate['proposed_boundary']['wired_work']))
        ans['apparent_speedup']=ans['full']['physical_wall_seconds']/approximate['elapsed_wall_seconds']
    (out/'result.json').write_text(json.dumps(ans,indent=2)+'\n')
    return ans


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--output',type=Path,required=True);p.add_argument('--rps',type=float,default=20.)
    p.add_argument('--scheduler',choices=['first','queue'],default='queue');p.add_argument('--replicas',type=int,default=140)
    p.add_argument('--samples',type=int,default=2);p.add_argument('--warmup',type=float,default=12.)
    p.add_argument('--sampling-mode',choices=['time','risk'],default='time')
    p.add_argument('--traffic-seed',type=int,default=101023);p.add_argument('--layout-seed',type=int,default=101)
    p.add_argument('--demand-seed',type=int,default=20261210);p.add_argument('--no-full',action='store_true')
    args=p.parse_args()
    ans=evaluate_case(args.output,demand_seed=args.demand_seed,layout_seed=args.layout_seed,
                      traffic_seed=args.traffic_seed,rps=args.rps,scheduler_name=args.scheduler,
                      replicas=args.replicas,samples=args.samples,warmup=args.warmup,
                      sampling_mode=args.sampling_mode,full=not args.no_full)
    print(json.dumps(ans,indent=2),flush=True)
