"""P3 code/physical identity audit: effective CPU mode is finish_pf, not sqrt-work KKT.

Only one matched synthetic physical contrast; this does not select the best mode.
No committed physical config changes or learner updates.
"""
import argparse,json,time
from pathlib import Path
import numpy as np
from edge_d.world import make_world
from edge_joint.physical_rebuild.p3_exact_fast import FastExactPeriodSimulator
from edge_joint.physical_rebuild.cancellable import timed_request_metrics
from research.PHYSICAL_REBUILD_P0.smoke import pick,make_legal_layout
from research.PHYSICAL_REBUILD_P3.exact_benchmark import tape_for


def one(mode,tape,seconds,seed):
    env=make_world(seed,0,'holdout')
    original=env.c.cpu_allocator
    env.c.cpu_allocator=mode
    sim=FastExactPeriodSimulator(env,make_legal_layout(env),pick,1,0,False,request_timeout_seconds=1.5)
    sim.add_arrivals(tape)
    start=time.perf_counter()
    sim.run_until(seconds+1.5)
    wall=time.perf_counter()-start
    m=timed_request_metrics(sim.requests,env.failure_penalty)
    return dict(mode=mode,original_effective_mode=original,seconds=seconds,
                requests=len(tape),complete=m['completed'],timed_out=m['timed_out'],
                penalized_e2e_seconds=m['e2e_penalized'],
                p99_penalized_seconds=m['p99_penalized'],
                physical_wall=wall,events=sim.events,
                resource_conservation_error=sim.verify()[0],
                configured_system_delay_weight=float(env.cost['delay_weight']))


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--seconds',type=float,default=240.)
    p.add_argument('--out',required=True,type=Path)
    args=p.parse_args()
    tape=tape_for(args.seconds,20.,101023)
    results=[one(mode,tape,args.seconds,20261210) for mode in ('finish_pf','kkt')]
    out=dict(source='46676aa matched core files',
             observation='configs/experiment.json sets cpu_allocator=finish_pf; '
                         'cpu_rates finish_pf weights 1/(1+w/reference_work) '
                         'whereas kkt uses sqrt(w); wired remains original KKT',
             caution='This physical change is NOT adopted in P3. It needs explicit calibrated research decision.',
             results=results)
    args.out.parent.mkdir(parents=True,exist_ok=True)
    args.out.write_text(json.dumps(out,ensure_ascii=False,indent=2)+'\n')
    print(json.dumps(results,ensure_ascii=False),flush=True)

if __name__=='__main__': main()
