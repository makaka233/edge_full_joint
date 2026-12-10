"""Bounded rate benchmark, NOT extrapolated proof of 7200s full 20 req/s."""
from __future__ import annotations
import json,time,argparse
from pathlib import Path
import numpy as np
from edge_d.world import make_world
from edge_d._engine.edge_rl.model import Arrival
from edge_joint.physical_rebuild.cancellable import CancellablePeriodSimulator
from research.PHYSICAL_REBUILD_P0.smoke import pick,make_legal_layout


def run(seconds,rate,seed):
    env=make_world(seed,0,'holdout')
    sim=CancellablePeriodSimulator(env,make_legal_layout(env),pick,1,0,False,
                                  request_timeout_seconds=1.5)
    rng=np.random.default_rng(seed+123)
    arr=[];t=0.
    while True:
        t+=rng.exponential(1./rate)
        if t>=seconds:break
        arr.append(Arrival(t,len(arr),int(rng.integers(32)),int(rng.integers(10))))
    begin=time.perf_counter()
    sim.add_arrivals(arr)
    sim.run_until(seconds+1.5)
    wall=time.perf_counter()-begin
    counts=dict(total=len(arr),completed=sim.physical_completions,timed_out=sim.timed_out_requests)
    assert counts['total']==counts['completed']+counts['timed_out']
    return dict(seconds_simulated=seconds,requests_per_second_target=rate,
                seed=seed,counts=counts,physical_events=sim.events,
                wall_seconds=wall,requests_per_wall_second=len(arr)/wall,
                conservation_error=sim.verify()[0],capacity_error=sim.verify()[1],
                exact=True,finite_timeout=1.5,configured_layout='synthetic_one_per_stage',
                not_a_full_7200s_training_benchmark=True)

def main():
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path,required=True)
    args=p.parse_args()
    data=dict(stage='P2',results=[run(120.,20.,20261210),run(120.,.2,20261210)])
    args.out.parent.mkdir(parents=True,exist_ok=True)
    args.out.write_text(json.dumps(data,indent=2)+'\n')
    print(json.dumps(data,ensure_ascii=False),flush=True)
if __name__=='__main__':main()
