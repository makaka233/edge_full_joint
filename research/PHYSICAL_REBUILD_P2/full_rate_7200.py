"""Bounded optional 20req/s 7200s full-physics load test; no learner trained."""
from __future__ import annotations
import json,time,os
from pathlib import Path
import numpy as np
from edge_d.world import make_world
from edge_d._engine.edge_rl.model import Arrival
from edge_joint.physical_rebuild.cancellable import CancellablePeriodSimulator
from edge_joint.physical_rebuild.macro_reference import FullPhysicalMacroRunner
from research.PHYSICAL_REBUILD_P0.smoke import pick,make_legal_layout


def main():
    out=Path(os.environ.get('P2_STRESS_OUTPUT','/mnt/data/formal_edge_rebuild_P2/evidence/P2_FULL_20RPS_7200.json'))
    seed=20261210
    env=make_world(seed,0,'holdout')
    sim=CancellablePeriodSimulator(env,make_legal_layout(env),pick,1,0,False,
                                    request_timeout_seconds=1.5)
    rng=np.random.default_rng(101023)
    tape=[];t=0.
    while True:
        t+=rng.exponential(1./20.)
        if t>=7200.:break
        tape.append(Arrival(t,len(tape),int(rng.integers(32)),int(rng.integers(10))))
    print('start 20rps macro full, requests:',len(tape),flush=True)
    started=time.perf_counter()
    runner=FullPhysicalMacroRunner(sim,scheduler_identity='frozen-P2-20rps-pick',
                                    environment_identity='synthetic-full-20rps-seed20261210')
    a=runner.step_macro(tape,tape_complete=True,decision_identity='keep-baseline')
    period_wall=time.perf_counter()-started
    b=runner.step_macro([],tape_complete=True,decision_identity='settle-late')
    wall=time.perf_counter()-started
    score=next((r for r in a['released_rewards']+b['released_rewards'] if r['period']==0),None)
    z=dict(kind='P2_20req_per_s_FULL_7200_original_28_stage_synthetic_fixed_S',
           requests=len(tape),period_wall_seconds=period_wall,full_wall_seconds=wall,
           seed=seed,score=score,real_events=runner.sim.events,
           real_requests_completed=runner.sim.physical_completions,
           real_requests_timed_out=runner.sim.timed_out_requests,
           physical_conservation_error=runner.sim.verify()[0],
           physical_capacity_error=runner.sim.verify()[1],
           note='One synthetic fixed, sparse 1-replica/stage layout. NOT old user plan, mature policy or RL training')
    out.write_text(json.dumps(z,ensure_ascii=False,indent=2)+'\n')
    print('finish',json.dumps(dict(requests=len(tape),period_wall=period_wall,
           timeout_fraction=score['timeout_fraction'],p99=score['p99_penalized_seconds'])),flush=True)
if __name__=='__main__':main()
