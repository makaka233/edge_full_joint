"""P2 genuine 28-stage idle-gap reconstruction of LIVE boundary workload only."""
from __future__ import annotations
import argparse,json,time
from pathlib import Path
from edge_d.world import make_world
from edge_d._engine.edge_rl.model import Arrival
from edge_joint.physical_rebuild.cancellable import CancellablePeriodSimulator
from edge_joint.physical_rebuild.macro_reference import FullPhysicalMacroRunner
from edge_joint.physical_rebuild.p2_regeneration import choose_regeneration,rebuild_live_queue,live_work_signature
from research.PHYSICAL_REBUILD_P0.smoke import pick,make_legal_layout
from research.PHYSICAL_REBUILD_P2.smoke import make_tape


def run(seed,mode):
    arrivals=make_tape(seed,mode)
    # Deliberately keep one REAL request alive across the 7200s boundary.
    arrivals.append(Arrival(7199.95,9000100+seed,7,1))
    arrivals.sort(key=lambda a:(a.time,a.user,a.access,a.service))
    env=make_world(seed,0,'holdout')
    sim=CancellablePeriodSimulator(env,make_legal_layout(env),pick,1,0,False,
                                    request_timeout_seconds=1.5)
    full=FullPhysicalMacroRunner(sim,scheduler_identity='frozen-first-host',
                                  environment_identity=f'synthetic-{seed}')
    t=time.perf_counter();full.step_macro(arrivals,tape_complete=True)
    full_wall=time.perf_counter()-t
    cert=choose_regeneration(arrivals,start=0.,end=7200.,max_ttl=1.5,
                              complete_arrival_tape=True)
    fresh=make_world(seed,0,'holdout')
    t=time.perf_counter()
    restored=rebuild_live_queue(fresh,make_legal_layout(fresh),pick,arrivals,cert,
        service_timeouts=1.5,deterministic_request_id_independent_scheduler=True)
    reb_wall=time.perf_counter()-t
    a=live_work_signature(full.sim);b=live_work_signature(restored)
    if len(a)!=len(b):raise AssertionError('Active request counts differ')
    max_error=0.
    for x,y in zip(a,b):
        if x[:7]!=y[:7]:raise AssertionError('Active request identity/resource mismatch')
        for u,v in zip(x[7:],y[7:]):max_error=max(max_error,abs(u-v))
    if max_error>1e-8:raise AssertionError('Resource work after regeneration differs')
    return dict(seed=seed,scenario=mode,full_arrivals=len(arrivals),
                skipped_arrivals=cert.skipped_arrival_count,
                suffix_arrivals=cert.suffix_arrival_count,
                regeneration_at_seconds=cert.from_seconds,
                active_at_boundary=len(a),max_active_work_deviation=max_error,
                full_wall_seconds=full_wall,regenerated_wall_seconds=reb_wall,
                speed_ratio=full_wall/reb_wall,
                exact_live_work_only=True,all_past_reward_known=False,
                full_p1_checkpoint_compatible=False,
                stateful_or_id_dependent_S_supported=False,
                long_background_supported=False)


def main():
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path,required=True)
    a=p.parse_args();results=[]
    for mode in ('steady','burst'):
        for seed in (20261210,20261211):
            row=run(seed,mode);results.append(row)
            print('regeneration',mode,seed,'skipped',row['skipped_arrivals'],
                  'of',row['full_arrivals'],'active',row['active_at_boundary'],
                  'speedup',round(row['speed_ratio'],1),flush=True)
    a.out.parent.mkdir(parents=True,exist_ok=True)
    a.out.write_text(json.dumps(dict(study='P2-boundary-reconstruction',results=results),indent=2)+'\n')

if __name__=='__main__':main()
