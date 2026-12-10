"""P4 7200s original-physics / no-ML benchmarking, retains every raw request on disk."""
import argparse
import json
import os
import resource
import time
from pathlib import Path

from edge_d.world import make_world
from research.PHYSICAL_REBUILD_P0.smoke import make_legal_layout,pick
from research.PHYSICAL_REBUILD_P3.exact_benchmark import tape_for
from edge_joint.physical_rebuild.p4_streaming import StreamingFastPeriodSimulator
from edge_joint.physical_rebuild.p4_runner import BoundedMacroRunner, verify_archive


def run(out, *, seed=20261210,traffic_seed=101023,rps=20.):
    out=Path(out)
    out.mkdir(parents=True,exist_ok=True)
    tape=tape_for(7200.,rps,traffic_seed)
    env=make_world(seed,0,'holdout')
    sim=StreamingFastPeriodSimulator(env,make_legal_layout(env),pick,1,0,False,
                                      request_timeout_seconds=1.5)
    runner=BoundedMacroRunner(sim,archive_root=out/'archive',
                              scheduler_identity='first-legal-no-learning',
                              environment_identity='original-32-52-28',chunk_seconds=24.)
    wall=time.perf_counter()
    res=runner.step_macro(tape,tape_complete=True,decision_identity='keep')
    wall1=time.perf_counter()
    final=runner.step_macro([],tape_complete=True,decision_identity='keep-empty-tail')
    wall2=time.perf_counter()
    results={r['period']:r for r in res['released_rewards']+final['released_rewards']}
    metrics=results[0]
    archive_records=sum(x['records'] for x in runner.archive_manifest)
    verified=all(verify_archive(out/'archive',r) for r in runner.archive_manifest)
    if archive_records!=len(tape) or not verified:
        raise AssertionError('Long-period archive missing or corrupt')
    error,capacity=runner.sim.verify()
    summary=dict(kind='P4_STREAMED_7200_FULL_EXACT',source='original 28-stage event kernel',
         n_requests=len(tape),periods_executed=2,physical_seconds_main=7200,
         main_macro_wall_seconds=wall1-wall,completion_macro_wall_seconds=wall2-wall1,
         total_wall_seconds=wall2-wall,
         requests_completed=metrics['completed'],requests_timed_out=metrics['timed_out'],
         penalized_e2e_seconds=metrics['penalized_e2e_seconds'],
         reward_raw=metrics['reward_raw'],p99_lower_seconds=metrics['p99_lower_seconds'],
         p99_upper_seconds=metrics['p99_upper_seconds'],
         p99_deterministic_abs_error_max_seconds=metrics['p99_deterministic_abs_error_max_seconds'],
         events=sim.events,stale_events=sim.stale_events,
         max_request_objects_retained=runner.max_retained_requests,
         final_request_objects_retained=sim.requests.retained_count,
         lifetime_request_id_counter=len(sim.requests),
         archived_records=archive_records,
         stream_archive_bytes=sum(x['compressed_bytes'] for x in runner.archive_manifest),
         stream_archive_shas=[x['raw_lines_sha256'] for x in runner.archive_manifest],
         work_conservation_error=error,capacity_error=capacity,
         max_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
         no_D_S_T_gradients=True,
         compare_to_P3_score='NOT_A_DIRECT_MACHINE_SPEEDUP_COMPARISON')
    (out/'P4_STRESS_7200.json').write_text(json.dumps(summary,indent=2)+'\n')
    print(json.dumps(summary,indent=2),flush=True)
    return summary

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',required=True);p.add_argument('--rps',type=float,default=20.)
    args=p.parse_args();run(args.out,rps=args.rps)
