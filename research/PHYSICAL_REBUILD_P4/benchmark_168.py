"""168 two-hour macros: streaming request retention (sparse calibration, not 20/s)."""
import json,time
from pathlib import Path
import resource
from edge_d.world import make_world
from edge_d._engine.edge_rl.model import Arrival
from research.PHYSICAL_REBUILD_P0.smoke import make_legal_layout,pick
from edge_joint.physical_rebuild.p4_streaming import StreamingFastPeriodSimulator
from edge_joint.physical_rebuild.p4_runner import BoundedMacroRunner


def run(out,periods=168,arrivals_per_period=20):
    out=Path(out);out.mkdir(parents=True,exist_ok=True)
    env=make_world(20261210,0,'holdout')
    sim=StreamingFastPeriodSimulator(env,make_legal_layout(env),pick,1,0,False,request_timeout_seconds=1.5)
    runner=BoundedMacroRunner(sim,archive_root=out/'archive',scheduler_identity='fixed-pick',environment_identity='fixed28')
    start=time.perf_counter();worst_retained=0;released=0
    for period in range(periods):
        # One near-boundary request per period; carry-overs are resolved in the
        # following macro, never forced to finish at the current boundary.
        times=[float(x+1) for x in range(arrivals_per_period-1)]+[7199.97]
        arr=[Arrival(period*7200+t,period*arrivals_per_period+j,j%32,j%10)
             for j,t in enumerate(times)]
        result=runner.step_macro(arr,tape_complete=True,decision_identity=f'cycle{period}')
        released+=len(result['released_rewards'])
        worst_retained=max(worst_retained,sim.requests.retained_count)
        assert len(sim.requests)==(period+1)*arrivals_per_period
        assert sim.requests.retained_count<10
    # Settle final last period's boundary request, no new arrivals.
    last=runner.step_macro([],tape_complete=True)
    released+=len(last['released_rewards'])
    assert released==periods+1
    assert sum(x['records'] for x in runner.archive_manifest)==periods*arrivals_per_period
    assert sim.requests.retained_count==0
    summary=dict(kind='P4_168_MACRO_BOUNDED_RETENTION',periods=periods,
                 arrivals_per_period=arrivals_per_period,total_requests=len(sim.requests),
                 max_physical_request_records_retained=runner.max_retained_requests,
                 max_at_macro_boundary_retained=worst_retained,
                 archived_records=sum(x['records'] for x in runner.archive_manifest),
                 raw_archive_parts=len(runner.archive_manifest),
                 reward_periods_released=released,
                 final_request_objects_retained=sim.requests.retained_count,
                 wall_seconds=time.perf_counter()-start,
                 max_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                 status='PASSED',limitation='Sparse 20 arrivals per 2h, not 20/s sustained!')
    (out/'P4_168_SUMMARY.json').write_text(json.dumps(summary,indent=2)+'\n')
    print(json.dumps(summary,indent=2))

if __name__=='__main__':
    run('/mnt/data/p4_work/edge_full_joint_P4/research/PHYSICAL_REBUILD_P4/evidence/stress168')
