"""Predeclared severe-tail and nominal matched-P4 physical comparison."""
import argparse
from pathlib import Path
import json,traceback,time
import numpy as np
from edge_d.world import make_world,LoadAwareHeuristic
from edge_joint.adaptive_physics import footprint,switch_cost
from edge_joint.physical_rebuild.highrisk_pair import paired_credit
from edge_joint.physical_rebuild.p4_streaming import StreamingFastPeriodSimulator
from edge_joint.physical_rebuild.p4_runner import BoundedMacroRunner
from research.PHYSICAL_REBUILD_P3.exact_benchmark import tape_for
from research.PHYSICAL_REBUILD_P0.smoke import pick
from research.P5_ADAPTIVE_MACRO import spread_layout
from research.SIM_V1_VALIDATION.run import world,deployment,tape_source

def case(name):
    if name=='severe_legacy5':
        env=make_world(20261210,0,'holdout')
        a=spread_layout(env,101,target=140)
        b=spread_layout(env,202,target=140)
        tape=tape_for(7200.,5.,101023);s=pick
    elif name=='nominal_V1_20':
        env=world(20261210,scaled=False)
        a=deployment(env,'A');b=deployment(env,'B')
        tape,_,_=tape_source(env,20.,7200.,'stable',20261251)
        tape=tape[0]
        s=LoadAwareHeuristic().scheduler(np.random.default_rng(17),0.)
    else:raise ValueError(name)
    assert not np.array_equal(a,b)
    return env,a,b,tape,s

def p4(env,mat,tape,s,root):
    sim=StreamingFastPeriodSimulator(env,mat,s,1,0,False,
        request_timeout_seconds=1.5,observe_placement=True)
    runner=BoundedMacroRunner(sim,archive_root=root,
        scheduler_identity='fixed-policy-same-tape',environment_identity='P4-exact-7200',
        initial_install_cost=switch_cost(env,np.zeros_like(mat),mat))
    tick=time.perf_counter()
    receipt=runner.step_macro(tape,action='BOOTSTRAP',decision_identity='P0',
                               tape_complete=True)
    rewards=receipt['released_rewards']
    if runner.scores.open_periods():
        sim.run_until(sim.now+1.5001)
        runner.scores.sync_physical(sim)
        rewards+=runner.scores.release_ready(sim.now)
    if len(rewards)!=1 or rewards[0]['requests']!=len(tape):
        raise AssertionError('Full exact arrival cohort missing')
    row=rewards[0]
    assert row['score_type']=='FULL_PHYSICAL_STREAMED_ARRIVAL_PERIOD'
    work,cap=sim.verify()
    return dict(e2e_ms=row['penalized_e2e_seconds']*1000,
         timeout=row['timed_out'],reward=row['reward_raw'],
         real_request_count=row['requests'],
         work_error=work,capacity_error=cap,
         wall_seconds=time.perf_counter()-tick)

def run(name,output):
    env,a,b,tape,s=case(name)
    output.mkdir(parents=True,exist_ok=True)
    h=[env.cost['holding_weight']*footprint(env,m) for m in (a,b)]
    fees=[switch_cost(env,np.zeros_like(m),m) for m in (a,b)]
    (output/'frozen_inputs.json').write_text(json.dumps(dict(
         scenario=name,requested_full_seconds=7200,arrivals=len(tape),
         incumbent_replicas=int(a.sum()),proposal_replicas=int(b.sum()),
         sampled_seed=1415,replicates_per_stratum=2,
         holding=h,initial_switch=fees),indent=2)+'\n')
    fast=paired_credit(env,a,b,s,tape,period=0,seed=1415,
          holding_incumbent=h[0],holding_candidate=h[1],
          switch_incumbent=fees[0],switch_candidate=fees[1])
    (output/'sample.json').write_text(json.dumps(fast,indent=2)+'\n')
    ground=[p4(env,m,tape,s,output/z/'raw_physical_requests')
            for m,z in zip((a,b),('old','new'))]
    actual=ground[1]['reward']-ground[0]['reward']
    approx=fast['gain_reward_candidate_minus_incumbent']
    lo,hi=fast['empirical_interval']
    result=dict(scenario=name,full=ground,fast=fast,
        true_gain=actual,fast_gain=approx,
        same_sign=bool(actual*approx>0),
        empirical_interval_covers_full_p4=bool(lo<=actual<=hi),
        absolute_gain_error=abs(actual-approx),
        comparison_is_holdout_not_training=True)
    (output/'summary.json').write_text(json.dumps(result,indent=2)+'\n')
    print('PAIRED_REFERENCE_RESULT '+json.dumps(dict(case=name,
        true_gain=actual,fast_gain=approx,match=actual*approx>0,
        interval=fast['empirical_interval'],status=fast['status'],
        p4_e2e_ms=[g['e2e_ms'] for g in ground],
        p4_timeouts=[g['timeout'] for g in ground],
        fast_seconds=fast['actual_wall_seconds'])),flush=True)

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--out',required=True,type=Path)
    args=p.parse_args()
    args.out.mkdir(parents=True,exist_ok=True)
    for name in ('severe_legacy5','nominal_V1_20'):
        try:run(name,args.out/name)
        except BaseException:
            (args.out/(name+'_FAILED.txt')).write_text(traceback.format_exc())
            raise
if __name__=='__main__':main()
