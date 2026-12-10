"""Predeclared six 40s samples per 7200s GS versus P9 exact physics.

Read-only benchmark. The approximator is NOT authorized for D/S/T training.
All full physical requests, failures and original raw rewards are preserved.
"""
from __future__ import annotations

import argparse
from bisect import bisect_left
from hashlib import sha256
import json
from pathlib import Path
import time
import traceback

import numpy as np

from edge_d.world import make_world, LoadAwareHeuristic
from edge_joint.adaptive_physics import switch_cost
from edge_joint.physical_rebuild.macro_reference import arrival_tape_digest
from edge_joint.physical_rebuild.p4_runner import BoundedMacroRunner
from edge_joint.physical_rebuild.p4_streaming import StreamingFastPeriodSimulator
from edge_joint.physical_rebuild.p5_surrogate import (
    _run_local, _fresh_sim, summarize_boundary, weighted_p99,
)
from research.SIM_V1_VALIDATION.run import (
    world as v1_world, deployment as v1_deployment,
    tape_source, structural, PERIOD,
)
from research.PHYSICAL_REBUILD_P3.exact_benchmark import tape_for
from research.PHYSICAL_REBUILD_P0.smoke import pick
from research.P5_ADAPTIVE_MACRO import spread_layout

SAMPLES = 6
WINDOW_SECONDS = 40.
PREHEAT_SECONDS = 24.
TIMEOUT_SECONDS = 1.5
STRATUM = PERIOD / SAMPLES
SCHEMA = 'SIX_40S_APPROX_VS_FULL_PHYSICAL_V1'
assert STRATUM == 1200.


def demand_and_tapes(case, seed):
    if case == 'adverse_legacy5':
        env = make_world(20261210, 0, 'holdout')
        tape = tape_for(PERIOD, 5., 101023)
        return [tape], dict(
            case=case, rate=5., model='P5_legacy_original',
            note='Not V1. Reproduces the known failure-tail test.')
    assert case in ('stable20', 'gradual3')
    scenario, rate = ('stable',20.) if case=='stable20' else ('gradual',3.)
    env=v1_world(seed, scaled=False)
    tapes, hashes, meta=tape_source(env, rate, PERIOD*2, scenario, seed+41)
    return tapes, dict(case=case, rate=rate, model='V1_28_stage',
                       exogenous=meta, tape_hashes=hashes)


def make_case_env(case, seed):
    if case=='adverse_legacy5':
        return make_world(20261210, 0, 'holdout')
    return v1_world(seed, scaled=False)


def make_layout(case, env, arm, period=0):
    if case=='adverse_legacy5':
        if arm!='FIRST':
            raise ValueError('Adverse test only supports fixed-first')
        return spread_layout(env, 101, target=140)
    name=('A' if arm=='A_TO_B' and period==0 else
          'B' if arm=='A_TO_B' and period>0 else arm)
    return v1_deployment(env,name)


def scheduler(case, seed):
    return pick if case=='adverse_legacy5' else LoadAwareHeuristic().scheduler(
        np.random.default_rng(seed),0.)


def windows(period, seed):
    """Preregister 6 strata of 1200s; 40s scores each, no GS-boundary mixing."""
    rng=np.random.default_rng(785011 + seed + period*1009)
    ret=[]
    for j in range(SAMPLES):
        a=period*PERIOD+j*STRATUM
        # Choose time before seeing any policy outcome.
        score_lo=a+PREHEAT_SECONDS + rng.uniform(0.,STRATUM-2*PREHEAT_SECONDS-WINDOW_SECONDS-TIMEOUT_SECONDS)
        ret.append(dict(period=period,stratum=j,start=float(score_lo),
                        end=float(score_lo+WINDOW_SECONDS),
                        physical_window_seconds=WINDOW_SECONDS,
                        weight_seconds=STRATUM))
    return ret


def sample_one_period(env,layout,pick_fn,tape,period,selection):
    """Event-exact 6x40 short probes, but independent EMPTY queue at preheat."""
    start=time.perf_counter()
    times=np.fromiter((x.time for x in tape),float,count=len(tape))
    sampled=[]
    sample_delays=[]
    wsum=0.; wn=0.; wfail=0.
    for window in selection:
        lo=float(window['start'])
        hi=float(window['end'])
        warm=max(period*PERIOD,lo-PREHEAT_SECONDS)
        end=hi+TIMEOUT_SECONDS+0.00001
        sim,res=_run_local(env,layout,pick_fn,TIMEOUT_SECONDS,
                           tape,times,warm,end,lo,hi)
        scale=float(window['weight_seconds'])/WINDOW_SECONDS
        n=res['n']; failed=res['failed']
        if not n:
            raise ValueError('Zero counted requests in a pre-registered window')
        wsum+=res['delay_sum']*scale
        wn+=n*scale
        wfail+=failed*scale
        sample_delays.extend((float(x),scale) for x in res['delays'])
        sampled.append(dict(**window,realized_count=int(n),
                 realized_timeout=int(failed),mean_penalized_e2e_ms=1000*res['delay_sum']/n,
                 warmup_seconds=lo-warm,estimated_represented_requests=n*scale))
    sampled_mean=wsum/wn
    return dict(kind='INDEPENDENT_SHORT_WINDOW_ESTIMATE',
                sample_count=SAMPLES,score_seconds=SAMPLES*WINDOW_SECONDS,
                warmup_seconds_per_sample=PREHEAT_SECONDS,
                represented_physical_seconds=PERIOD,
                estimated_request_count=wn,
                mean_penalized_e2e_ms=1000*sampled_mean,
                p99_penalized_seconds=weighted_p99(sample_delays),
                timeout_fraction=wfail/wn,
                scored_sampled_requests=sum(x['realized_count'] for x in sampled),
                windows=sampled,
                wall_seconds=time.perf_counter()-start,
                actual_next_state_checkpoint_supported=False,
                long_queue_continuity_proven=False)


def terminal_reconstruction(env,layout,pick_fn,tape,period,seen_before):
    """24s exact physical TAIL at macro boundary; test against true queue.

    Finite 1.5s timeouts and absent background activity may make this
    accurate for this specific model. That is not a universal proof.
    """
    end=(period+1)*PERIOD
    lo=end-PREHEAT_SECONDS
    times=np.fromiter((x.time for x in tape),float,count=len(tape))
    i=int(np.searchsorted(times,lo,side='left'))
    local=_fresh_sim(env,layout,pick_fn,TIMEOUT_SECONDS,lo,seen_before+i)
    local.add_arrivals(tape[i:])
    local.run_until(end)
    return summarize_boundary(local)


def compare_state(true_state, estimate):
    ids_true=set(true_state['work'])
    ids_pred=set(estimate['work'])
    if ids_true != ids_pred:
        return dict(active_true=true_state['active'],
                    active_estimate=estimate['active'],
                    active_id_match=False,active_id_symmetric_difference=len(ids_true^ids_pred),
                    cpu_work_abs_error=abs(true_state['cpu_work']-estimate['cpu_work']),
                    wired_work_abs_error=abs(true_state['wired_work']-estimate['wired_work']),
                    wireless_work_abs_error=abs(true_state['wireless_work']-estimate['wireless_work']),
                    same_request_state=False)
    same=True;max_error=0.
    for ident in ids_true:
        a,b=true_state['work'][ident],estimate['work'][ident]
        if a[:5]!=b[:5]:same=False
        diff=float(np.max(np.abs(np.asarray(a[5:],float)-np.asarray(b[5:],float)))) if a[5:] else 0.
        max_error=max(max_error,diff)
        if diff>1e-8:same=False
    return dict(active_true=true_state['active'],
                active_estimate=estimate['active'],
                active_id_match=True,active_id_symmetric_difference=0,
                cpu_work_abs_error=abs(true_state['cpu_work']-estimate['cpu_work']),
                wired_work_abs_error=abs(true_state['wired_work']-estimate['wired_work']),
                wireless_work_abs_error=abs(true_state['wireless_work']-estimate['wireless_work']),
                max_active_request_work_error=max_error,
                same_request_state=same and
                  abs(true_state['cpu_work']-estimate['cpu_work'])<=1e-8 and
                  abs(true_state['wired_work']-estimate['wired_work'])<=1e-8 and
                  abs(true_state['wireless_work']-estimate['wireless_work'])<=1e-8)


def run_arm(case, arm, seed, tapes, selected, output):
    env=make_case_env(case,seed)
    predictor=make_case_env(case,seed)
    first=make_layout(case,env,arm,0)
    s=scheduler(case,seed)
    # Both executions use the exact same frozen deterministic scheduler.
    init_cost=(0. if case=='adverse_legacy5' else
               switch_cost(env,np.zeros_like(first),first))
    sim=StreamingFastPeriodSimulator(env,first,s,1,0,False,
          request_timeout_seconds=TIMEOUT_SECONDS,
          observe_placement=(case!='adverse_legacy5'))
    runner=BoundedMacroRunner(sim,archive_root=output/'full_request_archive',
          scheduler_identity='frozen-identical-S',
          environment_identity='6x40-exact-reference',
          initial_install_cost=init_cost)
    samples=[];records=[];states=[];costs=[]
    previous=first
    old=0
    for p,tape in enumerate(tapes):
        # Precompute the APPROXIMATE result before observing the exact P4 outcome.
        this_layout=make_layout(case,predictor,arm,p)
        if p and not np.array_equal(this_layout,previous):
            action='REDEPLOY'
            switching=switch_cost(predictor,previous,this_layout)
        else:
            action='BOOTSTRAP' if p==0 else 'KEEP'
            switching=init_cost if p==0 else 0.
        hold=float(predictor.cost['holding_weight']*
              ((this_layout.T@predictor.spec/predictor.capacity).sum())/
              predictor.N*predictor.cost['resource_normalizer'])
        short=sample_one_period(predictor,this_layout,s,tape,p,selected[p])
        short['estimated_raw_reward']=-predictor.cost['delay_weight']*short['mean_penalized_e2e_ms']/1000.-hold-switching
        short['holding_cost']=hold
        short['switch_cost']=switching
        short['executed_layout_replicas']=int(this_layout.sum())
        samples.append(short)
        costs.append(dict(holding=hold,switch=switching,action=action))
        # P9 reference: full arrival tape, all physical events and true queues.
        report=runner.step_macro(tape,action=action,
            candidate=this_layout if action=='REDEPLOY' else None,
            decision_identity='6x40:'+case+':'+arm+':P'+str(p),
            tape_complete=True,expected_tape_sha256=arrival_tape_digest(tape),
            advance_demand=True)
        records.extend(report['released_rewards'])
        full_boundary=summarize_boundary(sim)
        tail=terminal_reconstruction(predictor,this_layout,s,tape,p,old)
        states.append(compare_state(full_boundary,tail))
        old+=len(tape)
        predictor.w.advance()
        previous=this_layout
        print(json.dumps(dict(case=case,arm=arm,period=p,
            n=len(tape),raw_rewards_released=len(report['released_rewards']),
            exact_active=full_boundary['active'],boundary_agree=states[-1]['same_request_state'],
            quick_mean_ms=short['mean_penalized_e2e_ms'])),flush=True)

    if runner.scores.open_periods():
        # Only settle already-arrived requests; do not fabricate a third GS.
        sim.run_until(sim.now+TIMEOUT_SECONDS+0.0001)
        runner.scores.sync_physical(sim)
        records.extend(runner.scores.release_ready(sim.now))
    rows=sorted(records,key=lambda row:row['period'])
    assert len(rows)==len(tapes) and [row['period'] for row in rows]==list(range(len(tapes)))
    assert [r['requests'] for r in rows]==[len(x) for x in tapes]
    comparisons=[]
    for i,(truth,short,state) in enumerate(zip(rows,samples,states)):
        if abs(truth['holding_cost']-short['holding_cost'])>1e-8:
            raise AssertionError('Known holding fee mismatch')
        if abs(truth['switch_cost']-short['switch_cost'])>1e-8:
            raise AssertionError('Known switch fee mismatch')
        mean_error=short['mean_penalized_e2e_ms']-1000*truth['penalized_e2e_seconds']
        p99_ref=truth['p99_penalized_seconds']
        p99_ref_bounds=[truth['p99_lower_seconds'],truth['p99_upper_seconds']]
        p99_error=(max(0.,p99_ref_bounds[0]-short['p99_penalized_seconds'],
                       short['p99_penalized_seconds']-p99_ref_bounds[1]))
        frac=short['timeout_fraction']-truth['timeout_fraction']
        comparisons.append(dict(period=i,requests=truth['requests'],
           mean_error_ms=mean_error,mean_abs_error_ms=abs(mean_error),
           p99_outside_reference_interval_seconds=p99_error,
           timeout_fraction_error=frac,
           reward_error=short['estimated_raw_reward']-truth['reward_raw'],
           queue_boundary=state,
           exact_reward=truth['reward_raw'],estimate_reward=short['estimated_raw_reward'],
           exact_mean_ms=truth['penalized_e2e_seconds']*1000,
           sample_mean_ms=short['mean_penalized_e2e_ms'],
           reference_p99_seconds=p99_ref,
           sample_p99_seconds=short['p99_penalized_seconds'],
           exact_timeout_fraction=truth['timeout_fraction'],
           sampled_timeout_fraction=short['timeout_fraction'],
           exact_timeout_count=truth['timed_out']))
    result=dict(case=case,arm=arm,
       comparison=comparisons,approximate=samples,
       exact_period_rewards=rows,
       exact_period_boundary_comparison=states,
       raw_physical_archive=runner.archive_manifest,
       all_comparison_rows_present=True,
       reward_provenance='P4_FULL_PHYSICAL_STREAMED_ARRIVAL_PERIOD',
       fast_reward_provenance='6x40_estimate_not_actual',
       fast_training_authorized=False,
       full_training_authorized=False,
       q_next_exact_checkpoint_obtainable_from_short_windows=False)
    (output/(arm+'_full_vs_6x40.json')).write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n')
    return result


def verdict(data):
    records={}
    for arm,out in data.items():
        records[arm]=dict(
            total_raw_truth_reward=sum(r['reward_raw'] for r in out['exact_period_rewards']),
            total_est_reward=sum(r['estimated_raw_reward'] for r in out['approximate']),
            average_true_e2e_ms=sum(r['penalized_total_seconds'] for r in out['exact_period_rewards'])/
                sum(r['requests'] for r in out['exact_period_rewards'])*1000,
            average_sample_e2e_ms=sum(r['mean_penalized_e2e_ms']*
                r['estimated_request_count'] for r in out['approximate'])/
                sum(r['estimated_request_count'] for r in out['approximate']),
            max_mean_abs_error_ms=max(r['mean_abs_error_ms'] for r in out['comparison']),
            max_p99_outside_ref_seconds=max(r['p99_outside_reference_interval_seconds'] for r in out['comparison']),
            max_timeout_fraction_abs_error=max(abs(r['timeout_fraction_error']) for r in out['comparison']),
            all_end_states_identical=all(r['queue_boundary']['same_request_state'] for r in out['comparison']),
            total_approx_sample_wall_seconds=sum(r['wall_seconds'] for r in out['approximate']))
    paired={}
    for a,b in [('A','B'),('A','PLUS'),('A','A_TO_B')]:
        if a in records and b in records:
            d1=records[b]['total_raw_truth_reward']-records[a]['total_raw_truth_reward']
            d2=records[b]['total_est_reward']-records[a]['total_est_reward']
            paired[a+'_vs_'+b]=dict(true_gain_reward=d1,estimated_gain_reward=d2,
                    agree_on_gain_sign=(d1*d2>0),
                    true_gain_ms=records[a]['average_true_e2e_ms']-records[b]['average_true_e2e_ms'],
                    estimated_gain_ms=records[a]['average_sample_e2e_ms']-records[b]['average_sample_e2e_ms'])
    # In this test suite, mean+tail pass gates are explicit *diagnostic*
    # thresholds, not mathematically universal or policy-general error bounds.
    scalar_success=all(r['max_mean_abs_error_ms']<=5. and
       r['max_p99_outside_ref_seconds']<=.03 and
       r['max_timeout_fraction_abs_error']<=.001 for r in records.values())
    signs_ok=all(v['agree_on_gain_sign'] for v in paired.values())
    state_ok=all(x['all_end_states_identical'] for x in records.values())
    return dict(metrics=records,paired=paired,
         diagnostic_thresholds=dict(mean_error_ms=5.,p99_error_seconds=.03,
                                     timeout_fraction_error=.001),
         diagnostic_scalar_thresholds_pass=scalar_success,
         paired_gain_sign_pass=signs_ok,
         queue_boundary_test_pass=state_ok,
         real_state_checkpoint_provided_by_6x40=False,
         training_authorized=False,
         final_status='NOT_AUTHORIZED_FOR_TRAINING')


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--case',choices=['stable20','gradual3','adverse_legacy5'],
                        required=True)
    parser.add_argument('--seed',type=int,default=20261210)
    parser.add_argument('--arms',nargs='+',default=['A','B'])
    args=parser.parse_args()
    if args.case=='adverse_legacy5' and args.arms!=['FIRST']:
        raise ValueError('Adverse case requires single FIRST arm')
    if args.case=='stable20' and args.arms!=['A','B']:
        raise ValueError('Stable case prereregistered A/B')
    if args.case=='gradual3' and args.arms!=['A','B','PLUS','A_TO_B']:
        raise ValueError('Gradual case prereregistered A/B/PLUS/A_TO_B')
    args.output.mkdir(parents=True,exist_ok=True)
    tapes,description=demand_and_tapes(args.case,args.seed)
    selected=[windows(i,args.seed) for i in range(len(tapes))]
    integrity=dict(schema=SCHEMA,case=args.case,scenario=description,
       macro_seconds=PERIOD,seed=args.seed,
       chosen_sample_windows=selected,
       tape_digests=[arrival_tape_digest(x) for x in tapes],
       tape_counts=[len(x) for x in tapes],
       protocol_statement="6 independent 40s score intervals per GS; 24s EMPTY warmup; full 7200s exact reference",
       scope="frozen deterministic S, finite 1.5s timeout, no migration, no added D/S/T training",
       limits="no exact state checkpoint, not allowed in real D/T training")
    (args.output/'PREREGISTERED_INPUT.json').write_text(json.dumps(integrity,indent=2)+'\n')
    data={}
    for arm in args.arms:
        try:
            data[arm]=run_arm(args.case,arm,args.seed,tapes,selected,
                              args.output/arm)
        except BaseException:
            (args.output/(arm+'_FAILED.txt')).write_text(traceback.format_exc())
            raise
    result=verdict(data)
    result['input_identity']=integrity
    (args.output/'summary.json').write_text(json.dumps(result,indent=2,ensure_ascii=False)+'\n')
    print('6x40_VERDICT '+json.dumps(dict(case=args.case,**result),ensure_ascii=False,default=str),flush=True)


if __name__=='__main__':
    main()
