"""Paired exact-physics and risk-guarded 6x40 measurements; no RL updates."""
from __future__ import annotations
import argparse
from pathlib import Path
import json
import time
import traceback
import numpy as np
from edge_joint.adaptive_physics import switch_cost
from edge_joint.physical_rebuild.fast_guarded_macro import guarded_sample,macro_state
from research.FAST_6X40_VALIDATE.compare import (
    demand_and_tapes,make_case_env,make_layout,scheduler,windows,run_arm,
    PERIOD
)


def evaluate_arm(case,arm,seed,tapes,selection,output,truth):
    env=make_case_env(case,seed)
    prev=None
    prior_state=None
    prefix=0
    out=[]
    for period,tape in enumerate(tapes):
        candidate=make_layout(case,env,arm,period)
        cost=env.cost
        hold=cost['holding_weight']*float(
            (candidate.T@env.spec/env.capacity).sum())/env.N*cost['resource_normalizer']
        if period==0:
            changing=switch_cost(env,np.zeros_like(candidate),candidate) if case!='adverse_legacy5' else 0.
        else:
            changing=switch_cost(env,prev,candidate) if not np.array_equal(prev,candidate) else 0.
        started=time.perf_counter()
        sample=guarded_sample(env,candidate,scheduler(case,seed),tape,
                    period=period,selected=selection[period],seed=seed)
        state=macro_state(env,candidate,scheduler(case,seed),tape,
                    period=period,prefix=prefix,previous=prior_state)
        duration=time.perf_counter()-started
        guess=-cost['delay_weight']*sample['sample']['mean_e2e_ms']/1000.-hold-changing
        actual=truth['exact_period_rewards'][period]
        row=dict(period=period,case=case,arm=arm,
            guarded=sample,macro_state=state,
            time_seconds=duration,
            known_holding=hold,known_switch=changing,
            estimate_reward=guess,full_reward=actual['reward_raw'],
            e2e_error_ms=sample['sample']['mean_e2e_ms']-
                          actual['penalized_e2e_seconds']*1000,
            p99_error_seconds=sample['sample']['p99_seconds']-
                          actual['p99_penalized_seconds'],
            timeout_rate_error=sample['sample']['timeout_fraction']-
                          actual['timeout_fraction'],
            original_six40_P4_state_match=truth['exact_period_boundary_comparison'][period]['same_request_state'],
            no_training_approval=True)
        out.append(row)
        print(json.dumps(dict(arm=arm,case=case,p=period,
             status=sample['final_decision'],
             risk=sample['final_risk']['reason'],
             sample_mean_ms=sample['sample']['mean_e2e_ms'],
             full_mean_ms=actual['penalized_e2e_seconds']*1000,
             boundary_shadow=state['queue']['status'],
             seconds_wall=duration)),flush=True)
        prefix+=len(tape)
        prior_state=state
        prev=candidate
        env.w.advance()
    (output/(arm+'_guarded.json')).write_text(
          json.dumps(out,ensure_ascii=False,indent=2)+'\n',encoding='utf8')
    return out


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--case',required=True,choices=['stable20','gradual3','adverse_legacy5'])
    p.add_argument('--arms',nargs='+',required=True)
    p.add_argument('--seed',type=int,default=20261210)
    args=p.parse_args()
    allowed={'stable20':['A','B'],
             'gradual3':['A','B','PLUS','A_TO_B'],
             'adverse_legacy5':['FIRST']}
    if args.arms!=allowed[args.case]:
        raise ValueError('Use predeclared complete arm list')
    args.output.mkdir(parents=True,exist_ok=True)
    tapes,description=demand_and_tapes(args.case,args.seed)
    selection=[windows(i,args.seed) for i in range(len(tapes))]
    (args.output/'predeclared.json').write_text(json.dumps(dict(
       scenario=description,
       windows=selection,
       arms=args.arms),indent=2)+'\n')
    truth={};measured={}
    for arm in args.arms:
        folder=args.output/arm
        folder.mkdir(parents=True,exist_ok=True)
        try:
            reference=run_arm(args.case,arm,args.seed,tapes,selection,folder)
            truth[arm]=reference
            measured[arm]=evaluate_arm(args.case,arm,args.seed,tapes,
                                     selection,folder,reference)
        except BaseException:
            (args.output/(arm+'_FAILED.txt')).write_text(traceback.format_exc())
            raise
    by={}
    for arm,rows in measured.items():
        valid=[r['guarded']['final_decision']=='ESTIMATE_CANDIDATE' for r in rows]
        byg=dict(full_required_periods=sum(not x for x in valid),
            provisional_periods=sum(valid),
            true_total_reward=sum(r['full_reward'] for r in rows),
            guarded_total_reward=sum(r['estimate_reward'] for r in rows),
            max_abs_e2e_error_ms=max(abs(r['e2e_error_ms']) for r in rows),
            max_abs_p99_error_seconds=max(abs(r['p99_error_seconds']) for r in rows),
            max_abs_timeout_fraction_error=max(abs(r['timeout_rate_error']) for r in rows),
            boundary_shadow_agreed_with_full_P4_validation=all(
                r['original_six40_P4_state_match'] for r in rows),
            macro_24_48_shadow_agreed=all(
                r['macro_state']['queue']['empirical_24_48_match'] for r in rows),
            active_queue_exact_proof_periods=sum(
                r['macro_state']['queue']['status']=='EXACT_CERTIFIED' for r in rows),
            guarded_wall_seconds=sum(r['time_seconds'] for r in rows))
        by[arm]=byg
    gains={}
    for a,b in (('A','B'),('A','PLUS'),('A','A_TO_B')):
        if a in by and b in by:
            true=by[b]['true_total_reward']-by[a]['true_total_reward']
            estimate=by[b]['guarded_total_reward']-by[a]['guarded_total_reward']
            gains[a+'__'+b]=dict(true_gain=true,sampled_gain=estimate,
                    same_sign=(true*estimate>0))
    verdict=dict(schema='GUARDED_FAST_MACRO_V1',case=args.case,
        scenario=description,metrics=by,gain_comparisons=gains,
        high_risk_safely_flagged=(by['FIRST']['full_required_periods']>0
            if args.case=='adverse_legacy5' else None),
        complete_7200s_P4_truth_used=True,
        macro_state_scope='finite-timeout empirical shadow and demand trend',
        ready_for_D_T_training=False,
        reason='Multi-seed long-horizon holdout and actual state restoration not certified')
    (args.output/'guarded_summary.json').write_text(
        json.dumps(verdict,ensure_ascii=False,indent=2)+'\n')
    print('GUARDED_SUMMARY '+json.dumps(verdict,ensure_ascii=False),flush=True)


if __name__=='__main__':
    main()
