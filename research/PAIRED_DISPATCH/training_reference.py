"""Replay a feasible, zero-update policy on the two actual 168-window T training demands."""
import argparse
import hashlib
from contextlib import ExitStack,nullcontext
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
import numpy as np
import pandas as pd
import torch
from edge_joint import matched_service as native
from edge_joint.joint_report import physical_evaluation
from research.DST_ZERO_FRONTIER.attainable import make_layouts
from research.S_LATENCY.dispatch import DispatchWeights,policy_context
from scripts import exp115_parallel,exp115_train
from scripts.prepare_joint_inputs import prepare
from .environment_floor import load_lines
from .opportunity import write_json


def main(source,original,out):
    prepare()
    torch.set_num_threads(1)
    native.install('multi')
    measured=pd.read_csv(source/'training_windows_with_exogenous_floor.csv')
    out.mkdir(exist_ok=True,parents=True)
    params=native.read('runs/results/EXP112/protocol.json')['candidate']
    results=[]
    for cycle in (0,1):
        case=exp115_train.make_case(20261113,'T',cycle,h=168)
        with TemporaryDirectory(dir=out) as tmp,ExitStack() as scope:
            native.ROOT=Path(tmp)
            scope.enter_context(patch.object(exp115_parallel,'plan_guard',lambda _:nullcontext()))
            env=native.world(case,params)
            env.w.t=0
            matrix=make_layouts(env,caps=(10.5,),scenarios=12,temperature=.015)['cap10.5'][0]
            learner=native.Learners(20261113)
            scope.enter_context(patch.object(learner.s,'observe_dispatch',None,create=True))
            scope.enter_context(policy_context(learner,DispatchWeights()))
            trial=physical_evaluation(learner,case,params,periods=168,policy='keep',
                placement_transform=lambda e,d,p:matrix,allow_training_demand=True)
            for seed,g in measured[measured['case']==case['id']].groupby('seed'):
                tr=load_lines(original/'training/workers/paired'/str(seed)/f'timing.{cycle}.jsonl')
                g=g.sort_values('period')
                for (_,r),rule,logged in zip(g.iterrows(),trial['rows'],tr,strict=True):
                    if (r.trace_sha256!=rule['trace_sha256'] or r.period!=rule['period'] or
                        r.requests!=rule['requests'] or r.trace_sha256!=logged['trace_sha256']):
                        raise RuntimeError('Factual training and static reference requests differ')
                    results.append(dict(cycle=cycle,period=r.period,gs=r.gs,seed=seed,trace=r.trace_sha256,
                         n=r.requests,training_reward=r.reward,rule_reward=rule['reward_raw'],
                         training_minus_rule=r.reward-rule['reward_raw'],floor_reward=r.exogenous_reward_component,
                         rule_ms=1000*rule['e2e_penalized'],training_ms=r.mean_ms,rule_fee=rule['holding_cost']+rule['switch_cost'],
                         actual_fee=r.fee,rule_severe=rule['reward_raw']<=-20,trained_severe=r.reward<=-20))
        print(cycle,'complete',flush=True)
    df=pd.DataFrame(results)
    if len(df)!=672:raise ValueError('Incomplete comparison of actual training trajectories')
    df.to_csv(out/'matched_T_training_and_rule.csv',index=False)
    rows=[]
    for (cycle,seed),g in df.groupby(['cycle','seed']):
        rv,rule,delta=g.training_reward,g.rule_reward,g.training_minus_rule
        rows.append(dict(cycle=cycle,seed=seed,n=len(g),raw_training_mean=rv.mean(),raw_rule_mean=rule.mean(),
             training_sd=rv.std(),rule_sd=rule.std(),matched_difference_mean=delta.mean(),
             matched_difference_sd=delta.std(),corr_training_rule=rv.corr(rule),
             share_training_superior=(rv>rule).mean(),training_minus_rule_ms=np.average(g.training_ms-g.rule_ms,weights=g.n),
             fee_training_minus_rule=(g.actual_fee-g.rule_fee).sum()))
    pd.DataFrame(rows).to_csv(out/'phase_statistics.csv',index=False)
    write_json(out/'verification.json',dict(physical_frozen_rule_episodes=2,actual_training_streams=4,
        distinct_windows=336,training_window_matches=len(df),same_requests=True,zero_training_updates=True))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--floor',type=Path,required=True)
    p.add_argument('--original',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    a=p.parse_args();main(a.floor.resolve(),a.original.resolve(),a.out.resolve())
