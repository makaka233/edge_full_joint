"""Frozen independent evaluation of D x S from source-faithful training outputs.

Uses a new EXP112 UserPlan+EXP086 demand seed; no optimizer updates and no
training random-state reuse. T timing-policy evaluation requires a 168 GS policy
rollout and is intentionally NOT inferred from an isolated D/S crossing.
"""
from __future__ import annotations
import argparse,csv,json,time,sys
from pathlib import Path
import numpy as np
import torch
from .native_bridge import Runner
from .formal_userplan import make_plan
from .formal_demand import FormalDemand,H
from .formal_observation import STAGE_SERVICE,WORK
from edge_s.native7200 import DuelingS24
from .deployment_resources import holding_cost,legal

def evaluate(checkpoint,seed=911,*,d_arm='late',s_arm='late',rate=1.0,mode='variable'):
    if d_arm not in ('early','late') or s_arm not in ('early','late'):
        raise ValueError('D/S arm must be early or late')
    if not 0<rate<=1.:raise ValueError('Rate scale must be in (0,1]')
    # Only self-generated known checkpoints; Torch pickle is not safe for foreign content.
    weights=torch.load(checkpoint,map_location='cpu',weights_only=False)
    x=np.asarray(weights[d_arm+'_layout'],dtype=bool)
    if not legal(x):raise RuntimeError('Invalid D layout in frozen model')
    torch.set_num_threads(1)
    s=DuelingS24();s.load_state_dict(weights[s_arm+'_S']);s.eval()
    demand=FormalDemand(make_plan(seed,mode),seed,rate_scale=rate)
    rng=np.random.default_rng(seed+9202)
    arrival=demand.arrivals(0,H,rng)
    start=time.perf_counter()
    runner=Runner('A')
    try:
        runner.set_layout(x)
        runner.set_native_s24(s,epsilon=0.,seed=seed+711,resource_q_prior=True)
        node=demand.node_demand(0,H)
        runner.set_stage_work_rates(node.sum(0)[STAGE_SERVICE]*WORK)
        runner.arrivals([dict(arrival=a.time,id=i,user=a.user,access=a.access,service=a.service)
                         for i,a in enumerate(arrival)])
        runner.advance(H)
        demand.advance()
        tail=demand.arrivals(H,H+1.50001,rng)
        runner.arrivals([dict(arrival=a.time,id=len(arrival)+i,user=a.user,access=a.access,service=a.service)
                         for i,a in enumerate(tail)])
        runner.advance(H+1.50001)
        score=runner.macro(0)
        if score is None or score['pending']!=0:raise RuntimeError('Unsettled physical evaluation cohort')
        ver=runner.verify()
        if ver['code']!=0:raise RuntimeError(f'Nonconserving frozen physics: {ver}')
        reward=-(10*score['mean_penalized_s']+holding_cost(x))
        return dict(eval_plan_seed=seed,original_plan_identity=demand.plan.identity,
            d=d_arm,s=s_arm,traffic_scale=rate,
            arrived=score['arrived'],completed=score['completed'],timed_out=score['timed_out'],
            e2e_penalized_ms=score['mean_penalized_s']*1000,raw_reward=reward,
            holding_cost=holding_cost(x),replicas=int(x.sum()),
            physical_seconds=H,wall_seconds=time.perf_counter()-start,
            physical_verify=ver,model='frozen_native_P7_resource_Q',
            warning='Single GS; not proof of D/T convergence, 1.0 is official demand rate')
    finally:runner.close()

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--checkpoint',type=Path,required=True)
    ap.add_argument('--eval-seeds',type=int,nargs='+',default=[911])
    ap.add_argument('--d',nargs='+',choices=['early','late'],default=['early','late'])
    ap.add_argument('--s',nargs='+',choices=['early','late'],default=['late'])
    ap.add_argument('--rate',type=float,default=1.0)
    ap.add_argument('--output',type=Path,required=True)
    args=ap.parse_args();args.output.parent.mkdir(parents=True,exist_ok=True)
    rows=[]
    for e in args.eval_seeds:
        for d in args.d:
            for s in args.s:
                result=evaluate(args.checkpoint,e,d_arm=d,s_arm=s,rate=args.rate)
                rows.append(result)
                print('FROZEN',json.dumps(result),flush=True)
    args.output.write_text(json.dumps(rows,indent=2,ensure_ascii=False)+'\n')
if __name__=='__main__':main()
