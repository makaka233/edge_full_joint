"""Real 32-node/52-link/28-stage, no-model physical integration smoke.

Not a two-hour representative estimator: it is a small original-network
physical test.  Arrivals after score_end still compete before the final TTL.
"""
from __future__ import annotations
import argparse
from hashlib import sha256
import json
from pathlib import Path
import numpy as np

from edge_d.world import make_world
from edge_joint.physical_rebuild.cancellable import CancellablePeriodSimulator,timed_request_metrics


def make_legal_layout(env, *, first_host=0):
    cap=env.w.nodes[:,1:3].copy()
    stages=env.w.stages[:,3:5]
    m=np.zeros((env.K,env.N),bool)
    for k in range(env.K):
        preferred=[first_host] if k==0 else list(range(env.N))
        legal=[n for n in preferred if np.all(stages[k] <= cap[n]+1e-8)]
        if not legal:legal=[n for n in range(env.N) if np.all(stages[k] <= cap[n]+1e-8)]
        if not legal:raise ValueError('Insufficient RAM/SSD capacity for baseline fixture')
        n=min(legal)
        m[k,n]=True;cap[n]-=stages[k]
    return m


def pick(obs,mask):
    return int(np.flatnonzero(mask)[0])


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--out',type=Path,required=True)
    parser.add_argument('--seed',type=int,default=20261210)
    parser.add_argument('--timeout',type=float,default=1.5)
    args=parser.parse_args()
    env=make_world(args.seed,0,'holdout')
    old=make_legal_layout(env,first_host=0)
    sim=CancellablePeriodSimulator(env,old,pick,1,0,False,
                                  request_timeout_seconds=args.timeout)
    sim.add_background('external-cpu-work','cpu',0,work=100.)
    rng=np.random.default_rng(92261)
    score_end=24.
    arrivals=env.w.arrivals(0.,score_end+args.timeout,rng)
    sim.add_arrivals(arrivals)
    sim.run_until(12.)
    proposed=make_legal_layout(env,first_host=1)
    change = sim.redeploy(proposed) if not np.array_equal(proposed,sim.deployment) else dict(status='unchanged',switch_cost=0)
    sim.run_until(score_end+args.timeout)
    scored=[q for q in sim.requests if 0 <= q.arrival.time < score_end]
    metrics=timed_request_metrics(scored,env.c.censor_penalty_seconds)
    metrics.pop('scores')
    conservation,capacity=sim.verify()
    evidence=dict(kind='opt-in-formal-event-engine-P0-SMOKE-not-7200s-calibration',
                  source_commit='46676aa13c1702d09ba8d23ab5a6f89f88ebd87c',
                  network=dict(nodes=env.N,links=len(env.c.links),services=len(env.c.services),stages=env.K),
                  synthetic_service_timeout_seconds=args.timeout,
                  traffic_seed=92261,model_seed=args.seed,
                  generated_arrivals=len(arrivals),score_window_end_seconds=score_end,
                  post_score_competition_seconds=args.timeout,
                  deployment_change=change,background=sim.background,
                  events=sim.events,stage_decisions=sim.decisions,
                  completed_all=sim.physical_completions,timed_out_all=sim.timed_out_requests,
                  scored=metrics,physical_conservation_error=conservation,
                  resource_capacity_error=capacity)
    args.out.parent.mkdir(parents=True,exist_ok=True)
    args.out.write_text(json.dumps(evidence,indent=2,ensure_ascii=False)+'\n',encoding='utf-8')
    print(json.dumps({k:evidence[k] for k in ('generated_arrivals','events','stage_decisions','scored','physical_conservation_error')},ensure_ascii=False))


if __name__=='__main__':main()
