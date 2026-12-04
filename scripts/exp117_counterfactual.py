"""Paired physical interventions on two historical development worlds."""
import argparse
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

import cloudpickle
import numpy as np
import torch

from comparison.deterministic_scheduling.method import CurrentWork, choose_node
from comparison.readonly_evaluation import load_frozen
from edge_joint import physical_checkpoint as physical, runtime as core, timing_physics as timing
from edge_joint.adaptive_storage import random_state, restore_random


ROOT=Path('runs/results/EXP117')
PROTOCOL=Path('runs/results/comparison_evaluation/public/protocol.json')


def run(seed):
    output=ROOT/f'counterfactual.{seed}'
    output.mkdir(exist_ok=True)
    assert not (output/'attempts.jsonl').exists(), 'Use the existing receipt or audit an incomplete attempt'
    protocol=core.read(PROTOCOL)
    L,source=load_frozen(protocol,seed,output)
    before=core.digest(L.state());actions=L.s.actions;rng=random_state()
    case=protocol['cases'][str(seed)]
    state=physical.initial(protocol,L,case)
    env,sim,ctx,prepared=state['e'],state['sim'],state['ctx'],state['prepared']
    model=(replace(L.cfg,freeze_ds=True),L.d,L.s,L.gate)

    def step(label,period,env,sim,ctx,prepared,action):
        record=dict(label=label,period=period,action=action)
        core.append(output/'attempts.jsonl',dict(**record,started=True))
        advanced,row,cohort=timing.step(env,sim,ctx,period,case,model,prepared,action)
        core.append(output/'attempts.jsonl',dict(**record,started=False))
        return advanced,row,cohort

    first=5
    for period in range(1,first):
        action=1 if period==1 else L.t.act([*prepared['x'],(169-period)/167])[0]
        sim,_,_=step('prefix',period,env,sim,ctx,prepared,action)
        prepared=timing.observation(env,sim,ctx,period+1,case,model)
    payload=cloudpickle.dumps((env,sim,ctx,prepared),protocol=5)
    start=physical.physical_fingerprint(env,sim,ctx)
    baseline_action=L.t.act([*prepared['x'],(169-first)/167])[0]
    scheduler=L.s.scheduler
    simulator=timing.ForkableMeasuredSimulator
    branches={}

    for label,forced_t,force_s in (('keep',0,None),('redeploy',1,None),
                                   ('q_node',baseline_action,False),('work_node',baseline_action,True)):
        env,sim,ctx,prepared=cloudpickle.loads(payload)
        assert physical.physical_fingerprint(env,sim,ctx)==start
        L.s.actions=actions
        restore_random(rng)
        focal={};current=[None];dispatch=[0]

        def ready(live,request,previous=None):
            current[0]=(live,request)
            try:return original_ready(live,request,previous)
            finally:current[0]=None

        def scheduler_with_intervention(schedule_rng,epsilon=0.):
            choose=scheduler(schedule_rng,epsilon)

            def select(obs,mask):
                node=choose(obs,mask)
                dispatch[0]+=1
                live,request=current[0]
                if focal or dispatch[0]<64 or live.now>=first*24-1: return node
                stage=live.c.services[request.arrival.service][request.index]
                work=CurrentWork(tuple(x.capacity for x in live.cpu),tuple(x.outstanding() for x in live.cpu),
                    tuple(live.inflight_cpu),tuple(x.capacity for x in live.wired),tuple(x.outstanding() for x in live.wired),
                    tuple(tuple(x) for x in live.w.routes[request.source]),*map(float,live.w.stages[stage,:2]))
                alternative=choose_node(work,mask)
                if node==alternative:return node
                x=torch.from_numpy(obs[None])
                with torch.no_grad():target=L.s.team_q(x,True)[0].numpy();q=L.s.team_q(x)[0].numpy()
                focal.update(id=request.id,user=int(request.arrival.user),time=live.now,stage=int(stage),
                    q_node=node,work_node=alternative,q_gap=float(q[node]-q[alternative]),
                    target_gap=float(target[node]-target[alternative]),legal=np.flatnonzero(mask).tolist(),
                    physical=physical.physical_fingerprint(env,live,ctx),observation=core.digest_state(obs))
                return alternative if force_s else node
            return select

        original_ready=simulator.ready
        if force_s is None:
            sim,row,cohort=step(label,first,env,sim,ctx,prepared,forced_t)
        else:
            with patch.object(simulator,'ready',ready),patch.object(L.s,'scheduler',scheduler_with_intervention):
                sim,row,cohort=step(label,first,env,sim,ctx,prepared,forced_t)
        nxt=timing.observation(env,sim,ctx,first+1,case,model)
        follow=L.t.act([*nxt['x'],(168-first)/167])[0]
        sim,next_row,next_cohort=step(label,first+1,env,sim,ctx,nxt,follow)
        timing.settle(env,row,cohort)
        identity=core.fp([[r.id,int(r.arrival.user),r.arrival.time,int(r.arrival.service),int(r.arrival.access)] for r in (*cohort,*next_cohort)])
        cutoff=row['end']+env.tail
        def delay(r):return r.finish-r.arrival.time if r.finish is not None and r.finish<=cutoff else cutoff-r.arrival.time+env.failure_penalty
        focal_delay=next((delay(r) for r in cohort if r.id==focal.get('id')),None)
        branches[label]=dict(request_identity=identity,focal=focal,focus_seconds=focal_delay,follow_action=follow,
            settled_reward=row['reward_raw'],prior_period_delay_cost=row['prior_delay_cost'],
            settled_penalized_e2e=row['e2e_penalized'],settled_cost=row['holding_cost']+row['switch_cost'],
            settled_requests=row['requests'],peer_penalty_seconds=sum(delay(r) for r in cohort if r.id!=focal.get('id')),
            cpu_backlog=[sum(r['work_pending'] for r in a['cpu']) for a in (row,next_row)],
            wired_backlog=[sum(r['work_pending'] for r in a['wired']) for a in (row,next_row)],
            censored=row['censored'],full_queues_end=physical.physical_fingerprint(env,sim,ctx))
    assert len({z['request_identity'] for z in branches.values()})==1
    assert branches['q_node']['focal'] and branches['q_node']['focal']==branches['work_node']['focal']
    L.s.actions=actions;restore_random(rng)
    assert core.digest(L.state())==before
    core.write(output/'result.json',dict(seed=seed,source_sha256=core.sha(source),initial_state=start,branches=branches,
        physical_gs=12,tail_seconds=0,focal_period=first,settlement_cutoff=first*24+8,
        horizon='Intervention in GS5, original scoring cutoff at t=128 s during GS6; replay original T/S thereafter',
        selected='First S disagreement from decision 64 through second 119 of GS5',new_gradients=0))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('seed',type=int,choices=(20261113,20261117))
    torch.set_num_threads(1)
    run(parser.parse_args().seed)
