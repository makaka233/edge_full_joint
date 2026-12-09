"""Read-only frozen physical diagnostics using the original evaluation engine."""
import argparse
from contextlib import ExitStack, nullcontext
import gzip
import hashlib
import json
from pathlib import Path
import time
import traceback
import subprocess
import sys
from unittest.mock import patch

import numpy as np
import torch

from edge_joint import matched_service as native
from edge_joint.joint_report import physical_evaluation
from edge_joint.adaptive_physics import capacity_ok
from edge_joint.adaptive_physics import solo_delay_bounds, switch_cost
from research.DST_ARCHITECTURE_AUDIT.matrix_search import optimize_matrix
from research.D_LEARNED.evaluate import restored
from research.D_LEARNED.policy import decode_scores
from research.DST_ARCHITECTURE_AUDIT.scheduler_control import scheduler_override
from scripts import exp088_run as physics, exp115_train, exp115_parallel
from scripts.joint_compare_frozen import request_records, dumps
from scripts.prepare_joint_inputs import prepare

LOADED_SOURCE=dict(head=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),
    physical_wrapper_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),command=sys.argv)


def save(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(dumps(data),encoding='utf-8')


def matrix(text):
    return np.unpackbits(np.frombuffer(bytes.fromhex(text), dtype=np.uint8)).reshape(28,32).astype(bool)


def edit(env, base, mode):
    """Finite offline diagnostic edits, selected using visible physical inputs."""
    result=base.copy()
    if mode=='optimized':return optimize_matrix(env,result)[0]
    if mode.startswith('reduce') or mode.startswith('expand'):
        count=int(mode.split('_')[1])
        for _ in range(count):result=edit(env,result,'remove' if mode.startswith('reduce') else 'add')
        return optimize_matrix(env,result)[0]
    rate=env.w.node_demand()
    work=env.w.stages[:,0,None]/env.w.nodes[None,:,0]
    for stage in range(env.K):
        service=int(env.w.stage_service[stage])
        demand=rate[:,service]
        route=np.average(env.w.path_seconds_per_mbit,axis=0,weights=demand+1e-12)*env.w.stages[stage,1]
        score=work[stage]+route
        on=np.flatnonzero(result[stage]);off=np.flatnonzero(~result[stage])
        source=int(on[np.argmax(score[on])])
        if mode=='remove' and len(on)>1:
            result[stage,source]=False
        elif mode in ('position','add'):
            for target in sorted(off,key=lambda n:score[n]):
                if mode=='position' and score[target]>=score[source]:break
                changed=result.copy()
                if mode=='position':changed[stage,source]=False
                changed[stage,target]=True
                if capacity_ok(changed,env.spec,env.capacity):
                    result=changed
                    break
    assert result.any(1).all() and capacity_ok(result,env.spec,env.capacity)
    if mode=='position':assert np.array_equal(result.sum(1),base.sum(1))
    return result


def run(task, history, out):
    prepare();torch.set_num_threads(1)
    if (out/'receipt.json').exists():return json.loads((out/'receipt.json').read_bytes())
    out.mkdir(parents=True,exist_ok=False)
    started=time.monotonic()
    save(out/'task.json',task)
    try:
        native.ROOT=out/'private';native.install('multi')
        exp115_parallel.plan_guard=lambda _:nullcontext()
        snapshots=history/'runs/results/DST_cold_v2_4400/snapshots'/str(task['seed'])
        learner,identity=restored(snapshots/f'{task.get("sgs",704)}.pt')
        donor,didentity=restored(snapshots/f'{task.get("dgs",704)}.pt')
        learner.d=donor.d
        if task.get('tgs',task.get('sgs',704))!=task.get('sgs',704):
            timing,_=restored(snapshots/f'{task["tgs"]}.pt');learner.t=timing.t
        if task.get('scheduler')=='no_prior':
            learner.s.online.cold_sampling='uniform'
            learner.s.cold_sampling='uniform'
        if 'temperature' in task:
            learner.s.online.cold_temperature=float(task['temperature'])
            learner.s.target.cold_temperature=float(task['temperature'])
        before=learner.hashes()
        case=exp115_train.make_case(task['demand'],'test',task['index'])
        candidate=native.read('runs/results/EXP112/protocol.json')['candidate']
        chosen=None
        observations=[]
        dispatch_counts=np.zeros(32,dtype=np.int64)
        opening_scores=None
        original=physics.observation
        def transform(env, proposed, period):
            nonlocal chosen,opening_scores
            if chosen is None:
                opening_scores=learner.d(env).detach().numpy()
                if task.get('matrix'):chosen=matrix(task['matrix'])
                elif task.get('sample_key') is not None:
                    rng=np.random.default_rng(task['sample_key'])
                    mean=learner.d(env).detach().numpy()
                    chosen=decode_scores(env,mean+rng.normal(0,learner.cfg.sigma,mean.shape)).matrix
                else:chosen=edit(env,proposed,task.get('edit','identity'))
            if task.get('online') and period>1:
                # Diagnostic only: current-demand no-queue proxy, no future actual requests.
                old=env.old.copy();new=edit(env,old,'optimized')
                demand=env.w.node_demand()
                gain=env.cost['delay_weight']*np.sum(demand*(solo_delay_bounds(env.w,old)-solo_delay_bounds(env.w,new)))/demand.sum()
                if gain>switch_cost(env,old,new)+1e-12:return new
                return old
            if task.get('schedule'):
                eligible=[int(p) for p in task['schedule'] if int(p)<=period]
                if eligible:return matrix(task['schedule'][str(max(eligible))])
            return chosen.copy() if task.get('policy','keep')=='keep' or task.get('matrix') or task.get('sample_key') is not None else proposed
        def observe(*a,**kw):
            env,sim,ctx,p=a[:4]
            prepared=original(*a,**kw)
            x=prepared['x']
            q=None if x is None else learner.t.act([*x,(169-p)/167],0.)[1]
            observations.append(dict(period=p,lifecycle=env.w.lifecycle_audit(),demand=env.w.node_demand().tolist(),
                                     q=None if q is None else np.asarray(q).tolist(),audit=prepared['audit']))
            return prepared
        with ExitStack() as stack:
            stack.enter_context(patch.object(physics,'observation',observe))
            if task.get('scheduler')=='mectf':stack.enter_context(scheduler_override(learner,'mectf'))
            scheduler=learner.s.scheduler
            def counted_scheduler(*args,**kwargs):
                choose=scheduler(*args,**kwargs)
                def action(obs,mask):
                    node=choose(obs,mask)
                    assert mask[node]
                    dispatch_counts[node]+=1
                    return node
                return action
            stack.enter_context(patch.object(learner.s,'scheduler',counted_scheduler))
            if task.get('schedule') or task.get('online_commands'):
                # Prefer the original evaluator's placement/action callback at the physical boundary.
                real_step=physics.step
                def step(e,sim,ctx,p,c,model,prepared,action,*args,**kwargs):
                    action=(int(sim is None or not np.array_equal(sim.deployment,prepared['candidate']))
                            if task.get('online_commands') else int(p==1 or str(p) in task['schedule']))
                    return real_step(e,sim,ctx,p,c,model,prepared,action,*args,**kwargs)
                stack.enter_context(patch.object(physics,'step',step))
            with (out/'periods.jsonl').open('w',encoding='utf-8') as stream:
                def settled(row):
                    fields={k:v for k,v in row.items() if k not in ('penalized_delays','completed_delays','arriving_users','placement_observation','d_observation','focal_dispatch')}
                    assert abs(row['reward_raw']+10*row['e2e_penalized']+row['holding_cost']+row['switch_cost'])<1e-9
                    stream.write(dumps(fields)+'\n');stream.flush()
                result=physical_evaluation(learner,case,candidate,periods=task['windows'],policy=task.get('policy','keep'),
                                           placement_transform=transform,on_settled=settled,include_ledger=True)
        assert before==learner.hashes()
        with gzip.open(out/'requests.jsonl.gz','wt',encoding='utf-8') as stream:
            for row in request_records(result):stream.write(dumps(row)+'\n')
        save(out/'observations.json',observations)
        save(out/'metrics.json',result['metrics'])
        save(out/'layout.json',dict(matrix=physics.matrix_hex(chosen),replicas=int(chosen.sum()),stage_replicas=chosen.sum(1).tolist()))
        save(out/'policy_diagnostics.json',dict(dispatch_counts=dispatch_counts.tolist(),
             opening_mean_scores=opening_scores.tolist(),cell_bias=learner.d.cell_bias.detach().numpy().tolist(),
             cold_temperature=getattr(learner.s.online,'cold_temperature',None),sample_key=task.get('sample_key')))
        receipt=dict(task=task,execution=LOADED_SOURCE,base=identity,deployment=didentity,hashes=before,weights_frozen=True,
                     trace_hash=result['trace_hash'],external_hashes=result['external_step_hashes'],
                     windows=len(result['rows']),requests=result['metrics']['requests'],seconds=time.monotonic()-started,
                     metrics=result['metrics'])
        save(out/'receipt.json',receipt)
        print(task['name'],receipt['windows'],receipt['requests'],receipt['metrics']['reward'],flush=True)
        return receipt
    except BaseException:
        (out/'failure.txt').write_text(traceback.format_exc(),encoding='utf-8')
        raise


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--tasks',type=Path,required=True)
    p.add_argument('--history',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    args=p.parse_args()
    tasks=json.loads(args.tasks.read_bytes())
    for task in tasks:run(task,args.history,args.output/task['name'])
